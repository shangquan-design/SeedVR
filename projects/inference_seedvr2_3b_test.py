# // Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# //
# // Licensed under the Apache License, Version 2.0 (the "License");
# // you may not use this file except in compliance with the License.
# // You may obtain a copy of the License at
# //
# //     http://www.apache.org/licenses/LICENSE-2.0
# //
# // Unless required by applicable law or agreed to in writing, software
# // distributed under the License is distributed on an "AS IS" BASIS,
# // WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# // See the License for the specific language governing permissions and
# // limitations under the License.

import os
import gc
import time
import datetime
import argparse
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple, Union

import torch
import mediapy
from einops import rearrange
from omegaconf import OmegaConf
from torchvision.transforms import Compose, Lambda, Normalize
from torchvision.io.video import read_video
from torchvision.io import read_image

from data.image.transforms.divisible_crop import DivisibleCrop
from data.image.transforms.na_resize import NaResize
from data.video.transforms.rearrange import Rearrange

from common.distributed import get_device, init_torch
from common.distributed.advanced import (
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    init_sequence_parallel,
)
from common.config import load_config
from common.distributed.ops import sync_data
from common.seed import set_seed

# 关键：这里要求 infer.py 支持 StageRecorder + runner.set_profiler(...)
from projects.video_diffusion_sr.infer import VideoDiffusionInfer, StageRecorder

# Optional color fix
if os.path.exists("./projects/video_diffusion_sr/color_fix.py"):
    from projects.video_diffusion_sr.color_fix import wavelet_reconstruction
    use_colorfix = True
else:
    use_colorfix = False
    print("Note!!!!!! Color fix is not avaliable!")


# ------------------------------- helpers ------------------------------- #

def _has_cuda() -> bool:
    return torch.cuda.is_available() and ("cuda" in str(get_device()))

def _cuda_sync():
    if _has_cuda():
        torch.cuda.synchronize()

def _fmt_s(x: float) -> str:
    if x < 1e-3:
        return f"{x*1e6:.2f} us"
    if x < 1.0:
        return f"{x*1e3:.2f} ms"
    return f"{x:.4f} s"

def _rank0() -> bool:
    # 只在 sequence-parallel rank0 打印，避免重复
    return get_sequence_parallel_rank() == 0

def _dist_inited() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()

def _allreduce_max_float(x: float) -> float:
    # 全局 max（跨所有 ranks）
    if _dist_inited():
        dev = get_device() if _has_cuda() else "cpu"
        t = torch.tensor([x], device=dev, dtype=torch.float32)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
        return float(t.item())
    return x

def _print_breakdown(title: str, total: float, stages: "OrderedDict[str, float]"):
    print(f"\n{title}")
    print(f"  total: {_fmt_s(total)}")
    if total <= 0:
        for k, v in stages.items():
            print(f"  - {k:36s} {_fmt_s(v)}")
        return
    for k, v in stages.items():
        pct = 100.0 * v / total
        print(f"  - {k:36s} {_fmt_s(v):>10s}   ({pct:6.2f}%)")


# ------------------------------- runner ------------------------------- #

def configure_sequence_parallel(sp_size: int):
    if sp_size > 1:
        init_sequence_parallel(sp_size)

def is_image_file(filename: str) -> bool:
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    return os.path.splitext(filename.lower())[1] in image_exts

def configure_runner(sp_size: int):
    config_path = os.path.join("./configs_3b", "main.yaml")
    config = load_config(config_path)
    runner = VideoDiffusionInfer(config)
    OmegaConf.set_readonly(runner.config, False)

    # NOTE: expects torch.distributed env:// init (torchrun)
    init_torch(cudnn_benchmark=False, timeout=datetime.timedelta(seconds=3600))
    configure_sequence_parallel(sp_size)

    runner.configure_dit_model(device="cuda", checkpoint="./ckpts/seedvr2_ema_3b.pth")
    runner.configure_vae_model()

    if hasattr(runner.vae, "set_memory_limit"):
        runner.vae.set_memory_limit(**runner.config.vae.memory_limit)

    return runner


def cut_videos(videos: torch.Tensor, sp_size: int) -> torch.Tensor:
    """
    videos: [C, T, H, W] (after Rearrange)
    make (T-1) divisible by 4*sp_size (or pad to >= 4*sp_size when short)
    """
    t = videos.size(1)
    if t == 1:
        return videos
    if t <= 4 * sp_size:
        if _rank0():
            print(f"Cut input video size: {videos.size()}")
        padding = [videos[:, -1].unsqueeze(1)] * (4 * sp_size - t + 1)
        padding = torch.cat(padding, dim=1)
        videos = torch.cat([videos, padding], dim=1)
        return videos
    if (t - 1) % (4 * sp_size) == 0:
        return videos
    padding = [videos[:, -1].unsqueeze(1)] * (4 * sp_size - ((t - 1) % (4 * sp_size)))
    padding = torch.cat(padding, dim=1)
    videos = torch.cat([videos, padding], dim=1)
    assert (videos.size(1) - 1) % (4 * sp_size) == 0
    return videos


def _load_text_embeds_once():
    # load to CPU first
    text_pos_embeds = torch.load("pos_emb.pt", map_location="cpu")
    text_neg_embeds = torch.load("neg_emb.pt", map_location="cpu")
    return {"texts_pos": [text_pos_embeds], "texts_neg": [text_neg_embeds]}


# ------------------------------- core generation step ------------------------------- #

def generation_step(
    runner: VideoDiffusionInfer,
    text_embeds_dict: Dict[str, List[torch.Tensor]],
    cond_latents: List[torch.Tensor],
    outer_prof: StageRecorder,
    inner_prof: StageRecorder,
    dit_offload: bool = True,
):
    """
    Heavy part:
      - noise create / sync / move_to_cuda
      - build conditions
      - runner.inference (diffusion + vae decode + optional offload)
      - postprocess rearrange
    """

    def _move_to_cuda(x):
        return [i.to(get_device(), non_blocking=True) for i in x]

    with outer_prof.stage("gen.noise_create", sync_cuda=True):
        noises = [torch.randn_like(latent) for latent in cond_latents]
        aug_noises = [torch.randn_like(latent) for latent in cond_latents]

    with outer_prof.stage("gen.sync_data", sync_cuda=False):
        noises, aug_noises, cond_latents = sync_data((noises, aug_noises, cond_latents), 0)

    with outer_prof.stage("gen.move_to_cuda", sync_cuda=True):
        noises, aug_noises, cond_latents = list(map(lambda x: _move_to_cuda(x), (noises, aug_noises, cond_latents)))

    cond_noise_scale = 0.0

    def _add_noise(x, aug_noise):
        t = torch.tensor([1000.0], device=get_device()) * cond_noise_scale
        shape = torch.tensor(x.shape[1:], device=get_device())[None]
        t = runner.timestep_transform(t, shape)
        x = runner.schedule.forward(x, aug_noise, t)
        return x

    with outer_prof.stage("gen.build_conditions", sync_cuda=True):
        conditions = [
            runner.get_condition(
                noise,
                task="sr",
                latent_blur=_add_noise(latent_blur, aug_noise),
            )
            for noise, aug_noise, latent_blur in zip(noises, aug_noises, cond_latents)
        ]

    # 关键：把 inner_prof 注入 runner，让 infer.py 内部打点
    runner.set_profiler(inner_prof)
    try:
        with outer_prof.stage("gen.runner.inference_total", sync_cuda=True):
            with torch.autocast("cuda", torch.bfloat16, enabled=True):
                video_tensors = runner.inference(
                    noises=noises,
                    conditions=conditions,
                    dit_offload=dit_offload,
                    **text_embeds_dict,
                )
    finally:
        runner.set_profiler(None)

    with outer_prof.stage("gen.postprocess_rearrange", sync_cuda=True):
        samples = [
            (rearrange(video[:, None], "c t h w -> t c h w") if video.ndim == 3 else rearrange(video, "c t h w -> t c h w"))
            for video in video_tensors
        ]
        del video_tensors

    return samples


# ------------------------------- main ------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_video", type=str, required=True, help="Path to ONE video (or image) file.")
    parser.add_argument("--output_dir", type=str, default="./results_bench")
    parser.add_argument("--seed", type=int, default=22)

    parser.add_argument("--res_h", type=int, default=480)
    parser.add_argument("--res_w", type=int, default=854)

    parser.add_argument("--sp_size", type=int, default=1)
    parser.add_argument("--out_fps", type=float, default=None)

    # Benchmark controls
    parser.add_argument("--runs", type=int, default=3, help="Number of timed runs.")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs (not counted).")
    parser.add_argument("--sample_steps", type=int, default=1)
    parser.add_argument("--cfg_scale", type=float, default=1.0)
    parser.add_argument("--cfg_rescale", type=float, default=0.0)

    # Offload
    parser.add_argument("--dit_offload", action="store_true", help="Enable dit_offload inside runner.inference().")
    parser.add_argument("--no_dit_offload", action="store_true", help="Force disable offload (benchmark pure inference).")

    # Profiling controls
    parser.add_argument("--no_profile_stages", action="store_true", help="Disable per-stage breakdown prints.")

    # Optional save
    parser.add_argument("--save_output", action="store_true")
    args = parser.parse_args()

    profile_stages = (not args.no_profile_stages)

    if args.no_dit_offload:
        dit_offload = False
    else:
        dit_offload = bool(args.dit_offload)  # default False unless specified

    # ---------------- init stages ---------------- #
    init_prof = StageRecorder(enabled=profile_stages and _rank0(), sync_cuda=True)

    with init_prof.stage("init.configure_runner", sync_cuda=False):
        runner = configure_runner(args.sp_size)

    with init_prof.stage("init.configure_diffusion", sync_cuda=False):
        runner.config.diffusion.cfg.scale = args.cfg_scale
        runner.config.diffusion.cfg.rescale = args.cfg_rescale
        runner.config.diffusion.timesteps.sampling.steps = args.sample_steps
        runner.configure_diffusion()

    with init_prof.stage("init.set_seed", sync_cuda=False):
        set_seed(args.seed, same_across_ranks=True)

    # transforms
    video_transform = Compose(
        [
            NaResize(
                resolution=(args.res_h * args.res_w) ** 0.5,
                mode="area",
                downsample_only=False,
            ),
            Lambda(lambda x: torch.clamp(x, 0.0, 1.0)),
            DivisibleCrop((16, 16)),
            Normalize(0.5, 0.5),
            Rearrange("t c h w -> c t h w"),
        ]
    )

    with init_prof.stage("init.load_text_embeds_cpu", sync_cuda=False):
        text_embeds = _load_text_embeds_once()

    in_path = args.input_video
    if not os.path.exists(in_path):
        raise FileNotFoundError(in_path)

    with init_prof.stage("init.read_input_cpu", sync_cuda=False):
        if is_image_file(in_path):
            if args.sp_size > 1:
                raise ValueError("sp_size must be 1 for image inputs.")
            video = read_image(in_path).unsqueeze(0) / 255.0  # [T=1,C,H,W]
            fps = args.out_fps if args.out_fps is not None else 1.0
        else:
            video, _, info = read_video(in_path, output_format="TCHW")
            video = video / 255.0
            fps = args.out_fps if args.out_fps is not None else float(info["video_fps"])

    if _rank0():
        print(f"[Input] {in_path}")
        print(f"[Input] raw video tensor: {tuple(video.shape)} (T,C,H,W), fps={fps}")
        if profile_stages:
            print(f"[Env] device={get_device()}, sp_size={args.sp_size}, sp_rank={get_sequence_parallel_rank()}/{get_sequence_parallel_world_size()}")

    # CPU->GPU + transform
    with init_prof.stage("init.video_to_gpu", sync_cuda=True):
        video = video.to(get_device(), non_blocking=True)

    with init_prof.stage("init.video_transform", sync_cuda=True):
        cond = video_transform(video)  # [C,T,H,W] normalized
    ori_length = int(cond.size(1))

    with init_prof.stage("init.cut_videos", sync_cuda=True):
        cond = cut_videos(cond, args.sp_size)

    # VAE encode once (include model moves)
    with init_prof.stage("init.dit_to_cpu", sync_cuda=True):
        runner.dit.to("cpu")
    with init_prof.stage("init.vae_to_cuda", sync_cuda=True):
        runner.vae.to(get_device())
    with init_prof.stage("init.vae_encode_once", sync_cuda=True):
        cond_latents = runner.vae_encode([cond])  # list length 1
    with init_prof.stage("init.vae_to_cpu", sync_cuda=True):
        runner.vae.to("cpu")
    with init_prof.stage("init.dit_to_cuda", sync_cuda=True):
        runner.dit.to(get_device())

    # move text embeds to GPU once
    with init_prof.stage("init.text_embeds_to_gpu", sync_cuda=True):
        for i, emb in enumerate(text_embeds["texts_pos"]):
            text_embeds["texts_pos"][i] = emb.to(get_device(), non_blocking=True)
        for i, emb in enumerate(text_embeds["texts_neg"]):
            text_embeds["texts_neg"][i] = emb.to(get_device(), non_blocking=True)

    if _rank0() and profile_stages:
        init_total = sum(init_prof.last().values()) if init_prof.last() else 0.0
        _print_breakdown("[Init Stage Breakdown]", init_total, init_prof.last())

    # ---------------- warmup ---------------- #
    for _ in range(max(0, args.warmup)):
        _ = generation_step(
            runner,
            text_embeds,
            cond_latents=cond_latents,
            outer_prof=StageRecorder(enabled=False),
            inner_prof=StageRecorder(enabled=False),
            dit_offload=dit_offload,
        )
        _cuda_sync()
        gc.collect()
        if _has_cuda():
            torch.cuda.empty_cache()

    # ---------------- timed runs ---------------- #
    outer_all = StageRecorder(enabled=profile_stages and _rank0(), sync_cuda=True)
    inner_all = StageRecorder(enabled=profile_stages and _rank0(), sync_cuda=True)

    total_times: List[float] = []

    # peak vram across runs (global max among ranks)
    global_peak_alloc_gb = 0.0
    global_peak_reserved_gb = 0.0

    last_samples = None

    for r in range(args.runs):
        outer_prof = StageRecorder(enabled=profile_stages and _rank0(), sync_cuda=True)
        inner_prof = StageRecorder(enabled=profile_stages and _rank0(), sync_cuda=True)

        # reset peak memory stats before each timed run
        if _has_cuda():
            _cuda_sync()
            torch.cuda.reset_peak_memory_stats()

        _cuda_sync()
        t0 = time.perf_counter()

        last_samples = generation_step(
            runner,
            text_embeds,
            cond_latents=cond_latents,
            outer_prof=outer_prof,
            inner_prof=inner_prof,
            dit_offload=dit_offload,
        )

        _cuda_sync()
        t1 = time.perf_counter()
        dt_total = t1 - t0
        total_times.append(dt_total)

        # measure peak memory (local -> global max)
        if _has_cuda():
            peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
            peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
        else:
            peak_alloc, peak_reserved = 0.0, 0.0

        peak_alloc_global = _allreduce_max_float(peak_alloc)
        peak_reserved_global = _allreduce_max_float(peak_reserved)
        global_peak_alloc_gb = max(global_peak_alloc_gb, peak_alloc_global)
        global_peak_reserved_gb = max(global_peak_reserved_gb, peak_reserved_global)

        if _rank0():
            print(f"\n[Run {r+1}/{args.runs}] total wall time: {dt_total:.4f} s  (dit_offload={dit_offload})")
            print(f"[Peak VRAM] local alloc={peak_alloc:.2f} GB | local reserved={peak_reserved:.2f} GB")
            print(f"[Peak VRAM] GLOBAL MAX alloc={peak_alloc_global:.2f} GB | reserved={peak_reserved_global:.2f} GB")

            if profile_stages:
                _print_breakdown("  [Outer breakdown]", dt_total, outer_prof.last())
                inner_total = sum(inner_prof.last().values()) if inner_prof.last() else 0.0
                _print_breakdown("  [Inner breakdown (inside runner.inference)]", inner_total, inner_prof.last())

        # aggregate mean
        if profile_stages and _rank0():
            for k, v in outer_prof.last().items():
                outer_all.records[k].append(v)
            for k, v in inner_prof.last().items():
                inner_all.records[k].append(v)

        gc.collect()
        if _has_cuda():
            torch.cuda.empty_cache()

    # ---------------- summary ---------------- #
    if _rank0():
        total_sum = sum(total_times) if total_times else 0.0
        avg_t = total_sum / max(1, len(total_times))

        print("\n================== [Benchmark Summary] ==================")
        print(f"[Summary] runs={args.runs}, warmup={args.warmup}, res={args.res_h}x{args.res_w}, sp_size={args.sp_size}")
        print(f"[Summary] total times: {[round(x, 4) for x in total_times]}")
        print(f"[Summary] total={_fmt_s(total_sum)} | avg/run={_fmt_s(avg_t)}")
        print(f"[Summary] GLOBAL Peak VRAM alloc={global_peak_alloc_gb:.2f} GB | reserved={global_peak_reserved_gb:.2f} GB")

        if profile_stages:
            outer_mean = outer_all.mean()
            inner_mean = inner_all.mean()

            outer_sorted = OrderedDict(sorted(outer_mean.items(), key=lambda kv: kv[0]))
            inner_sorted = OrderedDict(sorted(inner_mean.items(), key=lambda kv: kv[0]))

            print("\n[Avg Outer Stage Times]")
            for k, v in outer_sorted.items():
                print(f"  - {k:36s} {_fmt_s(v)}")

            print("\n[Avg Inner Stage Times (inside runner.inference)]")
            for k, v in inner_sorted.items():
                print(f"  - {k:36s} {_fmt_s(v)}")

            print("\n[Hint]")
            print("  - 如果 inner 里 infer.vae_decode_total / vae_decode.forward 很大：VAE decode 是瓶颈。")
            print("  - 如果 inner 里 infer.dit_to_cpu / infer.dit_to_cuda 很大：offload 在吞时间。")
            print("  - 如果 outer 里 gen.sync_data 很大：分布式同步在卡你。")

    # ---------------- optional save output (last run only) ---------------- #
    if args.save_output and _rank0() and last_samples is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        sample = last_samples[0]  # [T,C,H,W] in [-1,1] typically
        if ori_length < sample.shape[0]:
            sample = sample[:ori_length]

        # Convert input for colorfix reference
        input_ref = rearrange(cond, "c t h w -> t c h w")
        t_save0 = time.perf_counter()
        if use_colorfix:
            sample_fix = wavelet_reconstruction(sample.to("cpu"), input_ref[: sample.size(0)].to("cpu"))
        else:
            sample_fix = sample.to("cpu")

        sample_fix = rearrange(sample_fix, "t c h w -> t h w c")
        sample_fix = sample_fix.clip(-1, 1).mul_(0.5).add_(0.5).mul_(255).round()
        sample_fix = sample_fix.to(torch.uint8).numpy()

        out_name = os.path.join(args.output_dir, os.path.basename(in_path))
        if sample_fix.shape[0] == 1:
            mediapy.write_image(out_name, sample_fix.squeeze(0))
        else:
            mediapy.write_video(out_name, sample_fix, fps=fps)
        t_save1 = time.perf_counter()
        print(f"[Saved] {out_name} | save_time={_fmt_s(t_save1 - t_save0)}")


if __name__ == "__main__":
    main()

