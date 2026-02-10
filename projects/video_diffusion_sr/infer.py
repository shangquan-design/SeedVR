from typing import List, Optional, Tuple, Union, Dict
import os
import time
import inspect
from contextlib import contextmanager
from collections import defaultdict, OrderedDict

import torch
from einops import rearrange
from omegaconf import DictConfig, ListConfig
from torch import Tensor

from common.config import create_object
from common.decorators import log_on_entry, log_runtime
from common.diffusion import (
    classifier_free_guidance_dispatcher,
    create_sampler_from_config,
    create_sampling_timesteps_from_config,
    create_schedule_from_config,
)
from common.distributed import (
    get_device,
    get_global_rank,
)
from common.distributed.meta_init_utils import (
    meta_non_persistent_buffer_init_fn,
)
from models.dit_v2 import na


# ----------------------------- small utils ----------------------------- #

def _has_cuda() -> bool:
    return torch.cuda.is_available() and ("cuda" in str(get_device()))

def _cuda_sync():
    if _has_cuda():
        torch.cuda.synchronize()

def _rank0() -> bool:
    return get_global_rank() == 0

def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name, None)
    if v is None:
        return default
    v = v.strip().lower()
    return v in ("1", "true", "yes", "y", "on")

def _env_float(name: str, default: float) -> float:
    v = os.getenv(name, None)
    if v is None:
        return default
    try:
        return float(v)
    except Exception:
        return default

def _module_device(module: torch.nn.Module) -> torch.device:
    # best-effort: find first parameter/buffer device
    for p in module.parameters(recurse=True):
        return p.device
    for b in module.buffers(recurse=True):
        return b.device
    return torch.device("cpu")


# ----------------------------- profiler ----------------------------- #

class StageRecorder:
    """
    Recorder that supports:
      with rec.stage("name", sync_cuda=True): ...
    """
    def __init__(self, enabled: bool = True, sync_cuda: bool = True):
        self.enabled = enabled
        self.sync_cuda = sync_cuda
        self.records: Dict[str, List[float]] = defaultdict(list)
        self._last: "OrderedDict[str, float]" = OrderedDict()

    @contextmanager
    def stage(self, name: str, sync_cuda: Optional[bool] = None):
        if not self.enabled:
            yield
            return
        do_sync = self.sync_cuda if sync_cuda is None else sync_cuda
        if do_sync:
            _cuda_sync()
        t0 = time.perf_counter()
        yield
        if do_sync:
            _cuda_sync()
        dt = time.perf_counter() - t0
        self.records[name].append(dt)
        self._last[name] = dt

    def last(self) -> "OrderedDict[str, float]":
        return self._last

    def mean(self) -> Dict[str, float]:
        return {k: (sum(v) / max(1, len(v))) for k, v in self.records.items()}


# ----------------------------- compile wrapper ----------------------------- #

class _VaeDecodeSampleWrapper(torch.nn.Module):
    """
    Only compile the decode->sample path, to avoid Dynamo/Inductor touching DiT/sampler logic.
    """
    def __init__(self, vae: torch.nn.Module):
        super().__init__()
        self.vae = vae

    def forward(self, latent_5d: torch.Tensor) -> torch.Tensor:
        # latent_5d: [B, C, T, H, W] (or whatever your vae expects)
        return self.vae.decode(latent_5d).sample


# ----------------------------- main class ----------------------------- #

class VideoDiffusionInfer():
    def __init__(self, config: DictConfig):
        self.config = config
        self.device = "cuda"
        self._profiler: Optional[StageRecorder] = None  # external hook

        # ---- speed knobs (env-controlled, safe defaults) ----
        # 1) slicing/tiling: keep default OFF (same as your current commented call)
        self._vae_enable_slicing = _env_bool("SEEDVR_VAE_SLICING", default=False)
        self._vae_slicing_scale = _env_float("SEEDVR_VAE_SLICING_SCALE", default=1.0)

        # 2) cudnn benchmark + channels_last_3d: default ON
        self._cudnn_benchmark = _env_bool("SEEDVR_CUDNN_BENCHMARK", default=True)
        self._vae_channels_last_3d = _env_bool("SEEDVR_VAE_CHANNELS_LAST3D", default=False)

        # 3) torch.compile decode: default ON, fail-safe fallback to eager
        self._vae_compile_decode = _env_bool("SEEDVR_VAE_COMPILE", default=True)
        self._vae_compile_mode = os.getenv("SEEDVR_VAE_COMPILE_MODE", "max-overhead")  # or "max-autotune"
        self._vae_decode_compiled: Optional[torch.nn.Module] = None
        self._vae_decode_compiled_key: Optional[Tuple[str, str]] = None  # (device_str, dtype_str)
        self._vae_compile_failed: bool = False

    def set_profiler(self, profiler: Optional[StageRecorder]):
        self._profiler = profiler

    @contextmanager
    def _profile(self, name: str, sync_cuda: bool = True):
        if self._profiler is None:
            yield
        else:
            with self._profiler.stage(name, sync_cuda=sync_cuda):
                yield

    # ----------------------------- slicing policy ----------------------------- #

    def _apply_vae_slicing_policy(self):
        if not hasattr(self.vae, "set_causal_slicing"):
            return

        # If user didn't enable slicing, try to explicitly disable when possible.
        if not self._vae_enable_slicing:
            try:
                sig = inspect.signature(self.vae.set_causal_slicing)
                params = sig.parameters
                kwargs = {}
                # common patterns
                if "enabled" in params:
                    kwargs["enabled"] = False
                elif "use_slicing" in params:
                    kwargs["use_slicing"] = False
                elif "slicing" in params:
                    kwargs["slicing"] = None
                # If no known key, just don't call.
                if kwargs:
                    self.vae.set_causal_slicing(**kwargs)
                    if _rank0():
                        print(f"[VAE] causal_slicing disabled via {kwargs}")
            except Exception as e:
                if _rank0():
                    print(f"[VAE] causal_slicing disable skipped (non-fatal): {type(e).__name__}: {e}")
            return

        # Enable slicing: use config.vae.slicing if exists, and optionally scale it up
        slicing_cfg = None
        if hasattr(self.config, "vae") and self.config.vae is not None:
            slicing_cfg = self.config.vae.get("slicing", None)

        if slicing_cfg is None:
            if _rank0():
                print("[VAE] SEEDVR_VAE_SLICING=1 but config.vae.slicing not found, skip enabling.")
            return

        # Filter kwargs by signature to avoid unexpected keys
        try:
            sig = inspect.signature(self.vae.set_causal_slicing)
            valid = set(sig.parameters.keys())
            kwargs = {k: slicing_cfg[k] for k in slicing_cfg.keys() if k in valid}

            # scale common integer knobs to “bigger tiles/slices = fewer decode calls = faster but more VRAM”
            if self._vae_slicing_scale != 1.0:
                scale = self._vae_slicing_scale
                for k, v in list(kwargs.items()):
                    if isinstance(v, (int, float)) and any(t in k.lower() for t in ["tile", "slice", "chunk", "window"]):
                        nv = int(round(v * scale)) if isinstance(v, int) else float(v * scale)
                        kwargs[k] = nv

            self.vae.set_causal_slicing(**kwargs)
            if _rank0():
                print(f"[VAE] causal_slicing enabled: {kwargs} (scale={self._vae_slicing_scale})")
        except Exception as e:
            if _rank0():
                print(f"[VAE] causal_slicing enable failed (non-fatal): {type(e).__name__}: {e}")

    # ----------------------------- compile decode ----------------------------- #

    def _maybe_compile_vae_decode(self, device: torch.device, dtype: torch.dtype):
        if (not self._vae_compile_decode) or self._vae_compile_failed:
            return
        if not _has_cuda():
            return
        if device.type != "cuda":
            return

        key = (str(device), str(dtype))
        if self._vae_decode_compiled is not None and self._vae_decode_compiled_key == key:
            return

        # Build wrapper on current vae instance
        wrapper = _VaeDecodeSampleWrapper(self.vae).eval()

        try:
            # torch.compile can fail depending on operators; we fallback to eager automatically
            with self._profile("vae_decode.compile", sync_cuda=True):
                compiled = torch.compile(wrapper, mode=self._vae_compile_mode, fullgraph=False)
            self._vae_decode_compiled = compiled
            self._vae_decode_compiled_key = key
            if _rank0():
                print(f"[VAE] torch.compile enabled for decode(sample). mode={self._vae_compile_mode}, key={key}")
        except Exception as e:
            self._vae_compile_failed = True
            self._vae_decode_compiled = None
            self._vae_decode_compiled_key = None
            if _rank0():
                print(f"[VAE] torch.compile decode failed -> fallback eager. ({type(e).__name__}: {e})")

    # ----------------------------- conditioning ----------------------------- #

    def get_condition(self, latent: Tensor, latent_blur: Tensor, task: str) -> Tensor:
        t, h, w, c = latent.shape
        cond = torch.zeros([t, h, w, c + 1], device=latent.device, dtype=latent.dtype)
        if task == "t2v" or t == 1:
            if task == "sr":
                cond[:, ..., :-1] = latent_blur[:]
                cond[:, ..., -1:] = 1.0
            return cond
        if task == "i2v":
            cond[:1, ..., :-1] = latent[:1]
            cond[:1, ..., -1:] = 1.0
            return cond
        if task == "v2v":
            cond[:2, ..., :-1] = latent[:2]
            cond[:2, ..., -1:] = 1.0
            return cond
        if task == "sr":
            cond[:, ..., :-1] = latent_blur[:]
            cond[:, ..., -1:] = 1.0
            return cond
        raise NotImplementedError

    # ----------------------------- model load ----------------------------- #

    @log_on_entry
    @log_runtime
    def configure_dit_model(self, device="cuda", checkpoint=None):
        with torch.device(self.device):
            self.dit = create_object(self.config.dit.model)
        self.dit.set_gradient_checkpointing(self.config.dit.gradient_checkpoint)

        if checkpoint:
            state = torch.load(
                checkpoint,
                map_location=self.device,
                mmap=True,
                weights_only=True,
            )
            loading_info = self.dit.load_state_dict(state, strict=True, assign=True)
            if _rank0():
                print(f"Loading pretrained ckpt from {checkpoint}")
                print(f"Loading info: {loading_info}")
            self.dit = meta_non_persistent_buffer_init_fn(self.dit)

        num_params = sum(p.numel() for p in self.dit.parameters() if p.requires_grad)
        if _rank0():
            print(f"DiT trainable parameters: {num_params:,}")

    @log_on_entry
    @log_runtime
    def configure_vae_model(self):
        # global perf knobs (fixed-shape inference usually benefits)
        if self._cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
        # allow tf32 (safe for inference speed; your autocast bf16 will still use tensor cores)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        dtype = getattr(torch, self.config.vae.dtype)
        self.vae = create_object(self.config.vae.model)
        self.vae.requires_grad_(False).eval()
        self.vae.to(device=get_device(), dtype=dtype)

        state = torch.load(
            self.config.vae.checkpoint,
            map_location=get_device(),
            mmap=True,
            weights_only=True,
        )
        self.vae.load_state_dict(state)

        # memory format: channels_last_3d often speeds up 3D conv
        if self._vae_channels_last_3d:
            try:
                self.vae.to(memory_format=torch.channels_last_3d)
                if _rank0():
                    print("[VAE] channels_last_3d enabled for module weights/buffers.")
            except Exception as e:
                if _rank0():
                    print(f"[VAE] channels_last_3d enable failed (non-fatal): {type(e).__name__}: {e}")

        # slicing policy (default OFF; can enable via env)
        self._apply_vae_slicing_policy()

    # ------------------------------ Diffusion ------------------------------ #

    def configure_diffusion(self):
        self.schedule = create_schedule_from_config(
            config=self.config.diffusion.schedule,
            device=get_device(),
        )
        self.sampling_timesteps = create_sampling_timesteps_from_config(
            config=self.config.diffusion.timesteps.sampling,
            schedule=self.schedule,
            device=get_device(),
        )
        self.sampler = create_sampler_from_config(
            config=self.config.diffusion.sampler,
            schedule=self.schedule,
            timesteps=self.sampling_timesteps,
        )

    # -------------------------------- Helper ------------------------------- #

    @torch.inference_mode()
    def vae_encode(self, samples: List[Tensor]) -> List[Tensor]:
        use_sample = self.config.vae.get("use_sample", True)
        latents = []
        if len(samples) > 0:
            device = get_device()
            dtype = getattr(torch, self.config.vae.dtype)
            scale = self.config.vae.scaling_factor
            shift = self.config.vae.get("shifting_factor", 0.0)

            if isinstance(scale, ListConfig):
                scale = torch.tensor(scale, device=device, dtype=dtype)
            if isinstance(shift, ListConfig):
                shift = torch.tensor(shift, device=device, dtype=dtype)

            if self.config.vae.grouping:
                with self._profile("vae_encode.pack", sync_cuda=False):
                    batches, indices = na.pack(samples)
            else:
                batches = [sample.unsqueeze(0) for sample in samples]
                indices = None

            for sample in batches:
                with self._profile("vae_encode.to_device", sync_cuda=True):
                    sample = sample.to(device, dtype)
                    if self._vae_channels_last_3d and sample.ndim == 5:
                        sample = sample.contiguous(memory_format=torch.channels_last_3d)

                if hasattr(self.vae, "preprocess"):
                    with self._profile("vae_encode.preprocess", sync_cuda=True):
                        sample = self.vae.preprocess(sample)

                with self._profile("vae_encode.forward", sync_cuda=True):
                    if use_sample:
                        latent = self.vae.encode(sample).latent
                    else:
                        latent = self.vae.encode(sample).posterior.mode().squeeze(2)

                latent = latent.unsqueeze(2) if latent.ndim == 4 else latent
                latent = rearrange(latent, "b c ... -> b ... c")
                latent = (latent - shift) * scale
                latents.append(latent)

            if self.config.vae.grouping:
                with self._profile("vae_encode.unpack", sync_cuda=False):
                    latents = na.unpack(latents, indices)
            else:
                latents = [latent.squeeze(0) for latent in latents]

        return latents

    @torch.inference_mode()
    def vae_decode(self, latents: List[Tensor]) -> List[Tensor]:
        """
        Key accel points:
          - channels_last_3d for latent_5d + VAE weights
          - torch.compile wrapper for decode(sample)
          - slicing can be disabled/enlarged via env (done in configure_vae_model)
        """
        samples = []
        if len(latents) > 0:
            device = get_device()
            dtype = getattr(torch, self.config.vae.dtype)

            # Ensure VAE is on correct device/dtype (avoid redundant .to cost)
            with self._profile("vae_decode.ensure_device", sync_cuda=True):
                if _module_device(self.vae) != torch.device(device):
                    self.vae.to(device)
                # (dtype is generally set in configure_vae_model; keep here conservative)
                # if needed: self.vae.to(device=device, dtype=dtype)
                if self._vae_channels_last_3d:
                    try:
                        self.vae.to(memory_format=torch.channels_last_3d)
                    except Exception:
                        pass

            # Try compile (lazy, per device/dtype)
            self._maybe_compile_vae_decode(torch.device(device), dtype)

            scale = self.config.vae.scaling_factor
            shift = self.config.vae.get("shifting_factor", 0.0)

            if isinstance(scale, ListConfig):
                scale = torch.tensor(scale, device=device, dtype=dtype)
            if isinstance(shift, ListConfig):
                shift = torch.tensor(shift, device=device, dtype=dtype)

            if self.config.vae.grouping:
                with self._profile("vae_decode.pack", sync_cuda=False):
                    latents, indices = na.pack(latents)
            else:
                latents = [latent.unsqueeze(0) for latent in latents]
                indices = None

            for latent in latents:
                with self._profile("vae_decode.to_device", sync_cuda=True):
                    latent = latent.to(device, dtype)

                with self._profile("vae_decode.de_norm", sync_cuda=True):
                    latent = latent / scale + shift
                    latent = rearrange(latent, "b ... c -> b c ...")
                    latent = latent.squeeze(2)  # -> [B,C,T,H,W] typically

                    if self._vae_channels_last_3d and latent.ndim == 5:
                        latent = latent.contiguous(memory_format=torch.channels_last_3d)

                # decode forward (compiled if available)
                if self._vae_decode_compiled is not None:
                    with self._profile("vae_decode.forward_compiled", sync_cuda=True):
                        sample = self._vae_decode_compiled(latent)
                else:
                    with self._profile("vae_decode.forward_eager", sync_cuda=True):
                        sample = self.vae.decode(latent).sample

                if hasattr(self.vae, "postprocess"):
                    with self._profile("vae_decode.postprocess", sync_cuda=True):
                        sample = self.vae.postprocess(sample)

                # optional: make output contiguous in default format (avoid surprises downstream)
                if self._vae_channels_last_3d and sample.ndim == 5:
                    sample = sample.contiguous()

                samples.append(sample)

            if self.config.vae.grouping:
                with self._profile("vae_decode.unpack", sync_cuda=False):
                    samples = na.unpack(samples, indices)
            else:
                samples = [sample.squeeze(0) for sample in samples]

        return samples

    def timestep_transform(self, timesteps: Tensor, latents_shapes: Tensor):
        if not self.config.diffusion.timesteps.get("transform", False):
            return timesteps

        vt = self.config.vae.model.get("temporal_downsample_factor", 4)
        vs = self.config.vae.model.get("spatial_downsample_factor", 8)
        frames = (latents_shapes[:, 0] - 1) * vt + 1
        heights = latents_shapes[:, 1] * vs
        widths = latents_shapes[:, 2] * vs

        def get_lin_function(x1, y1, x2, y2):
            m = (y2 - y1) / (x2 - x1)
            b = y1 - m * x1
            return lambda x: m * x + b

        img_shift_fn = get_lin_function(x1=256 * 256, y1=1.0, x2=1024 * 1024, y2=3.2)
        vid_shift_fn = get_lin_function(x1=256 * 256 * 37, y1=1.0, x2=1280 * 720 * 145, y2=5.0)
        shift = torch.where(
            frames > 1,
            vid_shift_fn(heights * widths * frames),
            img_shift_fn(heights * widths),
        )

        timesteps = timesteps / self.schedule.T
        timesteps = shift * timesteps / (1 + (shift - 1) * timesteps)
        timesteps = timesteps * self.schedule.T
        return timesteps

    @torch.inference_mode()
    def inference(
        self,
        noises: List[Tensor],
        conditions: List[Tensor],
        texts_pos: Union[List[str], List[Tensor], List[Tuple[Tensor]]],
        texts_neg: Union[List[str], List[Tensor], List[Tuple[Tensor]]],
        cfg_scale: Optional[float] = None,
        dit_offload: bool = False,
    ) -> List[Tensor]:
        assert len(noises) == len(conditions) == len(texts_pos) == len(texts_neg)
        batch_size = len(noises)
        if batch_size == 0:
            return []

        if cfg_scale is None:
            cfg_scale = self.config.diffusion.cfg.scale

        # Text embeddings flatten
        with self._profile("infer.text_flatten", sync_cuda=False):
            assert type(texts_pos[0]) is type(texts_neg[0])
            if isinstance(texts_pos[0], str):
                text_pos_embeds, text_pos_shapes = self.text_encode(texts_pos)
                text_neg_embeds, text_neg_shapes = self.text_encode(texts_neg)
            elif isinstance(texts_pos[0], tuple):
                text_pos_embeds, text_pos_shapes = [], []
                text_neg_embeds, text_neg_shapes = [], []
                for pos in zip(*texts_pos):
                    emb, shape = na.flatten(pos)
                    text_pos_embeds.append(emb)
                    text_pos_shapes.append(shape)
                for neg in zip(*texts_neg):
                    emb, shape = na.flatten(neg)
                    text_neg_embeds.append(emb)
                    text_neg_shapes.append(shape)
            else:
                text_pos_embeds, text_pos_shapes = na.flatten(texts_pos)
                text_neg_embeds, text_neg_shapes = na.flatten(texts_neg)

        # Latents flatten
        with self._profile("infer.latent_flatten", sync_cuda=False):
            latents, latents_shapes = na.flatten(noises)
            latents_cond, _ = na.flatten(conditions)

        # eval mode
        with self._profile("infer.dit_eval", sync_cuda=False):
            was_training = self.dit.training
            self.dit.eval()

        def _t_batch(t: Tensor) -> Tensor:
            if t.numel() == 1:
                return t.expand(batch_size)
            return t.repeat(batch_size)

        # Sampling
        with self._profile("infer.sampler.sample", sync_cuda=True):
            latents = self.sampler.sample(
                x=latents,
                f=lambda args: classifier_free_guidance_dispatcher(
                    pos=lambda: self.dit(
                        vid=torch.cat([args.x_t, latents_cond], dim=-1),
                        txt=text_pos_embeds,
                        vid_shape=latents_shapes,
                        txt_shape=text_pos_shapes,
                        timestep=_t_batch(args.t),
                    ).vid_sample,
                    neg=lambda: self.dit(
                        vid=torch.cat([args.x_t, latents_cond], dim=-1),
                        txt=text_neg_embeds,
                        vid_shape=latents_shapes,
                        txt_shape=text_neg_shapes,
                        timestep=_t_batch(args.t),
                    ).vid_sample,
                    scale=(
                        cfg_scale
                        if (args.i + 1) / len(self.sampler.timesteps)
                        <= self.config.diffusion.cfg.get("partial", 1)
                        else 1.0
                    ),
                    rescale=self.config.diffusion.cfg.rescale,
                ),
            )

        # exit eval
        with self._profile("infer.dit_restore_trainflag", sync_cuda=False):
            self.dit.train(was_training)

        with self._profile("infer.latent_unflatten", sync_cuda=False):
            latents = na.unflatten(latents, latents_shapes)

        if dit_offload:
            with self._profile("infer.dit_to_cpu", sync_cuda=True):
                self.dit.to("cpu")

        # VAE decode
        with self._profile("infer.vae_decode_total", sync_cuda=True):
            samples = self.vae_decode(latents)

        if dit_offload:
            with self._profile("infer.dit_to_cuda", sync_cuda=True):
                self.dit.to(get_device())

        return samples

