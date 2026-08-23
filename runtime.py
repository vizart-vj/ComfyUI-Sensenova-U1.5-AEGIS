from __future__ import annotations

import copy
import gc
import importlib.util
import sys
from contextlib import contextmanager
from types import MethodType
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from tqdm.auto import tqdm

MODEL_TYPE = "SENSENOVA_U15_AEGIS_MODEL"
LAYERS_ATTR = "language_model.model.layers"

VRAM_MODES = ("aegis", "balanced", "low", "full")
DEFAULT_VRAM_MODE = "aegis"

AEGIS_PREFETCH = 4
AEGIS_VRAM_FRACTION = 0.94
AEGIS_HEADROOM_GIB = 2.0
AEGIS_ACTIVATION_RESERVE_GIB = 3.0

_NODE_ROOT = Path(__file__).resolve().parent
_VENDOR_ROOT = _NODE_ROOT / "_vendor"
_SHARED_VENDOR_ROOT = _NODE_ROOT.parent.parent / "models" / "sensenova_runtime" / "comfyui-v0.2.0"
_HELPER_ROOT = _NODE_ROOT / "_helpers"
_BUNDLED_HELPER_ROOT = _NODE_ROOT / "_helpers_bundled"
_CONFIG_ROOT = _NODE_ROOT / "SenseNova-U1.5-8B-MoT"

_NORM_MEAN = (0.5, 0.5, 0.5)
_NORM_STD = (0.5, 0.5, 0.5)


def _activate_vendored_runtime() -> None:
    local_init = _VENDOR_ROOT / "sensenova_u1" / "__init__.py"
    shared_init = _SHARED_VENDOR_ROOT / "sensenova_u1" / "__init__.py"
    if local_init.is_file():
        runtime_root = _VENDOR_ROOT
    elif shared_init.is_file():
        runtime_root = _SHARED_VENDOR_ROOT
    else:
        raise RuntimeError(
            "Official SenseNova runtime is missing. Restart ComfyUI so the "
            "AEGIS zero-touch auto-installer can restore it."
        )

    vendor_str = str(runtime_root)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)


def _load_helper(name: str):
    bundled = _BUNDLED_HELPER_ROOT / f"{name}.py"
    path = bundled if bundled.is_file() else (_HELPER_ROOT / f"{name}.py")
    if not path.is_file():
        raise RuntimeError(
            f"Required helper {path.name} is missing. Run install_requirements.bat."
        )
    module_name = f"_sensenova_aegis_{name}"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load helper module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_runtime():
    _activate_vendored_runtime()
    import sensenova_u1
    from sensenova_u1.utils import offload_layers_async, offload_layers_sync
    from .runtime_compat import install_attention_safety

    effective = install_attention_safety(sensenova_u1)
    return sensenova_u1, offload_layers_async, offload_layers_sync




@contextmanager
def _console_progress(model: Any, total_steps: int, label: str = "SenseNova U1.5"):
    """Progress tied to the real denoise predictor calls.

    SenseNova can call `_t2i_predict_v` multiple times for the same denoise
    timestep (CFG/image-CFG branches). We update tqdm only when the timestep
    value changes, so one visible tick corresponds to one actual sampling step.
    """
    import inspect

    total_steps = max(1, int(total_steps))
    predictor_name = "_t2i_predict_v"
    if not hasattr(model, predictor_name):
        # Do not show a fake/stuck bar if the runtime API changes.
        print(f"[SenseNova U1.5][progress] {predictor_name} not found; console progress disabled.")
        yield
        return

    original = getattr(model, predictor_name)
    try:
        signature = inspect.signature(original)
    except Exception:
        signature = None

    bar = tqdm(
        total=total_steps,
        desc=label,
        unit="step",
        dynamic_ncols=True,
        leave=True,
        mininterval=0.1,
    )
    last_token = object()
    steps_seen = 0

    def _scalar_token(value):
        if torch.is_tensor(value):
            if value.numel() == 0:
                return None
            # Timestep tensors are tiny scalars/vectors. One item() per branch is
            # negligible compared with a transformer forward and gives exact
            # distinct-step detection.
            flat = value.detach().reshape(-1)
            try:
                return round(float(flat[0].item()), 10)
            except Exception:
                return ("tensor", tuple(value.shape), str(value.dtype))
        if isinstance(value, (int, float)):
            return round(float(value), 10)
        return value

    def wrapped(*args, **kwargs):
        nonlocal last_token, steps_seen
        token = None

        if signature is not None:
            try:
                bound = signature.bind_partial(*args, **kwargs)
                for name in (
                    "timestep",
                    "timesteps",
                    "time_step",
                    "time_steps",
                    "t",
                    "time",
                ):
                    if name in bound.arguments:
                        token = _scalar_token(bound.arguments[name])
                        break
            except Exception:
                pass

        # Keyword fallback for versions whose signature is wrapped by decorators.
        if token is None:
            for name in ("timestep", "timesteps", "time_step", "t"):
                if name in kwargs:
                    token = _scalar_token(kwargs[name])
                    break

        if token is not None and token != last_token and steps_seen < total_steps:
            last_token = token
            steps_seen += 1
            bar.update(1)

        return original(*args, **kwargs)

    setattr(model, predictor_name, wrapped)
    try:
        yield
    finally:
        try:
            setattr(model, predictor_name, original)
        except Exception:
            pass
        # If a future runtime hides the timestep argument, don't lie by filling
        # the bar to 100%; leave the observed count visible for diagnostics.
        bar.close()

def _dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _checkpoint_format(path: str) -> str:
    if not path.lower().endswith(".safetensors"):
        raise ValueError("SenseNova U1.5 loader accepts only .safetensors.")
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
    if any(k.endswith(".comfy_quant") for k in keys):
        return "int8_convrot"
    raise ValueError(
        "This AEGIS build currently expects the local SenseNova U1.5 "
        "INT8 ConvRot single-file checkpoint (.comfy_quant markers not found)."
    )


def _is_pruned(path: str) -> bool:
    with safe_open(path, framework="pt", device="cpu") as f:
        return "language_model.lm_head.weight" not in set(f.keys())


def comfy_to_pil(image: torch.Tensor) -> list[Image.Image]:
    arr = (image.detach().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return [Image.fromarray(x[..., 0] if x.shape[-1] == 1 else x) for x in arr]


def model_tensor_to_comfy(batch: torch.Tensor) -> torch.Tensor:
    if batch.ndim == 3:
        batch = batch.unsqueeze(0)
    mean = torch.tensor(_NORM_MEAN, device=batch.device, dtype=batch.dtype).view(1, 3, 1, 1)
    std = torch.tensor(_NORM_STD, device=batch.device, dtype=batch.dtype).view(1, 3, 1, 1)
    return ((batch.float() * std + mean).clamp(0, 1)).permute(0, 2, 3, 1).cpu()


@dataclass
class SenseNovaU15Runtime:
    checkpoint_path: str
    device: str
    dtype_name: str
    attention: str
    vram_mode: str
    model: Any
    tokenizer: Any
    quantization_format: str
    quant_load_info: dict[str, Any]
    lora_path: str | None = None
    lora_strength: float = 1.0

    def clone_with_lora(self, path: str, strength: float = 1.0) -> "SenseNovaU15Runtime":
        clone = copy.copy(self)
        clone.lora_path = path
        clone.lora_strength = float(strength)
        return clone

    @contextmanager
    def _lora_ctx(self):
        if not self.lora_path:
            yield
            return
        helper = _load_helper("lora_runtime")
        lora = helper.load_sensenova_lora(self.lora_path, self.lora_strength)
        with lora.apply(self.model, _dtype(self.dtype_name)):
            yield

    @contextmanager
    def execution_model(self) -> Iterator[Any]:
        _, offload_async, offload_sync = _import_runtime()
        self.model.eval()
        with self._lora_ctx():
            if self.vram_mode == "full":
                self.model.to(self.device)
                try:
                    yield self.model
                finally:
                    self.model.to("cpu")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                return

            target = torch.device(self.device)
            if self.vram_mode == "low":
                ctx = offload_sync(
                    self.model, LAYERS_ATTR, target,
                    keep_generation_resident=False,
                    fast_vram_fraction=0.75,
                    fast_vram_headroom_gib=4.0,
                    fast_activation_reserve_gib=5.0,
                    fast_vram_budget_gib=None,
                )
                prefetch = 1
            elif self.vram_mode == "balanced":
                ctx = offload_async(
                    self.model, LAYERS_ATTR, target, prefetch_count=2,
                    keep_generation_resident=False,
                    fast_vram_fraction=0.82,
                    fast_vram_headroom_gib=3.5,
                    fast_activation_reserve_gib=4.5,
                    fast_vram_budget_gib=None,
                )
                prefetch = 2
            elif self.vram_mode == "aegis":
                ctx = offload_async(
                    self.model, LAYERS_ATTR, target, prefetch_count=AEGIS_PREFETCH,
                    keep_generation_resident=True,
                    fast_vram_fraction=AEGIS_VRAM_FRACTION,
                    fast_vram_headroom_gib=AEGIS_HEADROOM_GIB,
                    fast_activation_reserve_gib=AEGIS_ACTIVATION_RESERVE_GIB,
                    fast_vram_budget_gib=None,
                )
                prefetch = AEGIS_PREFETCH
            else:
                raise ValueError(self.vram_mode)

            with ctx as wrapped:
                if torch.cuda.is_available():
                    free_b, total_b = torch.cuda.mem_get_info(target)
                    print(
                        "[SenseNova U1.5][AEGIS] "
                        f"mode={self.vram_mode} prefetch={prefetch} "
                        f"free={free_b/1024**3:.2f}/{total_b/1024**3:.2f} GiB "
                        f"resident_generation={self.vram_mode == 'aegis'} "
                        f"fraction={AEGIS_VRAM_FRACTION:.2f} "
                        f"headroom={AEGIS_HEADROOM_GIB:.1f}GiB "
                        f"activation_reserve={AEGIS_ACTIVATION_RESERVE_GIB:.1f}GiB"
                    )
                yield wrapped


def load_runtime(
    checkpoint_path: str,
    device: str,
    dtype_name: str,
    attention: str,
    vram_mode: str,
) -> SenseNovaU15Runtime:
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    if not _CONFIG_ROOT.is_dir():
        raise RuntimeError("Local SenseNova config/tokenizer bundle is missing. Run install_requirements.bat.")

    fmt = _checkpoint_format(checkpoint_path)
    sensenova_u1, _, _ = _import_runtime()
    try:
        sensenova_u1.set_attn_backend(attention)
    except RuntimeError as exc:
        if attention == "flash":
            print(f"[SenseNova U1.5][attention] {exc} Falling back to SDPA.")
            sensenova_u1.set_attn_backend("sdpa")
        else:
            raise

    from .runtime_compat import install_attention_safety
    effective_attention = install_attention_safety(sensenova_u1)

    print(f"[SenseNova U1.5] LOCAL checkpoint: {checkpoint_path}")
    print("[SenseNova U1.5] Network model download: DISABLED")
    print(f"[SenseNova U1.5] format={fmt} vram_mode={vram_mode} attention={attention} effective_attention={effective_attention}")

    config = AutoConfig.from_pretrained(str(_CONFIG_ROOT), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(_CONFIG_ROOT), local_files_only=True)

    # Build only the module graph. Real weights are assigned directly from the local
    # ConvRot checkpoint, so there is no duplicate full-precision model allocation.
    with init_empty_weights():
        model = AutoModel.from_config(config)

    if _is_pruned(checkpoint_path) and hasattr(model, "language_model"):
        lm = getattr(model, "language_model")
        if hasattr(lm, "lm_head"):
            lm.lm_head = torch.nn.Identity()

    convrot = _load_helper("convrot_loader")
    info = convrot.load_convrot_into_meta_model(
        model,
        checkpoint_path,
        device="cpu",
        dtype=_dtype(dtype_name),
        strict=False,
        verbose=True,
    )

    if int(info.get("int8", 0)) <= 0:
        raise RuntimeError("ConvRot loader did not materialize any INT8 layers.")
    leftovers = info.get("meta_materialized", [])
    if leftovers:
        raise RuntimeError(
            "Checkpoint/config mismatch left meta tensors uninitialized: "
            + ", ".join(leftovers[:8])
        )

    model.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        "[SenseNova U1.5] local load complete: "
        f"int8_layers={info.get('int8', 0)} missing={len(info.get('missing_keys', []))} "
        f"unexpected={len(info.get('unexpected_keys', []))}"
    )

    return SenseNovaU15Runtime(
        checkpoint_path=checkpoint_path,
        device=device,
        dtype_name=dtype_name,
        attention=attention,
        vram_mode=vram_mode,
        model=model,
        tokenizer=tokenizer,
        quantization_format=fmt,
        quant_load_info=info,
    )


console_progress = _console_progress
