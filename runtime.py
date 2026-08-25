from __future__ import annotations

import copy
import gc
import threading
import weakref
import importlib.util
import sys
from contextlib import contextmanager
from types import MethodType
from dataclasses import dataclass, field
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
    """Reliable per-denoise-step console progress.

    Hooks the real `fm_modules.timestep_embedder` nn.Module instead of guessing
    which outer prediction helper the current SenseNova runtime happens to use.

    The timestep embedder is executed by every denoise forward. CFG / image-CFG
    can execute several forwards for the same timestep, so updates are deduped
    by the actual timestep value.
    """
    total_steps = max(1, int(total_steps))

    # Layer-offload wrappers used by the official runtime proxy the model in
    # slightly different ways across versions. Resolve the first object that
    # exposes fm_modules.timestep_embedder.
    candidates = [model]
    for attr in ("model", "module", "_model", "wrapped_model"):
        try:
            value = getattr(model, attr, None)
        except Exception:
            value = None
        if value is not None and value is not model:
            candidates.append(value)

    target_model = None
    timestep_embedder = None
    for candidate in candidates:
        try:
            fm_modules = getattr(candidate, "fm_modules", None)
            embedder = None if fm_modules is None else fm_modules.get("timestep_embedder")
        except Exception:
            # ModuleDict on some torch versions does not expose .get().
            try:
                fm_modules = getattr(candidate, "fm_modules", None)
                embedder = fm_modules["timestep_embedder"] if fm_modules is not None else None
            except Exception:
                embedder = None
        if embedder is not None and hasattr(embedder, "register_forward_pre_hook"):
            target_model = candidate
            timestep_embedder = embedder
            break

    if timestep_embedder is None:
        print(
            "[SenseNova U1.5][progress] fm_modules.timestep_embedder not found; "
            "console progress disabled."
        )
        yield
        return

    bar = tqdm(
        total=total_steps,
        desc=label,
        unit="step",
        dynamic_ncols=True,
        leave=True,
        mininterval=0.1,
        smoothing=0.15,
    )

    sentinel = object()
    last_timestep = sentinel
    steps_seen = 0

    def _token(value):
        if torch.is_tensor(value):
            if value.numel() == 0:
                return None
            flat = value.detach().reshape(-1)
            try:
                # Timestep is tiny. CPU scalar sync once per model forward is
                # negligible relative to the transformer pass.
                return round(float(flat[0].item()), 10)
            except Exception:
                return ("tensor", tuple(value.shape), str(value.dtype))
        if isinstance(value, (int, float)):
            return round(float(value), 10)
        return repr(value)

    def _pre_hook(module, args):
        nonlocal last_timestep, steps_seen
        if not args:
            return

        token = _token(args[0])
        if token is None:
            return

        if last_timestep is sentinel or token != last_timestep:
            last_timestep = token
            if steps_seen < total_steps:
                steps_seen += 1
                bar.update(1)
                bar.set_postfix_str(f"t={token}", refresh=False)

    handle = timestep_embedder.register_forward_pre_hook(_pre_hook)

    print(
        "[SenseNova U1.5][progress] hooked fm_modules.timestep_embedder "
        f"for {total_steps} denoise steps"
    )

    try:
        yield
    finally:
        try:
            handle.remove()
        except Exception:
            pass

        # Some scheduler implementations may not call the final denoise forward
        # for sigma=0. Do not fabricate progress in the middle of a run, but if
        # we observed all but exactly one configured step, close to 100% so the
        # terminal is not left looking stalled after successful generation.
        if 0 < steps_seen == total_steps - 1:
            bar.update(1)

        bar.close()
        print(
            f"[SenseNova U1.5][progress] completed "
            f"{min(bar.n, total_steps)}/{total_steps} steps"
        )



def _release_host_memory() -> None:
    """Release Python, CUDA and pinned-host caches after a real model unload."""
    gc.collect()
    gc.collect()

    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    # Official SenseNova offload uses PyTorch's CachingHostAllocator. Empty it
    # explicitly after all H2D work is synchronized.
    try:
        if hasattr(torch._C, "_host_emptyCache"):
            torch._C._host_emptyCache()
    except Exception:
        pass

    # Safetensors/file-backed pages can remain in the Windows process working
    # set even after mappings become unused. EmptyWorkingSet releases those
    # reclaimable pages back to the OS; it does not invalidate live tensors.
    if sys.platform == "win32":
        try:
            import ctypes
            process = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.EmptyWorkingSet(process)
        except Exception:
            pass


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





class _RuntimeCore:
    """Shared heavyweight holder used by the base runtime and all LoRA clones."""

    def __init__(self, model=None, tokenizer=None):
        self.model = model
        self.tokenizer = tokenizer
        self.lock = threading.RLock()

    def unload(self, *, reason: str) -> None:
        """Drop the heavyweight model/tokenizer for every runtime clone at once."""
        with self.lock:
            model = self.model
            tokenizer = self.tokenizer
            if model is None and tokenizer is None:
                return

            print(f"[SenseNova U1.5][lifecycle] unloading shared core ({reason})")
            self.model = None
            self.tokenizer = None

        # The official offload context already tears down GPU residency. Here we
        # only remove possible surviving hooks/references from an exceptional run.
        if model is not None:
            try:
                for module in model.modules():
                    hooks = getattr(module, "_forward_hooks", None)
                    if hooks:
                        hooks.clear()
                    hooks = getattr(module, "_forward_pre_hooks", None)
                    if hooks:
                        hooks.clear()
            except Exception:
                pass

        del model
        del tokenizer
        _release_host_memory()
        print("[SenseNova U1.5][lifecycle] shared core released")


class _RuntimeAnchor(torch.nn.Module):
    """Small registration object; real SenseNova weights stay under AEGIS."""

    def __init__(self) -> None:
        super().__init__()
        # Non-zero storage avoids special zero-size paths in memory managers.
        self.register_buffer(
            "_sensenova_runtime_anchor",
            torch.zeros(256 * 1024, dtype=torch.uint8),
            persistent=False,
        )


def _make_runtime_patcher(core: _RuntimeCore, device: str):
    """One ComfyUI patcher shared by base runtime + every shallow LoRA clone."""
    import comfy.model_patcher

    class SenseNovaRuntimePatcher(comfy.model_patcher.ModelPatcher):
        def __init__(self):
            anchor = _RuntimeAnchor()
            super().__init__(
                anchor,
                load_device=torch.device(device),
                offload_device=torch.device("cpu"),
                size=anchor._sensenova_runtime_anchor.numel(),
                weight_inplace_update=False,
            )
            # Strong ownership is intentional while this patcher is alive.
            # Unlike v1.5.2-v1.5.9, unload must never miss the core because a
            # weakref disappeared first.
            self._sensenova_core = core

        def detach(self, *args, **kwargs):
            print("[SenseNova U1.5][lifecycle] shared patcher detach")
            try:
                self._sensenova_core.unload(reason="ComfyUI model unload")
            finally:
                try:
                    return super().detach(*args, **kwargs)
                except TypeError:
                    try:
                        return super().detach()
                    except Exception:
                        return None

    return SenseNovaRuntimePatcher()


@dataclass
class SenseNovaU15Runtime:
    """SenseNova runtime whose heavy state lives in a shallow-copy shared core.

    This intentionally mirrors the proven LoRA-clone fix:
      runtime --copy.copy--> clone
         |                    |
         +------ _core -------+
         +------ patcher -----+
    """

    checkpoint_path: str
    device: str
    dtype_name: str
    attention: str
    vram_mode: str
    quantization_format: str
    quant_load_info: dict[str, Any]
    _core: _RuntimeCore
    patcher: Any
    lora_path: str | None = None
    lora_strength: float = 1.0

    @property
    def model(self):
        return self._core.model

    @model.setter
    def model(self, value):
        self._core.model = value

    @property
    def tokenizer(self):
        return self._core.tokenizer

    @tokenizer.setter
    def tokenizer(self, value):
        self._core.tokenizer = value

    def _is_registered(self) -> bool:
        """Registration identity is the patcher, never the runtime clone."""
        try:
            import comfy.model_management as mm
            for loaded in mm.current_loaded_models:
                try:
                    if loaded.model is self.patcher:
                        return True
                except Exception:
                    continue
        except Exception:
            pass
        return False

    def _register(self) -> None:
        if self._is_registered():
            return
        import comfy.model_management as mm
        mm.load_models_gpu([self.patcher])
        print(
            "[SenseNova U1.5][lifecycle] runtime registered by shared patcher "
            f"id=0x{id(self.patcher):x}"
        )

    def ensure_loaded(self, *, register: bool = True) -> None:
        """Reload into THIS shared core without creating an orphan registration."""
        if self.model is None or self.tokenizer is None:
            print("[SenseNova U1.5][lifecycle] shared core is empty; lazy reload")
            # Critical: the temporary reload must NOT register its own patcher.
            fresh = load_runtime(
                checkpoint_path=self.checkpoint_path,
                device=self.device,
                dtype_name=self.dtype_name,
                attention=self.attention,
                vram_mode=self.vram_mode,
                register=False,
            )

            self.model = fresh.model
            self.tokenizer = fresh.tokenizer
            self.quantization_format = fresh.quantization_format
            self.quant_load_info = fresh.quant_load_info

            # Transfer ownership away from the temporary runtime/core so its
            # cleanup cannot release the newly loaded model.
            fresh.model = None
            fresh.tokenizer = None

        if register:
            self._register()

    def get_models(self):
        """Expose exactly one patcher identity to ComfyUI-facing code."""
        return [self.patcher]

    def clone_with_lora(self, path: str, strength: float = 1.0) -> "SenseNovaU15Runtime":
        # Literal proven fix: shallow copy shares `_core` AND `patcher`.
        clone = copy.copy(self)
        clone.lora_path = path
        clone.lora_strength = float(strength)
        print(
            "[SenseNova U1.5][LoRA] clone shares "
            f"core=0x{id(self._core):x} patcher=0x{id(self.patcher):x}"
        )
        return clone

    @contextmanager
    def _lora_ctx(self):
        self.ensure_loaded(register=True)
        if not self.lora_path:
            yield
            return

        helper = _load_helper("lora_runtime")
        lora = helper.load_sensenova_lora(self.lora_path, self.lora_strength)
        with lora.apply(self.model, _dtype(self.dtype_name)):
            yield

    @contextmanager
    def execution_model(self) -> Iterator[Any]:
        self.ensure_loaded(register=True)
        _, offload_async, offload_sync = _import_runtime()
        model = self.model
        model.eval()

        with self._lora_ctx():
            if self.vram_mode == "full":
                model.to(self.device)
                try:
                    yield model
                finally:
                    model.to("cpu")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                return

            target = torch.device(self.device)
            if self.vram_mode == "low":
                ctx = offload_sync(
                    model, LAYERS_ATTR, target,
                    keep_generation_resident=False,
                    fast_vram_fraction=0.75,
                    fast_vram_headroom_gib=4.0,
                    fast_activation_reserve_gib=5.0,
                    fast_vram_budget_gib=None,
                )
                prefetch = 1
            elif self.vram_mode == "balanced":
                ctx = offload_async(
                    model, LAYERS_ATTR, target, prefetch_count=2,
                    keep_generation_resident=False,
                    fast_vram_fraction=0.82,
                    fast_vram_headroom_gib=3.5,
                    fast_activation_reserve_gib=4.5,
                    fast_vram_budget_gib=None,
                )
                prefetch = 2
            elif self.vram_mode == "aegis":
                ctx = offload_async(
                    model, LAYERS_ATTR, target, prefetch_count=AEGIS_PREFETCH,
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

def _assign_streamed_tensor(
    model: torch.nn.Module,
    dest_key: str,
    tensor: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: str,
) -> bool:
    """Assign one owned tensor directly into a meta model parameter/buffer."""
    if "." in dest_key:
        module_path, attr = dest_key.rsplit(".", 1)
        try:
            module = model.get_submodule(module_path)
        except Exception:
            return False
    else:
        module = model
        attr = dest_key

    # Create an owned allocation. This deliberately breaks the safetensors
    # mmap/storage lifetime so a later unload can release every byte cleanly.
    if dest_key.endswith((".weight_int8", ".weight_packed")):
        owned = tensor.to(device=device).contiguous().clone()
    elif dest_key.endswith(".weight_scale"):
        owned = tensor.to(device=device, dtype=torch.float32).contiguous().clone()
    elif tensor.is_floating_point():
        owned = tensor.to(device=device, dtype=dtype).contiguous().clone()
    else:
        owned = tensor.to(device=device).contiguous().clone()

    if attr in module._parameters:
        previous = module._parameters.get(attr)
        requires_grad = bool(getattr(previous, "requires_grad", False))
        module._parameters[attr] = torch.nn.Parameter(owned, requires_grad=requires_grad)
        return True

    if attr in module._buffers:
        module._buffers[attr] = owned
        return True

    return False


def _load_convrot_streaming_into_meta_model(
    helper,
    model: torch.nn.Module,
    checkpoint_path: str,
    *,
    device: str,
    dtype: torch.dtype,
    verbose: bool = True,
) -> dict[str, Any]:
    """Load a single-file ConvRot safetensors checkpoint without a full state dict.

    Pass 1 reads only tiny `.comfy_quant` marker tensors to build the replacement
    plan. Pass 2 reads and installs one tensor at a time. Peak host memory is
    therefore model size + one tensor, rather than model size + a second complete
    checkpoint state dict.
    """
    from safetensors import safe_open

    if not checkpoint_path.lower().endswith(".safetensors"):
        # The current AEGIS node intentionally supports local safetensors only.
        raise ValueError("Streaming ConvRot loader requires a .safetensors checkpoint.")

    marker_state: dict[str, torch.Tensor] = {}
    with safe_open(checkpoint_path, framework="pt", device="cpu") as sf:
        all_keys = list(sf.keys())
        for key in all_keys:
            if key.endswith(".comfy_quant"):
                marker_state[key] = sf.get_tensor(key)

    plan = helper.detect_convrot_layers(marker_state)
    del marker_state

    if verbose:
        print(
            f"[ConvRot-stream] detected {len(plan)} quantized layer(s) in checkpoint"
        )

    replaced = helper.patch_model_with_convrot(
        model,
        plan,
        verbose=verbose,
        on_meta=True,
    ) if plan else []

    active_plan = {base: plan[base] for base in replaced}
    loaded_dest: set[str] = set()
    unexpected: list[str] = []

    with safe_open(checkpoint_path, framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        total = len(keys)

        for index, source_key in enumerate(keys, start=1):
            if source_key.endswith(".comfy_quant"):
                continue

            dest_key = source_key

            # ConvRot checkpoint `<base>.weight` maps into the replacement
            # module's compact integer storage buffer.
            if source_key.endswith(".weight"):
                base = source_key[:-len(".weight")]
                meta = active_plan.get(base)
                if meta is not None:
                    _, buffer_name = helper._FORMAT_TABLE[meta["format"]]
                    dest_key = f"{base}.{buffer_name}"

            tensor = sf.get_tensor(source_key)
            assigned = _assign_streamed_tensor(
                model,
                dest_key,
                tensor,
                dtype=dtype,
                device=device,
            )
            del tensor

            if assigned:
                loaded_dest.add(dest_key)
            else:
                # A pruned checkpoint intentionally has no lm_head; other
                # mismatches are useful diagnostics.
                unexpected.append(source_key)

            if verbose and index % 250 == 0:
                print(f"[ConvRot-stream] loaded {index}/{total} tensors")

    leftover = helper._materialize_leftover_meta(model, device, dtype)

    # Filter expected internal lazy buffers from diagnostics.
    internal_suffixes = (
        ".weight_cached",
        "._lora_A_buf",
        "._lora_B_buf",
    )
    missing = [
        name
        for name, param in list(model.named_parameters()) + list(model.named_buffers())
        if getattr(param, "is_meta", False)
        and not name.endswith(internal_suffixes)
    ]

    if verbose:
        print(
            "[ConvRot-stream] complete: "
            f"assigned={len(loaded_dest)} "
            f"unexpected={len(unexpected)} "
            f"meta_materialized={len(leftover)}"
        )

    return {
        "int8": sum(
            1 for base in replaced
            if plan[base]["format"] == "int8_tensorwise"
        ),
        "int4": sum(
            1 for base in replaced
            if plan[base]["format"] == "convrot_w4a4"
        ),
        "replaced": replaced,
        "detected": len(plan),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "meta_materialized": leftover,
        "streaming": True,
    }


def _load_heavy_components(
    checkpoint_path: str,
    device: str,
    dtype_name: str,
    attention: str,
    vram_mode: str,
):
    """Build/materialize the heavyweight model. No Comfy registration here."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    if not _CONFIG_ROOT.is_dir():
        raise RuntimeError(
            "Local SenseNova config/tokenizer bundle is missing. "
            "Restart ComfyUI so zero-touch bootstrap can restore it."
        )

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
    print(
        f"[SenseNova U1.5] format={fmt} vram_mode={vram_mode} "
        f"attention={attention} effective_attention={effective_attention}"
    )

    config = AutoConfig.from_pretrained(str(_CONFIG_ROOT), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(_CONFIG_ROOT), local_files_only=True)

    with init_empty_weights():
        model = AutoModel.from_config(config)

    if _is_pruned(checkpoint_path) and hasattr(model, "language_model"):
        lm = getattr(model, "language_model")
        if hasattr(lm, "lm_head"):
            lm.lm_head = torch.nn.Identity()

    convrot = _load_helper("convrot_loader")
    info = _load_convrot_streaming_into_meta_model(
        convrot,
        model,
        checkpoint_path,
        device="cpu",
        dtype=_dtype(dtype_name),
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
        f"int8_layers={info.get('int8', 0)} "
        f"missing={len(info.get('missing_keys', []))} "
        f"unexpected={len(info.get('unexpected_keys', []))}"
    )
    return model, tokenizer, fmt, info


def load_runtime(
    checkpoint_path: str,
    device: str,
    dtype_name: str,
    attention: str,
    vram_mode: str,
    *,
    register: bool = True,
) -> SenseNovaU15Runtime:
    model, tokenizer, fmt, info = _load_heavy_components(
        checkpoint_path=checkpoint_path,
        device=device,
        dtype_name=dtype_name,
        attention=attention,
        vram_mode=vram_mode,
    )

    core = _RuntimeCore(model=model, tokenizer=tokenizer)
    patcher = _make_runtime_patcher(core, device)

    runtime = SenseNovaU15Runtime(
        checkpoint_path=checkpoint_path,
        device=device,
        dtype_name=dtype_name,
        attention=attention,
        vram_mode=vram_mode,
        quantization_format=fmt,
        quant_load_info=info,
        _core=core,
        patcher=patcher,
    )

    if register:
        runtime._register()

    return runtime


console_progress = _console_progress

