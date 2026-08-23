from __future__ import annotations

import functools
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from safetensors import safe_open

_DOWN_SUFFIX = ".lora_down.weight"
_UP_SUFFIX = ".lora_up.weight"
_ALPHA_SUFFIX = ".alpha"
_BUFFER_DOWN = "_sensenova_lora_down"
_BUFFER_UP = "_sensenova_lora_up"

# Official/native SenseNova LoRAs found in the wild may be exported with a
# Comfy/diffusers root namespace even though the runtime model itself starts at
# `language_model...`. Resolve these aliases at application time against the
# actual model graph rather than hard-coding one checkpoint convention.
_PREFIX_ALIASES = (
    "",
    "diffusion_model.",
    "model.",
    "model.diffusion_model.",
    "module.",
)


@dataclass(frozen=True)
class LoRATarget:
    name: str
    down: torch.Tensor
    up: torch.Tensor
    scale: float


def _candidate_names(name: str) -> list[str]:
    candidates = [name]
    for prefix in _PREFIX_ALIASES[1:]:
        if name.startswith(prefix):
            candidates.append(name[len(prefix):])

    # Also tolerate nested combinations seen after ecosystem conversions.
    stripped = name
    changed = True
    while changed:
        changed = False
        for prefix in ("model.", "module.", "diffusion_model."):
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix):]
                if stripped not in candidates:
                    candidates.append(stripped)
                changed = True
    return candidates


def _resolve_target(name: str, modules: dict[str, torch.nn.Module]) -> str | None:
    for candidate in _candidate_names(name):
        if candidate in modules:
            return candidate
    return None


class SenseNovaLoRA:
    def __init__(
        self,
        path: str,
        metadata: dict[str, str],
        targets: dict[str, LoRATarget],
        strength: float,
    ) -> None:
        self.path = path
        self.metadata = metadata
        self.targets = targets
        self.strength = float(strength)

        source = metadata.get("source", "").lower()
        filename = Path(path).name.lower()
        steps = metadata.get("comfyui_sensenova_steps")
        self.steps = int(steps) if steps is not None else 8 if ("8step" in filename or "dmd" in source) else None
        self.task = metadata.get("comfyui_sensenova_task", "t2i" if self.steps is not None else "")
        self.cfg = float(metadata.get("comfyui_sensenova_cfg", "1.0")) if self.steps is not None else None
        self.cfg_norm = metadata.get("comfyui_sensenova_cfg_norm", "none") if self.steps is not None else None
        self.timestep_shift = float(metadata.get("comfyui_sensenova_timestep_shift", "3.0")) if self.steps is not None else None

    def resolve(self, model: torch.nn.Module) -> dict[str, LoRATarget]:
        modules = dict(model.named_modules())
        resolved: dict[str, LoRATarget] = {}
        missing: list[str] = []

        for original_name, target in self.targets.items():
            actual = _resolve_target(original_name, modules)
            if actual is None:
                missing.append(original_name)
                continue
            if actual in resolved:
                raise ValueError(
                    f"SenseNova LoRA maps multiple source targets onto {actual!r}; "
                    "the LoRA namespace is ambiguous."
                )
            resolved[actual] = target

        if missing:
            raise ValueError(
                f"SenseNova LoRA has {len(missing)} unresolved targets after namespace normalization: "
                f"{', '.join(missing[:5])}"
            )

        remapped = sum(1 for actual, target in resolved.items() if actual != target.name)
        if remapped:
            print(
                f"[SenseNova U1.5][LoRA] namespace normalized: "
                f"{remapped}/{len(resolved)} targets remapped "
                f"(e.g. diffusion_model.* -> runtime model path)"
            )
        return resolved

    @contextmanager
    def apply(self, model: torch.nn.Module, dtype: torch.dtype) -> Iterator[None]:
        resolved = self.resolve(model)
        modules = dict(model.named_modules())
        attached: list[torch.nn.Module] = []
        handles = []

        try:
            for actual_name, target in resolved.items():
                module = modules[actual_name]
                in_features = getattr(module, "in_features", None)
                out_features = getattr(module, "out_features", None)

                if target.down.ndim != 2 or target.up.ndim != 2:
                    raise ValueError(f"SenseNova LoRA target {actual_name} is not a matrix pair.")

                rank, target_in = target.down.shape
                target_out, up_rank = target.up.shape
                if rank != up_rank:
                    raise ValueError(f"SenseNova LoRA target {actual_name} rank mismatch.")
                if in_features is not None and target_in != in_features:
                    raise ValueError(
                        f"SenseNova LoRA {actual_name}: input shape {target_in}, model expects {in_features}."
                    )
                if out_features is not None and target_out != out_features:
                    raise ValueError(
                        f"SenseNova LoRA {actual_name}: output shape {target_out}, model expects {out_features}."
                    )

                if hasattr(module, _BUFFER_DOWN) or hasattr(module, _BUFFER_UP):
                    raise RuntimeError(f"SenseNova LoRA is already attached to {actual_name}.")

                device = _module_device(module)
                module.register_buffer(
                    _BUFFER_DOWN,
                    target.down.to(device=device, dtype=dtype),
                    persistent=False,
                )
                module.register_buffer(
                    _BUFFER_UP,
                    target.up.to(device=device, dtype=dtype),
                    persistent=False,
                )
                attached.append(module)
                handles.append(
                    module.register_forward_hook(
                        functools.partial(
                            _lora_forward_hook,
                            scale=target.scale * self.strength,
                        )
                    )
                )
            yield
        finally:
            for handle in handles:
                handle.remove()
            for module in attached:
                if hasattr(module, _BUFFER_DOWN):
                    delattr(module, _BUFFER_DOWN)
                if hasattr(module, _BUFFER_UP):
                    delattr(module, _BUFFER_UP)


def _module_device(module: torch.nn.Module) -> torch.device:
    for tensor in list(module.parameters(recurse=False)) + list(module.buffers(recurse=False)):
        if tensor is not None and not getattr(tensor, "is_meta", False):
            return tensor.device
    # ConvRot wrappers can initially expose only indirect/meta storage; CPU is
    # correct before AEGIS moves the whole layer and its registered LoRA buffers.
    return torch.device("cpu")


def _lora_forward_hook(
    module: torch.nn.Module,
    inputs: tuple[Any, ...],
    output: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    hidden_states = inputs[0]
    down = getattr(module, _BUFFER_DOWN)
    up = getattr(module, _BUFFER_UP)

    # AEGIS/offload moves layer buffers together. Defensive device sync handles
    # custom ConvRot modules whose internal transfer path bypasses Module._apply.
    if down.device != hidden_states.device:
        down = down.to(device=hidden_states.device, non_blocking=True)
        up = up.to(device=hidden_states.device, non_blocking=True)
    if down.dtype != hidden_states.dtype:
        down = down.to(dtype=hidden_states.dtype)
        up = up.to(dtype=hidden_states.dtype)

    residual = F.linear(F.linear(hidden_states, down), up)
    return torch.add(output, residual, alpha=scale)


def load_sensenova_lora(path: str, strength: float = 1.0) -> SenseNovaLoRA:
    if not path.lower().endswith(".safetensors"):
        raise ValueError("SenseNova U1.5 LoRA Loader only accepts .safetensors.")

    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        keys = set(checkpoint.keys())
        down_keys = sorted(k for k in keys if k.endswith(_DOWN_SUFFIX))
        if not down_keys:
            raise ValueError("No SenseNova lora_down tensors were found.")

        targets: dict[str, LoRATarget] = {}
        for down_key in down_keys:
            name = down_key[:-len(_DOWN_SUFFIX)]
            up_key = name + _UP_SUFFIX
            alpha_key = name + _ALPHA_SUFFIX
            if up_key not in keys:
                raise ValueError(f"SenseNova LoRA target {name} is missing lora_up.")

            down = checkpoint.get_tensor(down_key).contiguous()
            up = checkpoint.get_tensor(up_key).contiguous()
            rank = int(down.shape[0])

            if alpha_key in keys:
                alpha = float(checkpoint.get_tensor(alpha_key).item())
            else:
                # Native LoRA convention when alpha isn't serialized.
                alpha = float(rank)

            targets[name] = LoRATarget(
                name=name,
                down=down,
                up=up,
                scale=alpha / rank,
            )

    print(f"[SenseNova U1.5][LoRA] loaded {len(targets)} targets from {Path(path).name}")
    return SenseNovaLoRA(path, metadata, targets, strength)


__all__ = ["SenseNovaLoRA", "load_sensenova_lora"]
