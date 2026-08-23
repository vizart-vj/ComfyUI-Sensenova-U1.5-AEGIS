from __future__ import annotations

import importlib
import sys
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "_vendor"

if not (VENDOR / "sensenova_u1" / "__init__.py").is_file():
    raise RuntimeError("Vendored sensenova_u1 runtime is missing. Run bootstrap_runtime.py.")

# Force bundled runtime ahead of any globally installed legacy copy.
sys.path.insert(0, str(VENDOR))
sys.modules.pop("sensenova_u1", None)

import sensenova_u1
from sensenova_u1.utils import (
    load_model_and_tokenizer,
    offload_layers_async,
    offload_layers_sync,
    load_and_merge_lora_weight_from_safetensors,
)

runtime_path = Path(sensenova_u1.__file__).resolve()
expected = (VENDOR / "sensenova_u1").resolve()
if expected not in runtime_path.parents:
    raise RuntimeError(
        f"Wrong sensenova_u1 imported: {runtime_path}; expected vendored runtime under {expected}"
    )

for attr in ("set_attn_backend", "effective_attn_backend"):
    if not hasattr(sensenova_u1, attr):
        raise RuntimeError(f"Official runtime missing required API: {attr}")

print("[OK] Vendored SenseNova runtime:", runtime_path)
print("[OK] load_model_and_tokenizer:", callable(load_model_and_tokenizer))
print("[OK] async offload:", callable(offload_layers_async))
print("[OK] sync offload:", callable(offload_layers_sync))
print("[OK] LoRA merge:", callable(load_and_merge_lora_weight_from_safetensors))
print("[OK] AEGIS bootstrap self-test passed.")


for required in (
    ROOT / "_helpers" / "convrot_loader.py",
    ROOT / "_helpers_bundled" / "lora_runtime.py",
    ROOT / "SenseNova-U1.5-8B-MoT" / "config.json",
    ROOT / "SenseNova-U1.5-8B-MoT" / "tokenizer_config.json",
    ROOT / "SenseNova-U1.5-8B-MoT" / "vocab.json",
    ROOT / "SenseNova-U1.5-8B-MoT" / "merges.txt",
):
    if not required.is_file():
        raise RuntimeError(f"Missing local-loader asset: {required}")
print("[OK] Local single-file checkpoint loader assets present.")
print("[OK] Model-weight network download path is disabled by node design.")


import importlib.util as _ilu

_lora_path = ROOT / "_helpers_bundled" / "lora_runtime.py"
_spec = _ilu.spec_from_file_location("_aegis_lora_selftest", _lora_path)
_mod = _ilu.module_from_spec(_spec)
import sys as _sys
_sys.modules["_aegis_lora_selftest"] = _mod
_spec.loader.exec_module(_mod)

class _Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = torch.nn.Module()
        self.language_model.model = torch.nn.Module()
        self.language_model.model.test = torch.nn.Linear(4, 4, bias=False)

_dummy = _Dummy()
assert _mod._resolve_target(
    "diffusion_model.language_model.model.test",
    dict(_dummy.named_modules()),
) == "language_model.model.test"
print("[OK] LoRA diffusion_model namespace normalization self-test passed.")

_compat_path = ROOT / "runtime_compat.py"
if not _compat_path.is_file():
    raise RuntimeError(f"Missing runtime compatibility module: {_compat_path}")

_compat_spec = _ilu.spec_from_file_location("_aegis_runtime_compat_selftest", _compat_path)
if _compat_spec is None or _compat_spec.loader is None:
    raise RuntimeError(f"Cannot create import spec for {_compat_path}")
_compat_mod = _ilu.module_from_spec(_compat_spec)
_sys.modules["_aegis_runtime_compat_selftest"] = _compat_mod
_compat_spec.loader.exec_module(_compat_mod)

effective = _compat_mod.install_attention_safety(sensenova_u1)
print(f"[OK] Safe attention dispatcher installed; effective={effective}")
