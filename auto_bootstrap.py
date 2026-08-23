from __future__ import annotations

import importlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

NODE_ROOT = Path(__file__).resolve().parent
COMFY_ROOT = NODE_ROOT.parent.parent
SHARED_RUNTIME_ROOT = COMFY_ROOT / "models" / "sensenova_runtime" / "comfyui-v0.2.0"
SHARED_PACKAGE = SHARED_RUNTIME_ROOT / "sensenova_u1"
LOCAL_VENDOR = NODE_ROOT / "_vendor" / "sensenova_u1"
HELPERS = NODE_ROOT / "_helpers"
CONFIG = NODE_ROOT / "SenseNova-U1.5-8B-MoT"

RUNTIME_TAG = "comfyui-v0.2.0"
RUNTIME_ARCHIVE = (
    "https://codeload.github.com/OpenSenseNova/SenseNova-U1/"
    f"zip/refs/tags/{RUNTIME_TAG}"
)
RAW_HELPERS = "https://raw.githubusercontent.com/starsFriday/ComfyUI-SenseNova/main"

# Core ComfyUI stack is validation-only and is NEVER installed/replaced here.
SAFE_AUX = {
    "accelerate": "accelerate>=1.1,<2",
    "safetensors": "safetensors>=0.4.3,<1",
    "sentencepiece": "sentencepiece>=0.2,<1",
    "numpy": "numpy>=1.24,<3",
    "tqdm": "tqdm>=4.60,<5",
    "packaging": "packaging>=23,<26",
    "httpx": "httpx>=0.27,<1",
}

HELPER_FILES = {
    HELPERS / "convrot_loader.py":
        f"{RAW_HELPERS}/SenseNova/convrot_loader.py",
}

CONFIG_FILES = {
    CONFIG / "config.json":
        f"{RAW_HELPERS}/SenseNova-U1.5-8B-MoT/config.json",
    CONFIG / "added_tokens.json":
        f"{RAW_HELPERS}/SenseNova-U1.5-8B-MoT/added_tokens.json",
    CONFIG / "merges.txt":
        f"{RAW_HELPERS}/SenseNova-U1.5-8B-MoT/merges.txt",
    CONFIG / "special_tokens_map.json":
        f"{RAW_HELPERS}/SenseNova-U1.5-8B-MoT/special_tokens_map.json",
    CONFIG / "tokenizer_config.json":
        f"{RAW_HELPERS}/SenseNova-U1.5-8B-MoT/tokenizer_config.json",
    CONFIG / "vocab.json":
        f"{RAW_HELPERS}/SenseNova-U1.5-8B-MoT/vocab.json",
}

STAMP = NODE_ROOT / ".aegis_bootstrap_v1_5.ok"


def _print(msg: str) -> None:
    print(f"[SenseNova U1.5 AEGIS][auto-install] {msg}")


def _download(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ComfyUI-SenseNova-U1.5-AEGIS/1.5"},
    )
    with urllib.request.urlopen(req, timeout=240) as response:
        return response.read()


def _ensure_core_is_usable() -> None:
    # Import only; no pip mutation of core packages.
    for name in ("torch", "transformers", "huggingface_hub"):
        try:
            importlib.import_module(name)
        except Exception as exc:
            raise RuntimeError(
                f"Required ComfyUI core package {name!r} is unavailable. "
                "AEGIS will not replace the shared ComfyUI core stack automatically."
            ) from exc


def _ensure_aux() -> None:
    missing: list[str] = []
    for module, spec in SAFE_AUX.items():
        try:
            importlib.import_module(module)
        except Exception:
            missing.append(spec)

    if not missing:
        return

    _print("Installing missing auxiliary packages with current ComfyUI Python:")
    for spec in missing:
        _print(f"  {spec}")

    # --no-deps is intentional: never let auxiliary dependency resolution alter
    # torch/torchvision/transformers/huggingface-hub.
    subprocess.run(
        [sys.executable, "-s", "-m", "pip", "install", "--no-deps", *missing],
        check=True,
    )
    importlib.invalidate_caches()


def _runtime_available() -> Path | None:
    if (LOCAL_VENDOR / "__init__.py").is_file():
        return LOCAL_VENDOR.parent
    if (SHARED_PACKAGE / "__init__.py").is_file():
        return SHARED_PACKAGE.parent
    return None


def _ensure_runtime() -> Path:
    existing = _runtime_available()
    if existing is not None:
        return existing

    _print(
        "Official SenseNova runtime is not cached yet; downloading source once. "
        "Future node updates reuse ComfyUI/models/sensenova_runtime."
    )
    data = _download(RUNTIME_ARCHIVE)

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        marker = "/src/sensenova_u1/__init__.py"
        prefix = None
        for name in names:
            if name.endswith(marker):
                prefix = name[:-len("__init__.py")]
                break
        if prefix is None:
            raise RuntimeError("Official runtime archive does not contain src/sensenova_u1.")

        temp_root = Path(tempfile.mkdtemp(prefix="sensenova_u15_", dir=str(COMFY_ROOT)))
        try:
            temp_pkg = temp_root / "sensenova_u1"
            temp_pkg.mkdir(parents=True, exist_ok=True)
            for info in zf.infolist():
                if info.is_dir() or not info.filename.startswith(prefix):
                    continue
                rel = Path(info.filename[len(prefix):])
                target = temp_pkg / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

            required = (
                temp_pkg / "__init__.py",
                temp_pkg / "utils" / "layer_offload.py",
                temp_pkg / "models" / "neo_unify" / "modeling_neo_chat.py",
                temp_pkg / "models" / "neo_unify" / "transformers_compat.py",
            )
            if not all(p.is_file() for p in required):
                raise RuntimeError("Extracted official runtime is incomplete.")

            SHARED_RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
            if SHARED_PACKAGE.exists():
                shutil.rmtree(SHARED_PACKAGE, ignore_errors=True)
            temp_pkg.rename(SHARED_PACKAGE)
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)

    _print(f"Official runtime cached at {SHARED_PACKAGE}")
    return SHARED_PACKAGE.parent


def _ensure_small_assets() -> None:
    for path, url in {**HELPER_FILES, **CONFIG_FILES}.items():
        if path.is_file() and path.stat().st_size > 0:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        _print(f"Fetching {path.relative_to(NODE_ROOT)}")
        path.write_bytes(_download(url))


def ensure_ready() -> Path:
    # Fast path still validates that the persistent runtime really exists.
    _ensure_core_is_usable()
    _ensure_aux()
    runtime_root = _ensure_runtime()
    _ensure_small_assets()

    critical = (
        HELPERS / "convrot_loader.py",
        CONFIG / "config.json",
        CONFIG / "tokenizer_config.json",
        CONFIG / "vocab.json",
        NODE_ROOT / "_helpers_bundled" / "lora_runtime.py",
        NODE_ROOT / "runtime_compat.py",
    )
    missing = [str(p) for p in critical if not p.is_file()]
    if missing:
        raise RuntimeError(
            "SenseNova U1.5 AEGIS auto-install is incomplete: " + ", ".join(missing)
        )

    STAMP.write_text(
        f"python={sys.executable}\nruntime={runtime_root}\n",
        encoding="utf-8",
    )
    _print("ready")
    return runtime_root
