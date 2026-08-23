from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

from packaging.version import Version

ROOT = Path(__file__).resolve().parent

# Only auxiliary libraries may be installed. Core ComfyUI stack is validate-only.
AUX = {
    "accelerate": "accelerate>=1.1,<2",
    "safetensors": "safetensors>=0.4.3,<1",
    "sentencepiece": "sentencepiece>=0.2,<1",
    "numpy": "numpy>=1.24,<3",
    "tqdm": "tqdm>=4.60,<5",
    "packaging": "packaging>=23,<26",
    "httpx": "httpx>=0.27,<1",
}


def _version(module_name: str) -> str:
    mod = importlib.import_module(module_name)
    value = getattr(mod, "__version__", None)
    return str(value) if value is not None else "unknown"


def validate_core() -> None:
    import torch
    import transformers
    import huggingface_hub

    tf = Version(transformers.__version__)
    hf = Version(huggingface_hub.__version__)

    if not (Version("4.57.1") <= tf < Version("6")):
        raise RuntimeError(
            f"transformers {tf} is outside SenseNova's supported range "
            ">=4.57.1,<6. This installer will NOT modify it automatically."
        )
    if not (Version("0.34") <= hf < Version("2")):
        raise RuntimeError(
            f"huggingface-hub {hf} is outside supported range >=0.34,<2. "
            "This installer will NOT modify it automatically."
        )

    print(f"[OK] Python          {sys.version.split()[0]}")
    print(f"[OK] torch           {torch.__version__}")
    print(f"[OK] transformers    {transformers.__version__}")
    print(f"[OK] huggingface_hub {huggingface_hub.__version__}")


def install_missing_aux() -> None:
    missing: list[str] = []
    for module_name, spec in AUX.items():
        try:
            importlib.import_module(module_name)
        except Exception:
            missing.append(spec)

    if not missing:
        print("[OK] Auxiliary dependencies already installed.")
        return

    print("[SenseNova U1.5 AEGIS] Installing missing auxiliary packages only:")
    for spec in missing:
        print("  ", spec)

    # --no-deps is deliberate: never let an auxiliary package's resolver
    # replace ComfyUI's torch/transformers/huggingface-hub stack.
    cmd = [sys.executable, "-s", "-m", "pip", "install", "--no-deps", *missing]
    subprocess.run(cmd, check=True)


def main() -> int:
    if not (Version("3.10") <= Version(".".join(map(str, sys.version_info[:2]))) < Version("3.14")):
        raise RuntimeError("SenseNova runtime requires Python >=3.10,<3.14")

    validate_core()
    install_missing_aux()
    validate_core()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1)
