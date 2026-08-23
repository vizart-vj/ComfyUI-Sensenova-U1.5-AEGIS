from __future__ import annotations

import hashlib
import io
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

TAG = "comfyui-v0.2.0"
ARCHIVE_URL = f"https://codeload.github.com/OpenSenseNova/SenseNova-U1/zip/refs/tags/{TAG}"
ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "_vendor"
PKG_DST = VENDOR / "sensenova_u1"
STAMP = VENDOR / ".runtime_stamp"


def _download(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ComfyUI-SenseNova-U1.5-AEGIS/1.1",
            "Accept": "application/zip",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        return response.read()


def _find_member_prefix(names: list[str]) -> str:
    suffix = "/src/sensenova_u1/__init__.py"
    for name in names:
        if name.endswith(suffix):
            return name[: -len("__init__.py")]
    raise RuntimeError(
        "Official SenseNova archive does not contain src/sensenova_u1/__init__.py"
    )


def install_vendor(force: bool = False) -> None:
    wanted = f"OpenSenseNova/SenseNova-U1@{TAG}"
    if not force and PKG_DST.is_dir() and STAMP.is_file():
        if STAMP.read_text(encoding="utf-8").strip().startswith(wanted):
            print(f"[SenseNova U1.5 AEGIS] Vendored runtime already present: {wanted}")
            return

    print(f"[SenseNova U1.5 AEGIS] Downloading official runtime {wanted}")
    data = _download(ARCHIVE_URL)
    digest = hashlib.sha256(data).hexdigest()
    print(
        "[SenseNova U1.5 AEGIS] Runtime archive downloaded: "
        f"{len(data) / 1024**2:.1f} MiB, sha256={digest[:16]}..."
    )

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        prefix = _find_member_prefix(names)

        temp_root = Path(tempfile.mkdtemp(prefix="sensenova_vendor_", dir=str(ROOT)))
        try:
            temp_pkg = temp_root / "sensenova_u1"
            temp_pkg.mkdir(parents=True)

            copied = 0
            for info in zf.infolist():
                name = info.filename
                if not name.startswith(prefix) or name.endswith("/"):
                    continue
                rel = Path(name[len(prefix):])
                # Source package only. No models/checkpoint weights are in the repo.
                target = temp_pkg / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                copied += 1

            if not (temp_pkg / "__init__.py").is_file():
                raise RuntimeError("Vendor extraction produced no sensenova_u1 package.")
            if not (temp_pkg / "utils" / "layer_offload.py").is_file():
                raise RuntimeError("Vendor extraction is missing official layer_offload.py.")
            if not (temp_pkg / "models" / "neo_unify" / "transformers_compat.py").is_file():
                raise RuntimeError(
                    "Vendor extraction is missing the official Transformers compatibility layer."
                )

            VENDOR.mkdir(parents=True, exist_ok=True)
            old = VENDOR / "sensenova_u1.old"
            if old.exists():
                shutil.rmtree(old, ignore_errors=True)
            if PKG_DST.exists():
                PKG_DST.rename(old)
            temp_pkg.rename(PKG_DST)
            shutil.rmtree(old, ignore_errors=True)
            STAMP.write_text(
                f"{wanted}\nsha256={digest}\nfiles={copied}\n",
                encoding="utf-8",
            )
            print(
                f"[SenseNova U1.5 AEGIS] Vendored official runtime installed "
                f"({copied} source files)."
            )
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)


def main() -> int:
    try:
        install_vendor(force="--force" in sys.argv)
        return 0
    except Exception as exc:
        print(f"[ERROR] SenseNova runtime bootstrap failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
