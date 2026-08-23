from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HELPERS = ROOT / "_helpers"
CONFIG = ROOT / "SenseNova-U1.5-8B-MoT"

RAW = "https://raw.githubusercontent.com/starsFriday/ComfyUI-SenseNova/main"

FILES = {
    HELPERS / "convrot_loader.py": f"{RAW}/SenseNova/convrot_loader.py",
    CONFIG / "config.json": f"{RAW}/SenseNova-U1.5-8B-MoT/config.json",
    CONFIG / "added_tokens.json": f"{RAW}/SenseNova-U1.5-8B-MoT/added_tokens.json",
    CONFIG / "merges.txt": f"{RAW}/SenseNova-U1.5-8B-MoT/merges.txt",
    CONFIG / "special_tokens_map.json": f"{RAW}/SenseNova-U1.5-8B-MoT/special_tokens_map.json",
    CONFIG / "tokenizer_config.json": f"{RAW}/SenseNova-U1.5-8B-MoT/tokenizer_config.json",
    CONFIG / "vocab.json": f"{RAW}/SenseNova-U1.5-8B-MoT/vocab.json",
}


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "SenseNova-U1.5-AEGIS/1.2"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def main() -> int:
    total = 0
    for path, url in FILES.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > 0:
            print(f"[OK] {path.relative_to(ROOT)} already present")
            continue
        print(f"[SenseNova U1.5 AEGIS] fetching code/config: {path.name}")
        data = _download(url)
        path.write_bytes(data)
        total += len(data)
        print(f"     {len(data)/1024:.1f} KiB sha256={hashlib.sha256(data).hexdigest()[:12]}")
    print(f"[OK] helper/config bootstrap complete; downloaded {total/1024/1024:.2f} MiB")
    print("[OK] No model weight files were requested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
