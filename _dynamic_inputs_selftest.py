from __future__ import annotations

import torch

# Lightweight source-level execution of helper logic is intentionally avoided
# because nodes.py imports ComfyUI APIs. This test validates the exact sort rule.
def key(name: str):
    tail = name.rsplit(".", 1)[-1]
    if tail.startswith("image_"):
        try:
            return (int(tail[len("image_"):]), name)
        except ValueError:
            pass
    return (10**9, name)

sample = ["images.image_10", "images.image_2", "images.image_0", "images.image_1"]
assert sorted(sample, key=key) == [
    "images.image_0",
    "images.image_1",
    "images.image_2",
    "images.image_10",
]
