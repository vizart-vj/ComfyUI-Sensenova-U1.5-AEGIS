# Architecture

## Local checkpoint path

The loader only accepts a local SenseNova U1.5 INT8 ConvRot single-file
checkpoint from `ComfyUI/models/diffusion_models/`. Model weight download
through the node is disabled.

## AEGIS

Default 16 GiB profile:

- async prefetch: 4
- VRAM fraction: 0.94
- headroom: 2 GiB
- activation/KV reserve: 3 GiB
- generation residency: enabled

## Attention

`attention=auto` uses the best available backend and falls back to PyTorch
SDPA when FlashAttention is missing or fails at runtime.

## LoRA

LoRA paths such as `diffusion_model.*` are normalized against the live
SenseNova module graph.

## Image Edit

Dynamic ComfyUI v3 inputs (`images.image_0`, `images.image_1`, ...) are
collected in numeric socket order after the fixed primary `image`.
