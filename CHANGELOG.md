# Changelog

## v1.5.10 — Final cumulative release since v1.5

This release consolidates all production changes made since the original v1.5
baseline into one stable SenseNova U1.5 AEGIS package.

### AEGIS runtime and memory management

- Added AEGIS hybrid VRAM residency for SenseNova U1.5.
- Added asynchronous layer prefetch/offload for improved GPU utilization.
- Added adaptive generation-layer residency with VRAM headroom and activation reserve.
- Added safe CPU/GPU teardown and pinned-host allocator cleanup.
- Added local-only model loading; model-weight network download is disabled by node design.
- Added streaming single-file checkpoint loading with `safetensors.safe_open`
  to avoid a second full checkpoint copy in RAM.
- Added INT8 ConvRot single-file checkpoint support.

### LoRA and model lifecycle

- Added official SenseNova U1.5 LoRA support, including the official 8-step LoRA.
- Added automatic SenseNova LoRA namespace normalization for ComfyUI checkpoints.
- Fixed the RAM retention / unload bug caused by LoRA runtime cloning.
- `clone_with_lora()` now shallow-copies the runtime while sharing one common `_core`.
- `model` and `tokenizer` live only inside that shared core and are exposed
  through delegating runtime properties.
- Base runtime and all LoRA clones share the exact same ComfyUI patcher identity.
- Duplicate `current_loaded_models` registrations are prevented.
- ComfyUI unload now releases the shared model/tokenizer for both the base runtime
  and every LoRA clone.
- Lazy reload uses `register=False` and reuses the existing shared patcher,
  preventing orphaned model registrations.
- PyTorch pinned host-memory cache is explicitly released after model unload.

### Generation and UI

- Added working console denoise progress based on the model's real timestep embedder.
- CFG/image-CFG duplicate forward calls are automatically deduplicated in progress.
- Added Text-to-Image generation.
- Added Image Edit generation.
- Added dynamic multi-reference image inputs for Image Edit.
- Added automatic recommended settings when the official 8-step LoRA is active.
- Added safe FlashAttention-to-SDPA fallback.

### Installation and compatibility

- Added zero-touch SenseNova runtime bootstrap on ComfyUI startup.
- Removed forced ownership of ComfyUI's shared `transformers`,
  `huggingface-hub`, `torch`, and related core dependency stack.
- Added local bundled/runtime helper support without replacing ComfyUI core packages.
- Added English README and Russian documentation.
- Added example workflow and release-ready GitHub/Comfy Registry metadata.
