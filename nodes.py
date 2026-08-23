from __future__ import annotations

import json
from pathlib import Path

import torch
from comfy_api.latest import io

import folder_paths

from .runtime import (
    DEFAULT_VRAM_MODE,
    MODEL_TYPE,
    VRAM_MODES,
    SenseNovaU15Runtime,
    comfy_to_pil,
    load_runtime,
    model_tensor_to_comfy,
    console_progress,
)

SenseNovaU15ModelIO = io.Custom(MODEL_TYPE)
MAX_SEED = 2**32 - 1


def _lora_options() -> list[str]:
    try:
        return folder_paths.get_filename_list("loras")
    except Exception:
        return []


class SenseNovaU15AegisLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SenseNovaU15AegisLoader",
            display_name="SenseNova U1.5 AEGIS Loader",
            category="SenseNova/U1.5 AEGIS",
            description=(
                "Loads a LOCAL SenseNova U1.5 INT8 ConvRot single-file checkpoint. "
                "This node never downloads model weights."
            ),
            inputs=[
                io.Combo.Input(
                    "checkpoint",
                    options=folder_paths.get_filename_list("diffusion_models"),
                    tooltip=(
                        "Put SenseNova-U1.5-8B-MoT-pruned-int8_convrot.safetensors "
                        "in ComfyUI/models/diffusion_models."
                    ),
                ),
                io.Combo.Input(
                    "dtype",
                    options=["bfloat16", "float16"],
                    default="bfloat16",
                ),
                io.Combo.Input(
                    "attention",
                    options=["auto", "flash", "sdpa"],
                    default="auto",
                ),
                io.Combo.Input(
                    "vram_mode",
                    options=list(VRAM_MODES),
                    default=DEFAULT_VRAM_MODE,
                    tooltip="aegis is the recommended hybrid residency mode for 16GB GPUs.",
                ),
                io.String.Input("device", default="cuda"),
            ],
            outputs=[
                SenseNovaU15ModelIO.Output(display_name="model"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(
        cls,
        checkpoint: str,
        dtype: str,
        attention: str,
        vram_mode: str,
        device: str,
    ) -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise("diffusion_models", checkpoint)
        runtime = load_runtime(
            checkpoint_path=path,
            device=device.strip() or "cuda",
            dtype_name=dtype,
            attention=attention,
            vram_mode=vram_mode,
        )
        info = {
            "checkpoint": checkpoint,
            "checkpoint_path": path,
            "quantization_format": runtime.quantization_format,
            "dtype": runtime.dtype_name,
            "attention": runtime.attention,
            "vram_mode": runtime.vram_mode,
            "device": runtime.device,
            "model_download": False,
        }
        return io.NodeOutput(runtime, json.dumps(info, ensure_ascii=False))


class SenseNovaU15LoRALoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SenseNovaU15LoRALoader",
            display_name="SenseNova U1.5 LoRA Loader",
            category="SenseNova/U1.5 AEGIS",
            description=(
                "Attaches an official SenseNova U1.5 LoRA. "
                "The official 8-step LoRA is merged lazily before first generation."
            ),
            inputs=[
                SenseNovaU15ModelIO.Input("model"),
                io.Combo.Input("lora_name", options=_lora_options()),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.05),
            ],
            outputs=[SenseNovaU15ModelIO.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model: SenseNovaU15Runtime,
        lora_name: str,
        strength: float,
    ) -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        return io.NodeOutput(model.clone_with_lora(path, strength))


class SenseNovaU15TextToImage(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SenseNovaU15TextToImage",
            display_name="SenseNova U1.5 Text to Image",
            category="SenseNova/U1.5 AEGIS",
            inputs=[
                SenseNovaU15ModelIO.Input("model"),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="A cinematic portrait, highly detailed, natural materials.",
                ),
                io.Int.Input("seed", default=0, min=0, max=MAX_SEED, control_after_generate=True),
                io.Int.Input("steps", default=50, min=1, max=100),
                io.Int.Input("width", default=2048, min=256, max=4096, step=32),
                io.Int.Input("height", default=2048, min=256, max=4096, step=32),
                io.Float.Input("cfg", default=4.0, min=1.0, max=10.0, step=0.1),
                io.Combo.Input(
                    "cfg_norm",
                    options=["none", "global", "channel", "cfg_zero_star"],
                    default="none",
                ),
                io.Float.Input("timestep_shift", default=3.0, min=0.0, max=10.0, step=0.1),
                io.Int.Input("batch_size", default=1, min=1, max=4),
                io.Boolean.Input(
                    "auto_8step_lora_settings",
                    default=True,
                    tooltip="If a LoRA is attached, automatically use steps=8/cfg=1.0.",
                ),
            ],
            outputs=[io.Image.Output(display_name="image")],
        )

    @classmethod
    def execute(
        cls,
        model: SenseNovaU15Runtime,
        prompt: str,
        seed: int,
        steps: int,
        width: int,
        height: int,
        cfg: float,
        cfg_norm: str,
        timestep_shift: float,
        batch_size: int,
        auto_8step_lora_settings: bool,
    ) -> io.NodeOutput:
        if width % 32 or height % 32:
            raise ValueError("SenseNova U1.5 width and height must be multiples of 32.")

        if model.lora_path and auto_8step_lora_settings:
            steps = 8
            cfg = 1.0
            cfg_norm = "none"
            timestep_shift = 3.0

        with (
            torch.inference_mode(),
            model.execution_model() as runtime_model,
            console_progress(runtime_model, steps, "SenseNova U1.5 T2I"),
        ):
            output = runtime_model.t2i_generate(
                model.tokenizer,
                prompt,
                image_size=(width, height),
                cfg_scale=cfg,
                cfg_norm=cfg_norm,
                timestep_shift=timestep_shift,
                cfg_interval=(0.0, 1.0),
                num_steps=steps,
                batch_size=batch_size,
                seed=seed,
                think_mode=False,
            )

        if isinstance(output, tuple):
            output = output[0]
        return io.NodeOutput(model_tensor_to_comfy(output))




def _dynamic_image_sort_key(name: str) -> tuple[int, str]:
    """Sort ComfyUI dynamic image keys in socket order.

    Expected normalized names include:
      images.image_0
      images.image_1
      ...
    Unknown variants are kept after numbered sockets.
    """
    tail = name.rsplit(".", 1)[-1]
    if tail.startswith("image_"):
        try:
            return (int(tail[len("image_"):]), name)
        except ValueError:
            pass
    return (10**9, name)


def _collect_edit_images(
    primary: torch.Tensor,
    dynamic_inputs: dict[str, object],
) -> list:
    """Convert the primary + all connected dynamic IMAGE sockets to PIL.

    ComfyUI v3 passes dynamic-group sockets to execute() using flattened names
    such as ``images.image_0``. The Python method must accept **kwargs and
    reconstruct the ordered list explicitly.
    """
    tensors: list[torch.Tensor] = [primary]

    dynamic_keys = sorted(
        (
            key
            for key in dynamic_inputs
            if key.startswith("images.") or key.startswith("image_")
        ),
        key=_dynamic_image_sort_key,
    )

    for key in dynamic_keys:
        value = dynamic_inputs[key]
        if value is None:
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"SenseNova U1.5 Image Edit dynamic input {key!r} "
                f"must be IMAGE/tensor, got {type(value).__name__}."
            )
        tensors.append(value)

    images = []
    for tensor in tensors:
        images.extend(comfy_to_pil(tensor))

    if not images:
        raise ValueError("SenseNova U1.5 Image Edit requires at least one input image.")

    print(
        f"[SenseNova U1.5][Edit] references={len(images)} "
        f"(dynamic_sockets={len(dynamic_keys)})"
    )
    return images


class SenseNovaU15ImageEdit(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SenseNovaU15ImageEdit",
            display_name="SenseNova U1.5 Image Edit",
            category="SenseNova/U1.5 AEGIS",
            inputs=[
                SenseNovaU15ModelIO.Input("model"),
                io.Image.Input("image"),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="Preserve the subject and composition; apply the requested edit.",
                ),
                io.Int.Input("seed", default=0, min=0, max=MAX_SEED, control_after_generate=True),
                io.Int.Input("steps", default=50, min=1, max=100),
                io.Int.Input("width", default=2048, min=256, max=4096, step=32),
                io.Int.Input("height", default=2048, min=256, max=4096, step=32),
                io.Float.Input("cfg", default=4.0, min=1.0, max=10.0, step=0.1),
                io.Float.Input("image_cfg", default=1.0, min=1.0, max=10.0, step=0.1),
                io.Combo.Input(
                    "cfg_norm",
                    options=["none", "global", "channel"],
                    default="none",
                ),
                io.Float.Input("timestep_shift", default=3.0, min=0.0, max=10.0, step=0.1),
            ],
            outputs=[io.Image.Output(display_name="image")],
        )

    @classmethod
    def execute(
        cls,
        model: SenseNovaU15Runtime,
        image: torch.Tensor,
        prompt: str,
        seed: int,
        steps: int,
        width: int,
        height: int,
        cfg: float,
        image_cfg: float,
        cfg_norm: str,
        timestep_shift: float,
        **dynamic_inputs,
    ) -> io.NodeOutput:
        if width % 32 or height % 32:
            raise ValueError("SenseNova U1.5 width and height must be multiples of 32.")

        images = _collect_edit_images(image, dynamic_inputs)
        with (
            torch.inference_mode(),
            model.execution_model() as runtime_model,
            console_progress(runtime_model, steps, "SenseNova U1.5 Edit"),
        ):
            output = runtime_model.it2i_generate(
                model.tokenizer,
                prompt,
                images,
                image_size=(width, height),
                cfg_scale=cfg,
                img_cfg_scale=image_cfg,
                cfg_norm=cfg_norm,
                timestep_shift=timestep_shift,
                cfg_interval=(0.0, 1.0),
                num_steps=steps,
                batch_size=1,
                think_mode=False,
                seed=seed,
            )

        if isinstance(output, tuple):
            output = output[0]
        return io.NodeOutput(model_tensor_to_comfy(output))


async def comfy_entrypoint():
    from comfy_api.latest import ComfyExtension

    class SenseNovaU15AegisExtension(ComfyExtension):
        async def get_node_list(self):
            return [
                SenseNovaU15AegisLoader,
                SenseNovaU15LoRALoader,
                SenseNovaU15TextToImage,
                SenseNovaU15ImageEdit,
            ]

    return SenseNovaU15AegisExtension()
