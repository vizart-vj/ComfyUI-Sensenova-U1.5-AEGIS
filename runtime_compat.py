from __future__ import annotations

import warnings
from typing import Any

import torch


_PATCHED = False
_WARNED_FLASH_FALLBACK = False


def install_attention_safety(sensenova_u1: Any) -> str:
    """Harden SenseNova attention dispatch against partial/broken flash-attn installs.

    The upstream tag decides that flash is available at import time, then calls
    `flash_attn_func` unconditionally whenever the effective backend is `flash`.
    Some Windows/portable environments can expose a partial module where that
    symbol is None or fails at runtime. In those environments SDPA is the safe
    equivalent fallback.
    """
    global _PATCHED
    from sensenova_u1.models.neo_unify import modeling_qwen3 as qwen3

    if not _PATCHED:
        original_flash = getattr(qwen3, "flash_attn_func", None)
        sdpa = qwen3._sdpa_attn_func

        def safe_flash_or_sdpa(
            q,
            k,
            v,
            dropout_p: float = 0.0,
            softmax_scale=None,
            causal: bool = False,
        ):
            global _WARNED_FLASH_FALLBACK
            backend = qwen3.effective_attn_backend()
            flash = getattr(qwen3, "flash_attn_func", None)

            if backend == "flash" and q.device.type == "cuda" and callable(flash):
                try:
                    return flash(
                        q,
                        k,
                        v,
                        dropout_p=dropout_p,
                        softmax_scale=softmax_scale,
                        causal=causal,
                    )
                except (TypeError, RuntimeError, AttributeError) as exc:
                    if not _WARNED_FLASH_FALLBACK:
                        print(
                            "[SenseNova U1.5][attention] flash-attn failed at runtime "
                            f"({type(exc).__name__}: {exc}); permanently falling back to SDPA."
                        )
                        _WARNED_FLASH_FALLBACK = True
                    try:
                        qwen3.set_attn_backend("sdpa")
                    except Exception:
                        qwen3._ATTN_BACKEND = "sdpa"

            elif backend == "flash" and not callable(flash):
                if not _WARNED_FLASH_FALLBACK:
                    print(
                        "[SenseNova U1.5][attention] flash backend reported available "
                        "but flash_attn_func is not callable; falling back to SDPA."
                    )
                    _WARNED_FLASH_FALLBACK = True
                try:
                    qwen3.set_attn_backend("sdpa")
                except Exception:
                    qwen3._ATTN_BACKEND = "sdpa"

            return sdpa(
                q,
                k,
                v,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                causal=causal,
            )

        qwen3._flash_or_sdpa = safe_flash_or_sdpa
        _PATCHED = True

    effective = qwen3.effective_attn_backend()
    flash = getattr(qwen3, "flash_attn_func", None)
    if effective == "flash" and not callable(flash):
        try:
            qwen3.set_attn_backend("sdpa")
        except Exception:
            qwen3._ATTN_BACKEND = "sdpa"
        effective = "sdpa"

    return effective
