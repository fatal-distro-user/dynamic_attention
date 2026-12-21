"""Dynamic Attention: Macro-based sequence and KV-cache compression for AMD Radeon 780M.

v1 targets AMD Radeon 780M (``gfx1103``) exclusively via PyTorch ROCm and
native PyTorch ``sdpa`` (no kernel-stacking, no non-ROCm GPU fallbacks).
"""

from __future__ import annotations

TARGET_ARCH = "gfx1103"

import functools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

from dynamic_attention.compressor import (
    DEFAULT_MAX_MACROS,
    MacroCompressor,
    StreamDecompressor,
    compress,
    decompress,
    decompress_stream,
    get_special_tokens,
    validate_mode,
)

DEFAULT_NAMESPACE = "apply.iloveattention.true"


@dataclass(frozen=True)
class DynamicAttentionConfig:
    """Configuration attached to a model by :func:`dynamic_attention.apply`."""

    mode: str = "mad"
    experimental_output_fold: bool = False
    namespace: str = DEFAULT_NAMESPACE
    target_arch: str = TARGET_ARCH
    attn_implementation: str = "sdpa"
    max_macros: int = DEFAULT_MAX_MACROS


def get_rocm_device_info() -> Dict[str, Any]:
    """Inspect PyTorch ROCm runtime for the v1 target architecture (``gfx1103``).

    Strictly gates HIP device queries on ``torch.version.hip is not None`` so
    non-ROCm GPU backends are never selected or treated as valid targets.
    """
    info: Dict[str, Any] = {
        "target_arch": TARGET_ARCH,
        "torch_installed": False,
        "rocm_available": False,
        "hip_version": None,
        "gfx1103_detected": False,
        "devices": [],
    }
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return info

    info["torch_installed"] = True
    hip_version = getattr(getattr(torch, "version", None), "hip", None)
    info["hip_version"] = hip_version
    if hip_version is None:
        # Never use non-ROCm GPU backends; stay CPU-only unless PyTorch ROCm is active.
        return info

    # PyTorch ROCm exposes HIP devices through its HIP compatibility module only
    # when torch.version.hip is not None.
    hip_backend = getattr(torch, "cuda", None)
    if hip_backend is None or not hip_backend.is_available():
        return info

    info["rocm_available"] = True
    device_count = hip_backend.device_count()
    for idx in range(device_count):
        props = hip_backend.get_device_properties(idx)
        gcn_arch = str(getattr(props, "gcnArchName", ""))
        name = str(getattr(props, "name", f"hip:{idx}"))
        is_target = TARGET_ARCH in gcn_arch
        if is_target:
            info["gfx1103_detected"] = True
        info["devices"].append(
            {
                "index": idx,
                "name": name,
                "gcnArchName": gcn_arch,
                "is_target_arch": is_target,
            }
        )
    return info


def is_target_arch_available() -> bool:
    """Return True iff PyTorch ROCm is active and a ``gfx1103`` GPU is present."""
    return bool(get_rocm_device_info()["gfx1103_detected"])


def _configure_native_sdpa(model: Any) -> bool:
    """Configure HuggingFace/PyTorch model config for native SDPA without kernel-stacking."""
    config = getattr(model, "config", None)
    if config is None:
        return False

    configured = False
    if hasattr(config, "_attn_implementation"):
        try:
            setattr(config, "_attn_implementation", "sdpa")
            configured = True
        except (AttributeError, TypeError):
            pass

    if hasattr(config, "attn_implementation"):
        try:
            setattr(config, "attn_implementation", "sdpa")
            configured = True
        except (AttributeError, TypeError):
            # In newer transformers versions, attn_implementation may be a
            # read-only property backed by _attn_implementation.
            pass

    return configured


def _attach_output_folding(model: Any, compressor: MacroCompressor) -> None:
    """Attach streaming output decompression helpers that drop temp dicts at EOS."""

    def create_output_folder() -> StreamDecompressor:
        decompressor = compressor.create_stream_decompressor()
        model._last_output_fold_decompressor = decompressor
        return decompressor

    def fold_output_stream(chunks: Iterable[str]) -> Iterator[str]:
        decompressor = create_output_folder()
        return decompressor.stream(chunks)

    def fold_output_text(text: str) -> str:
        decompressor = create_output_folder()
        try:
            body = decompressor.feed(text)
            tail = decompressor.close()
            return body + tail
        finally:
            if not decompressor.is_closed:
                decompressor.close()

    model._last_output_fold_decompressor = None
    model.create_output_folder = create_output_folder
    model.fold_output_stream = fold_output_stream
    model.fold_output_text = fold_output_text

    # Wrap text-streaming generation methods if present (idempotently).
    if callable(getattr(model, "stream_generate", None)):
        orig_stream = getattr(
            model, "_dynamic_attention_orig_stream_generate", model.stream_generate
        )
        model._dynamic_attention_orig_stream_generate = orig_stream

        @functools.wraps(orig_stream)
        def _wrapped_stream_generate(*args: Any, **kwargs: Any) -> Iterator[str]:
            return fold_output_stream(orig_stream(*args, **kwargs))

        model.stream_generate = _wrapped_stream_generate

    # Wrap `generate` non-destructively: tensor/ModelOutput returns pass through
    # unchanged, while string or string-iterator outputs are unfolded and drop
    # their temporary dictionary on completion.
    if callable(getattr(model, "generate", None)):
        orig_generate = getattr(
            model, "_dynamic_attention_orig_generate", model.generate
        )
        model._dynamic_attention_orig_generate = orig_generate

        @functools.wraps(orig_generate)
        def _wrapped_generate(*args: Any, **kwargs: Any) -> Any:
            result = orig_generate(*args, **kwargs)
            if isinstance(result, str):
                return fold_output_text(result)
            if isinstance(result, Iterator):
                return fold_output_stream(result)
            return result

        model.generate = _wrapped_generate


def _restore_unwrapped_generation(model: Any) -> None:
    """Restore original generate/stream_generate if experimental_output_fold is False."""
    if hasattr(model, "_dynamic_attention_orig_stream_generate"):
        model.stream_generate = model._dynamic_attention_orig_stream_generate
    if hasattr(model, "_dynamic_attention_orig_generate"):
        model.generate = model._dynamic_attention_orig_generate


def apply(
    model: Any,
    mode: str = "mad",
    experimental_output_fold: bool = False,
    namespace: str = DEFAULT_NAMESPACE,
) -> Any:
    """Attach Dynamic Attention macro compression and native SDPA config to ``model``.

    Parameters
    ----------
    model:
        Any PyTorch ``nn.Module``, HuggingFace model, or lightweight model object.
    mode:
        Macro compression mode: ``"mad"`` (default, Macro-Adaptive Dictionary)
        or ``"safe"`` (stricter repeat-count and minimum pattern length).
    experimental_output_fold:
        When ``True``, enables streaming output decompression helpers on the
        model that unfold macro tokens incrementally and drop the temporary
        macro dictionary when generation finishes.
    namespace:
        Logical namespace identifier recorded on the patched model
        (default ``"apply.iloveattention.true"``).

    Returns
    -------
    Any
        The patched ``model`` instance.
    """
    if model is None:
        raise ValueError("model must not be None.")
    validated_mode = validate_mode(mode)
    if not isinstance(experimental_output_fold, bool):
        raise ValueError(
            "experimental_output_fold must be a bool, "
            f"got {type(experimental_output_fold).__name__}."
        )
    if not isinstance(namespace, str) or not namespace.strip():
        raise ValueError("namespace must be a non-empty string.")

    compressor = MacroCompressor(mode=validated_mode, max_macros=DEFAULT_MAX_MACROS)
    _configure_native_sdpa(model)

    da_config = DynamicAttentionConfig(
        mode=validated_mode,
        experimental_output_fold=experimental_output_fold,
        namespace=namespace,
        target_arch=TARGET_ARCH,
        attn_implementation="sdpa",
        max_macros=DEFAULT_MAX_MACROS,
    )

    model._dynamic_attention = da_config
    model.dynamic_attention_config = da_config
    model.dynamic_attention_compressor = compressor
    model.dynamic_attention_namespace = namespace
    model.dynamic_attention_target_arch = TARGET_ARCH
    model.compress_text = compressor.compress
    model.decompress_text = compressor.decompress

    if experimental_output_fold:
        _attach_output_folding(model, compressor)
    else:
        _restore_unwrapped_generation(model)

    return model


__all__ = [
    "DEFAULT_NAMESPACE",
    "DynamicAttentionConfig",
    "MacroCompressor",
    "StreamDecompressor",
    "TARGET_ARCH",
    "apply",
    "compress",
    "decompress",
    "decompress_stream",
    "get_rocm_device_info",
    "get_special_tokens",
    "is_target_arch_available",
]
