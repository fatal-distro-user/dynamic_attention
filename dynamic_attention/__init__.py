"""Dynamic Attention: Macro-based sequence and KV-cache compression for AMD ROCm GPUs.

Targets AMD Radeon 780M (``gfx1103``, RDNA 3 UMA) and AMD Radeon RX 9060 XT
(``gfx1200``, RDNA 4 discrete GDDR6) via PyTorch ROCm and native PyTorch
``sdpa`` (no kernel-stacking, no non-ROCm GPU fallbacks).
"""

from __future__ import annotations

TARGET_ARCH = "gfx1103"
SUPPORTED_ARCHS: tuple[str, ...] = ("gfx1103", "gfx1200")

import functools
import math
import re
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
RX_9060_XT_16GB_MIN_GIB: float = 10.0

ARCH_PROFILES: Dict[str, Dict[str, Any]] = {
    "gfx1103": {
        "arch": "gfx1103",
        "name": "AMD Radeon 780M",
        "family": "RDNA 3",
        "codename": "Phoenix / Hawk Point",
        "memory_type": "UMA",
        "memory_variant": "UMA",
        "recommended_precision": "bf16",
        "recommended_batch_size": 1,
        "recommended_grad_accum": 16,
        "recommended_max_seq_length": 1024,
        "gradient_checkpointing": True,
        "dataloader_pin_memory": False,
        "min_rocm_note": "ROCm 6.2+",
    },
    "gfx1200": {
        "arch": "gfx1200",
        "name": "AMD Radeon RX 9060 XT",
        "family": "RDNA 4",
        "codename": "Navi 44",
        "memory_type": "GDDR6",
        "memory_variant": "16GB GDDR6",
        "vram_variants_gb": (8, 16),
        "recommended_precision": "bf16",
        "recommended_batch_size": 2,
        "recommended_grad_accum": 8,
        "recommended_max_seq_length": 2048,
        "gradient_checkpointing": True,
        "dataloader_pin_memory": True,
        "min_rocm_note": "ROCm 7.0.2+ (ROCm 7.2+ recommended for full 16 GB VRAM stability)",
    },
}


_SUPPORTED_ARCH_PATTERN = re.compile(
    rf"(?:amdgcn-[a-z0-9_]+-[a-z0-9_]+--)?({'|'.join(map(re.escape, SUPPORTED_ARCHS))})(?::[a-z0-9_+-]+)*",
    re.ASCII,
)


def _get_hip_version(torch_mod: Any) -> Optional[str]:
    """Return a stripped non-empty ``torch.version.hip`` string, or ``None``."""
    raw = getattr(getattr(torch_mod, "version", None), "hip", None)
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped:
            return stripped
    return None


def _parse_positive_memory_bytes(raw: Any) -> Optional[int]:
    """Return a positive finite byte count as ``int``, or ``None`` if invalid/unknown."""
    if (
        isinstance(raw, (int, float))
        and not isinstance(raw, bool)
        and math.isfinite(raw)
        and raw > 0
    ):
        value = int(raw)
        return value if value > 0 else None
    return None


def match_supported_arch(gcn_arch_name: str) -> Optional[str]:
    """Return the matched supported gfx target (e.g. ``'gfx1200'``) or ``None``.

    Strictly matches single AMD ROCm target identifiers (with optional
    colon-delimited target features such as ``gfx1103:xnack-`` or
    ``gfx1200:sramecc+:xnack-`` and optional LLVM AMDGCN target triples such as
    ``amdgcn-amd-amdhsa--gfx1200``) while rejecting prefix collisions,
    multi-arch lists, negations, and non-ASCII suffixes.
    """
    if not isinstance(gcn_arch_name, str):
        return None
    normalized = gcn_arch_name.strip().lower()
    if not normalized:
        return None
    match = _SUPPORTED_ARCH_PATTERN.fullmatch(normalized)
    return match.group(1) if match else None


def get_arch_profile(
    arch: str,
    total_memory_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """Return a mutable copy of the hardware tuning profile for a supported ROCm arch.

    When ``total_memory_gb`` is provided, it must be a positive finite number
    (``int`` or ``float``, excluding ``bool``); invalid values raise
    ``ValueError`` uniformly across all supported architectures.

    When ``arch`` resolves to ``gfx1200`` (RX 9060 XT) and ``total_memory_gb``
    is below :data:`RX_9060_XT_16GB_MIN_GIB` (10.0 GiB), returns the 8 GB GDDR6
    conservative preset (also covering 16 GB cards capped near 8 GiB on older
    ROCm builds).
    """
    matched = match_supported_arch(arch)
    if matched is None:
        raise ValueError(
            f"Unsupported target architecture {arch!r}. "
            f"Supported AMD ROCm targets: {', '.join(SUPPORTED_ARCHS)}."
        )
    if total_memory_gb is not None:
        if (
            not isinstance(total_memory_gb, (int, float))
            or isinstance(total_memory_gb, bool)
            or not math.isfinite(total_memory_gb)
            or total_memory_gb <= 0
        ):
            raise ValueError(
                "total_memory_gb must be a positive finite number or None, "
                f"got {total_memory_gb!r}."
            )
    profile = dict(ARCH_PROFILES[matched])
    if (
        matched == "gfx1200"
        and total_memory_gb is not None
        and total_memory_gb < RX_9060_XT_16GB_MIN_GIB
    ):
        profile.update(
            {
                "memory_variant": "8GB GDDR6",
                "recommended_batch_size": 1,
                "recommended_grad_accum": 16,
                "recommended_max_seq_length": 1024,
                "gradient_checkpointing": True,
                "dataloader_pin_memory": True,
            }
        )
    return profile


@dataclass(frozen=True)
class DynamicAttentionConfig:
    """Configuration attached to a model by :func:`dynamic_attention.apply`."""

    mode: str = "mad"
    experimental_output_fold: bool = False
    namespace: str = DEFAULT_NAMESPACE
    target_arch: str = TARGET_ARCH
    supported_archs: tuple[str, ...] = SUPPORTED_ARCHS
    attn_implementation: str = "sdpa"
    max_macros: int = DEFAULT_MAX_MACROS


def get_rocm_device_info() -> Dict[str, Any]:
    """Inspect PyTorch ROCm runtime for supported targets (``gfx1103``, ``gfx1200``).

    Strictly gates HIP device queries on a non-empty ``torch.version.hip``
    string so non-ROCm GPU backends are never selected or treated as valid
    targets. On dual-GPU systems with both an iGPU (``gfx1103``) and discrete
    RX 9060 XT (``gfx1200``), prefers ``gfx1200`` as ``detected_arch`` while
    reporting both detection booleans.
    """
    info: Dict[str, Any] = {
        "target_arch": TARGET_ARCH,
        "supported_archs": list(SUPPORTED_ARCHS),
        "torch_installed": False,
        "rocm_available": False,
        "hip_version": None,
        "gfx1103_detected": False,
        "gfx1200_detected": False,
        "target_arch_detected": False,
        "detected_arch": None,
        "detected_device_index": None,
        "detected_profile": None,
        "devices": [],
    }
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return info

    info["torch_installed"] = True
    hip_version = _get_hip_version(torch)
    info["hip_version"] = hip_version
    if hip_version is None:
        # Never use non-ROCm GPU backends; stay CPU-only unless PyTorch ROCm is active.
        return info

    # PyTorch ROCm exposes HIP devices through its HIP compatibility module only
    # when torch.version.hip is a verified non-empty string.
    hip_backend = getattr(torch, "cuda", None)
    if hip_backend is None:
        return info
    try:
        if not hip_backend.is_available():
            return info
    except RuntimeError:
        return info

    info["rocm_available"] = True
    try:
        device_count = int(hip_backend.device_count())
    except RuntimeError:
        return info

    for idx in range(device_count):
        try:
            props = hip_backend.get_device_properties(idx)
        except RuntimeError:
            continue
        gcn_arch = str(getattr(props, "gcnArchName", ""))
        name = str(getattr(props, "name", f"hip:{idx}"))
        total_memory_bytes = _parse_positive_memory_bytes(getattr(props, "total_memory", None))
        if total_memory_bytes is not None:
            exact_total_memory_gb: Optional[float] = total_memory_bytes / (1024 ** 3)
            total_memory_gb: Optional[float] = round(exact_total_memory_gb, 2)
        else:
            exact_total_memory_gb = None
            total_memory_gb = None

        matched_arch = match_supported_arch(gcn_arch)
        is_target = matched_arch is not None
        if matched_arch == "gfx1103":
            info["gfx1103_detected"] = True
        elif matched_arch == "gfx1200":
            info["gfx1200_detected"] = True
        if is_target:
            info["target_arch_detected"] = True
            should_select = info["detected_arch"] is None or (
                matched_arch == "gfx1200" and info["detected_arch"] != "gfx1200"
            )
            if should_select:
                info["detected_arch"] = matched_arch
                info["detected_device_index"] = idx
                info["detected_profile"] = get_arch_profile(
                    matched_arch,
                    total_memory_gb=exact_total_memory_gb,
                )
        info["devices"].append(
            {
                "index": idx,
                "name": name,
                "gcnArchName": gcn_arch,
                "matched_arch": matched_arch,
                "is_target_arch": is_target,
                "total_memory_bytes": total_memory_bytes,
                "total_memory_gb": total_memory_gb,
            }
        )
    return info


def is_target_arch_available(arch: Optional[str] = None) -> bool:
    """Return True iff PyTorch ROCm is active and a supported target GPU is present.

    When ``arch`` is ``None``, returns True if any supported target
    (``gfx1103`` or ``gfx1200``) is detected. When ``arch`` is specified,
    validates it immediately before probing PyTorch ROCm and checks for that
    specific supported architecture.
    """
    matched: Optional[str] = None
    if arch is not None:
        matched = match_supported_arch(arch)
        if matched is None:
            raise ValueError(
                f"Unsupported target architecture {arch!r}. "
                f"Supported AMD ROCm targets: {', '.join(SUPPORTED_ARCHS)}."
            )
    info = get_rocm_device_info()
    if matched is None:
        return bool(info["target_arch_detected"])
    return bool(info.get(f"{matched}_detected", False))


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
    target_arch: str = TARGET_ARCH,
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
    target_arch:
        Supported AMD ROCm target architecture recorded on the patched model
        (default :data:`TARGET_ARCH`, ``"gfx1103"``; also accepts ``"gfx1200"``
        and ROCm target-feature suffixes such as ``"gfx1200:sramecc-"``).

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
    matched_arch = match_supported_arch(target_arch)
    if matched_arch is None:
        raise ValueError(
            f"Unsupported target_arch {target_arch!r}. "
            f"Supported AMD ROCm targets: {', '.join(SUPPORTED_ARCHS)}."
        )

    compressor = MacroCompressor(mode=validated_mode, max_macros=DEFAULT_MAX_MACROS)
    _configure_native_sdpa(model)

    da_config = DynamicAttentionConfig(
        mode=validated_mode,
        experimental_output_fold=experimental_output_fold,
        namespace=namespace,
        target_arch=matched_arch,
        supported_archs=SUPPORTED_ARCHS,
        attn_implementation="sdpa",
        max_macros=DEFAULT_MAX_MACROS,
    )

    model._dynamic_attention = da_config
    model.dynamic_attention_config = da_config
    model.dynamic_attention_compressor = compressor
    model.dynamic_attention_namespace = namespace
    model.dynamic_attention_target_arch = matched_arch
    model.dynamic_attention_supported_archs = SUPPORTED_ARCHS
    model.compress_text = compressor.compress
    model.decompress_text = compressor.decompress

    if experimental_output_fold:
        _attach_output_folding(model, compressor)
    else:
        _restore_unwrapped_generation(model)

    return model


__all__ = [
    "ARCH_PROFILES",
    "DEFAULT_NAMESPACE",
    "DynamicAttentionConfig",
    "MacroCompressor",
    "RX_9060_XT_16GB_MIN_GIB",
    "SUPPORTED_ARCHS",
    "StreamDecompressor",
    "TARGET_ARCH",
    "apply",
    "compress",
    "decompress",
    "decompress_stream",
    "get_arch_profile",
    "get_rocm_device_info",
    "get_special_tokens",
    "is_target_arch_available",
    "match_supported_arch",
]
