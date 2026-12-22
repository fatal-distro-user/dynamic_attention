"""Comprehensive test suite for dynamic_attention core package."""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import pytest

import dynamic_attention as da
from dynamic_attention import (
    TARGET_ARCH,
    DynamicAttentionConfig,
    MacroCompressor,
    StreamDecompressor,
    apply,
    compress,
    decompress,
    decompress_stream,
    get_special_tokens,
)
from dynamic_attention.visual import VisualDeltaCodec, VisualDeltaConfig


# ---------------------------------------------------------------------------
# Package & target architecture contract
# ---------------------------------------------------------------------------


def test_target_arch_and_exports() -> None:
    assert TARGET_ARCH == "gfx1103"
    assert da.TARGET_ARCH == "gfx1103"
    for name in (
        "TARGET_ARCH",
        "apply",
        "MacroCompressor",
        "StreamDecompressor",
        "compress",
        "decompress",
        "decompress_stream",
        "get_special_tokens",
    ):
        assert hasattr(da, name), f"Missing expected export {name!r}"


def test_target_arch_defined_at_top_of_init() -> None:
    src_lines = inspect.getsource(da).splitlines()
    # Find line index of TARGET_ARCH = "gfx1103"
    target_line = next(
        (i for i, line in enumerate(src_lines) if line.strip() == 'TARGET_ARCH = "gfx1103"'),
        None,
    )
    assert target_line is not None
    # Must appear right after docstring / __future__ import (well within top 15 lines).
    assert target_line < 15


def test_special_tokens_format_and_bounds() -> None:
    default_tokens = get_special_tokens()
    assert len(default_tokens) == 64 * 3
    assert default_tokens[:6] == [
        "<DEF_0>",
        "<END_DEF_0>",
        "<SYM_0>",
        "<DEF_1>",
        "<END_DEF_1>",
        "<SYM_1>",
    ]
    assert default_tokens[-3:] == ["<DEF_63>", "<END_DEF_63>", "<SYM_63>"]
    assert len(set(default_tokens)) == len(default_tokens)

    assert get_special_tokens(0) == []
    assert get_special_tokens(2) == [
        "<DEF_0>",
        "<END_DEF_0>",
        "<SYM_0>",
        "<DEF_1>",
        "<END_DEF_1>",
        "<SYM_1>",
    ]

    with pytest.raises(ValueError):
        get_special_tokens(-1)
    with pytest.raises(ValueError):
        get_special_tokens(True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Exact lossless round-trip & compression behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["mad", "safe"])
def test_roundtrip_edge_cases(mode: str) -> None:
    samples = [
        "",
        "a",
        "short text without repeats",
        "a < b && c > d; <div>hello</div>; <DEF_foo> <SYM_> <DEF_01>",
        "Literal macro tags: <DEF_0>alpha<END_DEF_0> and <SYM_0> and <END_DEF_9>.",
        "Already escaped literal: <ESC_DEF_0> and <ESC_ESC_SYM_2>.",
        ("Repeated literal macro doc: use <DEF_0>body<END_DEF_0> then <SYM_0>.\n" * 6),
        ("Unicode repeat: 日本語テキスト 🚀 café naïve — dynamic attention!\n" * 8),
        (r"C:\Users\dev\projects\dynamic_attention\module_alpha.py" + "\n") * 6,
        "<DEF_0<DEF_0>partial tag collision<END_DEF_0><SYM_0>",
    ]
    for sample in samples:
        compressed = compress(sample, mode=mode)
        assert decompress(compressed) == sample
        assert "".join(decompress_stream([compressed])) == sample
        # Single-character streaming must also match byte-for-byte.
        assert "".join(decompress_stream(list(compressed))) == sample


def test_needle_in_haystack_compression_and_roundtrip() -> None:
    ok_line = "[2026-12-21T00:00:00Z] service=auth-gateway region=eu-central-1 status=OK latency=4ms\n"
    err_line = "[2026-12-21T00:00:42Z] service=auth-gateway region=eu-central-1 status=ERROR code=E503 msg=upstream_timeout\n"
    raw = (ok_line * 25) + err_line + (ok_line * 25)

    compressed = compress(raw, mode="mad")
    assert len(compressed) < len(raw) * 0.25
    assert "<DEF_0>" in compressed
    assert "<END_DEF_0>" in compressed
    assert compressed.count("<SYM_0>") == 49
    assert err_line.strip() in compressed
    assert decompress(compressed) == raw


def test_interleaved_multi_pattern_compression() -> None:
    pat_a = "fn_validate_token(ctx, signature_header, issuer='auth.internal');\n"
    pat_b = "metrics.increment('request.pipeline.stage_ok', region='eu-central-1');\n"
    pat_c = "audit_log.append(event='policy_checked', outcome='ALLOW', version=3);\n"

    chunks = []
    for i in range(6):
        chunks.append(f"// step {i}\n")
        chunks.append(pat_a)
        chunks.append(f"val_{i} = process({i})\n")
        chunks.append(pat_b)
        chunks.append(f"trace_id = 'tr-{i:04d}'\n")
        chunks.append(pat_c)
    raw = "".join(chunks)

    compressed = compress(raw, mode="mad")
    assert len(compressed) < len(raw) * 0.5
    # Multiple distinct 0-indexed macros in order of first appearance.
    assert "<DEF_0>" in compressed and "<SYM_0>" in compressed
    assert "<DEF_1>" in compressed and "<SYM_1>" in compressed
    assert "<DEF_2>" in compressed and "<SYM_2>" in compressed
    assert compressed.index("<DEF_0>") < compressed.index("<DEF_1>") < compressed.index("<DEF_2>")
    assert decompress(compressed) == raw


def test_in_context_thought_repeats_and_determinism() -> None:
    thought = "Verify invariant: memory_budget_mb <= 4096 on Radeon 780M (gfx1103)."
    raw = (
        f"Step 1: {thought} Check prefill.\n"
        f"Step 2: {thought} Check decode.\n"
        f"Step 3: {thought} Check KV cache.\n"
        f"Step 4: {thought} Final confirmation.\n"
    )
    c1 = compress(raw, mode="mad")
    c2 = compress(raw, mode="mad")
    assert c1 == c2  # Deterministic
    assert len(c1) < len(raw)
    assert "<DEF_0>" in c1 and c1.count("<SYM_0>") == 3
    assert decompress(c1) == raw


def test_max_macros_limit_is_respected() -> None:
    blocks = [
        "alpha_service_gateway_healthcheck_nominal_eu_west_1\n",
        "beta_database_replica_lag_zero_ms_primary_synced\n",
        "gamma_cache_cluster_hit_rate_99_percent_optimal\n",
        "delta_scheduler_worker_queue_empty_ready_state\n",
        "epsilon_telemetry_pipeline_export_batch_complete\n",
        "zeta_auth_verifier_jwt_key_rotation_validated\n",
    ]
    raw = "".join(b * 4 for b in blocks)
    compressed = compress(raw, mode="mad", max_macros=2)
    assert "<DEF_0>" in compressed
    assert "<DEF_1>" in compressed
    assert "<DEF_2>" not in compressed
    assert decompress(compressed) == raw

    compressed_zero = compress(raw, mode="mad", max_macros=0)
    assert compressed_zero == raw


def test_handcrafted_and_nested_decompression() -> None:
    # Nested definition and symbol inside another definition.
    encoded = "<DEF_0>alpha<END_DEF_0> <DEF_1><SYM_0>-beta<END_DEF_1> <SYM_1>"
    assert decompress(encoded) == "alpha alpha-beta alpha-beta"
    assert "".join(decompress_stream(list(encoded))) == "alpha alpha-beta alpha-beta"

    nested = "<DEF_0>start <DEF_1>inner<END_DEF_1> end<END_DEF_0> | <SYM_0> | <SYM_1>"
    expected = "start inner end | start inner end | inner"
    assert decompress(nested) == expected
    assert "".join(decompress_stream(list(nested))) == expected


# ---------------------------------------------------------------------------
# Break-even economics and "mad" vs "safe" thresholds
# ---------------------------------------------------------------------------


def test_invalid_mode_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Invalid compression mode"):
        MacroCompressor(mode="turbo")
    with pytest.raises(ValueError, match="Invalid compression mode"):
        compress("hello world" * 10, mode="invalid")
    with pytest.raises(ValueError, match="max_macros"):
        MacroCompressor(mode="mad", max_macros=-5)


def test_break_even_economics_no_bloat() -> None:
    # Overhead for macro 0 is len("<DEF_0>") + len("<END_DEF_0>") + (c - 1) * len("<SYM_0>")
    # = 7 + 11 + (c - 1) * 7 = 18 + 7*(c - 1).
    # A 15-char string repeated twice has original=30, compressed=15+18+7=40 -> -10 chars (must NOT compress).
    char_sav, _ = MacroCompressor.compute_savings("123456789012345", repeat_count=2, macro_id=0)
    assert char_sav == -10

    short_repeat = "123456789012345 | 123456789012345"
    compressed = compress(short_repeat, mode="mad")
    assert compressed == short_repeat
    assert "<DEF_0>" not in compressed

    # Every compressed normal text must be <= original length (strictly < if any macro is emitted).
    pat = "service=payments endpoint=/v1/authorize status=200\n"
    raw = pat * 5
    compressed_mad = compress(raw, mode="mad")
    assert "<DEF_0>" in compressed_mad
    assert len(compressed_mad) < len(raw)


def test_mad_vs_safe_thresholds() -> None:
    # Case 1: 30-char pattern repeated 2 times.
    # char_savings = 2*30 - (30 + 18 + 7) = +5 > 0 (mad accepts),
    # repeat_count=2 < safe.min_repeats=3 (safe rejects).
    pat_two = "alpha_beta_gamma_delta_epsilon"  # 30 chars
    raw_two = f"First: {pat_two}. Second: {pat_two}."
    c_mad_two = compress(raw_two, mode="mad")
    c_safe_two = compress(raw_two, mode="safe")
    assert "<DEF_0>" in c_mad_two and len(c_mad_two) < len(raw_two)
    assert "<DEF_0>" not in c_safe_two and c_safe_two == raw_two
    assert decompress(c_mad_two) == raw_two
    assert decompress(c_safe_two) == raw_two

    # Case 2: 16-char pattern repeated 5 times.
    # len=16 >= mad.min_pattern_len=12, char_savings = 80 - (16 + 18 + 28) = +18 (mad accepts),
    # len=16 < safe.min_pattern_len=24 (safe rejects).
    pat_short = "status=OK_200!\n "  # 16 chars
    raw_short = pat_short * 5
    c_mad_short = compress(raw_short, mode="mad")
    c_safe_short = compress(raw_short, mode="safe")
    assert "<DEF_0>" in c_mad_short and len(c_mad_short) < len(raw_short)
    assert "<DEF_0>" not in c_safe_short and c_safe_short == raw_short

    # Case 3: 42-char pattern repeated 5 times -> BOTH mad and safe compress.
    pat_long = "telemetry_worker_node_eu_central_1 status=OK\n"
    raw_long = pat_long * 5
    c_mad_long = compress(raw_long, mode="mad")
    c_safe_long = compress(raw_long, mode="safe")
    assert "<DEF_0>" in c_mad_long and len(c_mad_long) < len(raw_long)
    assert "<DEF_0>" in c_safe_long and len(c_safe_long) < len(raw_long)
    assert decompress(c_mad_long) == raw_long
    assert decompress(c_safe_long) == raw_long


# ---------------------------------------------------------------------------
# Streaming decompression & temporary dictionary cleanup at EOS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 7, 13, 64, 1024])
def test_streaming_decompression_various_chunk_sizes(chunk_size: int) -> None:
    ok_line = "[worker-01] heartbeat=OK queue_depth=0 temp_c=52\n"
    raw = (ok_line * 10) + "[worker-01] ERROR code=E42\n" + (ok_line * 10)
    compressed = compress(raw, mode="mad")
    chunks = [compressed[i : i + chunk_size] for i in range(0, len(compressed), chunk_size)]

    comp = MacroCompressor(mode="mad")
    output = "".join(comp.decompress_stream(chunks))
    assert output == raw
    assert comp.last_stream_decompressor is not None
    assert comp.last_stream_decompressor.is_closed is True
    assert comp.last_stream_decompressor.dictionary_size == 0
    assert comp.last_stream_decompressor.active_macros == {}


def test_streaming_mid_tag_splits_incremental_emission_and_dict_drop() -> None:
    chunks = [
        "Prefix ",
        "<DE",
        "F_0>",
        "AMD Radeon ",
        "780M",
        "<END_",
        "DEF_0>",
        " uses ",
        "<S",
        "YM_0>",
        "!",
    ]
    sd = StreamDecompressor()

    # Feed up to inside the definition before <END_DEF_0> arrives.
    assert sd.feed(chunks[0]) == "Prefix "
    assert sd.feed(chunks[1]) == ""
    assert sd.feed(chunks[2]) == ""
    # Incremental emission: text inside <DEF_0>...<END_DEF_0> is emitted immediately.
    assert sd.feed(chunks[3]) == "AMD Radeon "
    assert sd.feed(chunks[4]) == "780M"
    assert sd.dictionary_size == 0  # Not committed until <END_DEF_0>

    # Close definition -> dictionary now holds macro 0.
    assert sd.feed(chunks[5]) == ""
    assert sd.feed(chunks[6]) == ""
    assert sd.dictionary_size == 1
    assert sd.active_macros == {0: "AMD Radeon 780M"}
    assert sd.is_closed is False

    # Symbol split mid-tag expands cleanly.
    assert sd.feed(chunks[7]) == " uses "
    assert sd.feed(chunks[8]) == ""
    assert sd.feed(chunks[9]) == "AMD Radeon 780M"
    assert sd.feed(chunks[10]) == "!"
    assert sd.dictionary_size == 1

    # End-of-stream explicitly drops the temporary dictionary.
    assert sd.close() == ""
    assert sd.is_closed is True
    assert sd.dictionary_size == 0
    assert sd.active_macros == {}

    # Feeding after close must fail loudly.
    with pytest.raises(RuntimeError):
        sd.feed("more")


def test_streaming_drops_dict_even_on_early_consumer_close() -> None:
    encoded = "<DEF_0>repeated phrase for early stop<END_DEF_0> <SYM_0> <SYM_0>"
    comp = MacroCompressor()
    gen = comp.decompress_stream(["<DEF_0>repeated phrase for early stop<END_DEF_0>", " <SYM_0>", " <SYM_0>"])
    first = next(gen)
    assert first == "repeated phrase for early stop"
    assert comp.last_stream_decompressor is not None
    assert comp.last_stream_decompressor.dictionary_size == 1

    # Consumer aborts early -> finally block still drops the dictionary.
    gen.close()
    assert comp.last_stream_decompressor.is_closed is True
    assert comp.last_stream_decompressor.dictionary_size == 0
    assert comp.last_stream_decompressor.active_macros == {}


def test_streaming_truncated_trailing_tag_preserved() -> None:
    chunks = ["hello ", "<DE", "F_0"]
    assert "".join(decompress_stream(chunks)) == "hello <DEF_0"


# ---------------------------------------------------------------------------
# da.apply(...) API contract & experimental_output_fold
# ---------------------------------------------------------------------------


class DummyHFModel:
    """Lightweight HuggingFace-like model stub for CPU unit tests."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(_attn_implementation="eager")
        self.attn_layer_sentinel = object()

    def generate(self, prompt: str) -> str:
        return f"<DEF_0>status=OK worker=780m<END_DEF_0> | <SYM_0> | {prompt}"

    def stream_generate(self, prompt: str) -> Iterator[str]:
        parts = [
            "<DE",
            "F_0>status=OK ",
            "worker=780m<END_",
            "DEF_0> | ",
            "<SY",
            "M_0> | ",
            prompt,
        ]
        for p in parts:
            yield p


class DummyTensorGenerateModel:
    """Stub mimicking HF generate() returning non-string token IDs."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(_attn_implementation="eager")

    def generate(self, input_ids: list[int]) -> list[int]:
        return input_ids + [42]


def test_apply_defaults_and_sdpa_without_kernel_stacking() -> None:
    model = DummyHFModel()
    orig_attn = model.attn_layer_sentinel

    patched = apply(model)
    assert patched is model
    assert isinstance(model.dynamic_attention_config, DynamicAttentionConfig)
    assert model.dynamic_attention_config.mode == "mad"
    assert model.dynamic_attention_config.experimental_output_fold is False
    assert model.dynamic_attention_config.namespace == "apply.iloveattention.true"
    assert model.dynamic_attention_config.target_arch == "gfx1103"
    assert model.dynamic_attention_target_arch == "gfx1103"
    assert model.dynamic_attention_namespace == "apply.iloveattention.true"
    assert model.config._attn_implementation == "sdpa"
    # Confirm no kernel stacking / attention replacement.
    assert model.attn_layer_sentinel is orig_attn

    # Without experimental_output_fold, generate returns raw string untouched.
    assert "<DEF_0>" in model.generate("ping")


def test_apply_custom_args_and_validation() -> None:
    plain_model = SimpleNamespace()
    apply(
        plain_model,
        mode="safe",
        experimental_output_fold=False,
        namespace="custom.namespace.test",
    )
    assert plain_model.dynamic_attention_config.mode == "safe"
    assert plain_model.dynamic_attention_namespace == "custom.namespace.test"
    assert plain_model.dynamic_attention_target_arch == "gfx1103"

    with pytest.raises(ValueError):
        apply(None)
    with pytest.raises(ValueError):
        apply(SimpleNamespace(), mode="invalid_mode")
    with pytest.raises(ValueError):
        apply(SimpleNamespace(), namespace="   ")
    with pytest.raises(ValueError):
        apply(SimpleNamespace(), experimental_output_fold="yes")  # type: ignore[arg-type]


def test_apply_experimental_output_fold_streaming_and_dict_drop() -> None:
    model = DummyHFModel()
    da.apply(model, mode="mad", experimental_output_fold=True)
    assert model.dynamic_attention_config.experimental_output_fold is True

    # 1. Wrapped generate() returning macro-encoded str unfolds and drops temp dict.
    out_text = model.generate("check")
    assert out_text == "status=OK worker=780m | status=OK worker=780m | check"
    assert model._last_output_fold_decompressor is not None
    assert model._last_output_fold_decompressor.is_closed is True
    assert model._last_output_fold_decompressor.active_macros == {}

    # 2. Wrapped stream_generate() unfolds across mid-tag splits and drops temp dict at EOS.
    gen = model.stream_generate("done")
    collected = []
    for chunk in gen:
        collected.append(chunk)
    assert "".join(collected) == "status=OK worker=780m | status=OK worker=780m | done"
    assert model._last_output_fold_decompressor.is_closed is True
    assert model._last_output_fold_decompressor.dictionary_size == 0
    assert model._last_output_fold_decompressor.active_macros == {}

    # 3. Direct fold_output_stream helper works on arbitrary chunks.
    folded = "".join(
        model.fold_output_stream(["<DEF_0>hello<END_", "DEF_0> ", "<SYM_0>"])
    )
    assert folded == "hello hello"
    assert model._last_output_fold_decompressor.is_closed is True
    assert model._last_output_fold_decompressor.dictionary_size == 0

    # 4. Re-applying with experimental_output_fold=False restores raw generation.
    da.apply(model, mode="mad", experimental_output_fold=False)
    assert "<DEF_0>" in model.generate("raw")


def test_apply_experimental_output_fold_preserves_non_string_generate() -> None:
    model = DummyTensorGenerateModel()
    da.apply(model, mode="mad", experimental_output_fold=True)
    assert model.generate([1, 2, 3]) == [1, 2, 3, 42]
    assert model.config._attn_implementation == "sdpa"


# ---------------------------------------------------------------------------
# Phase 2 visual stub & performance sanity
# ---------------------------------------------------------------------------


def test_visual_phase2_stub() -> None:
    cfg = VisualDeltaConfig()
    assert cfg.target_arch == "gfx1103"
    codec = VisualDeltaCodec(cfg)
    with pytest.raises(NotImplementedError, match="Phase 2"):
        codec.encode(frames=[])
    with pytest.raises(NotImplementedError, match="Phase 2"):
        codec.decode(encoded=[])


def test_compressor_performance_sanity() -> None:
    line = "[2026-12-21T23:00:00Z] host=radeon-780m service=inference status=OK kv_mb=512\n"
    raw = (line * 80) + "[2026-12-21T23:00:01Z] host=radeon-780m service=inference status=ERROR code=E99\n" + (line * 80)
    t0 = time.perf_counter()
    compressed = compress(raw, mode="mad")
    recovered = decompress(compressed)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert recovered == raw
    assert len(compressed) < len(raw) * 0.25
    assert elapsed_ms < 500.0


# ---------------------------------------------------------------------------
# Shared CPU-only fake PyTorch factory (zero torch dependency)
# ---------------------------------------------------------------------------

_GIB = 1024 ** 3


def _make_fake_torch(
    *,
    hip: str | None = None,
    cuda_available: bool = False,
    devices: list[tuple[str, str, int]] | None = None,
    free_mem_bytes: int | None = None,
    torch_version: str | None = None,
) -> SimpleNamespace:
    """Create a minimal fake ``torch`` module for deterministic ROCm/CUDA/CPU tests."""
    dev_list = list(devices or [])

    def _get_device_properties(idx: int) -> SimpleNamespace:
        name, gcn_arch, total_mem = dev_list[idx]
        return SimpleNamespace(name=name, gcnArchName=gcn_arch, total_memory=total_mem)

    def _mem_get_info(idx: int = 0) -> tuple[int, int]:
        _, _, total_mem = dev_list[idx]
        free_b = free_mem_bytes if free_mem_bytes is not None else int(total_mem * 0.9)
        return free_b, total_mem

    if torch_version is None:
        if hip is not None:
            torch_version = f"2.6.0+rocm{hip}"
        elif cuda_available:
            torch_version = "2.6.0+cu124"
        else:
            torch_version = "2.6.0+cpu"

    return SimpleNamespace(
        __version__=torch_version,
        version=SimpleNamespace(
            hip=hip,
            cuda=None if hip is not None else ("12.4" if cuda_available else None),
        ),
        cuda=SimpleNamespace(
            is_available=lambda: bool(cuda_available),
            device_count=lambda: len(dev_list),
            get_device_properties=_get_device_properties,
            mem_get_info=_mem_get_info,
        ),
        device=lambda spec: SimpleNamespace(type=spec.split(":")[0], spec=spec),
    )


# ---------------------------------------------------------------------------
# Multi-arch (gfx1103 + gfx1200) exports, matching, and VRAM-aware profiles
# ---------------------------------------------------------------------------


def test_supported_archs_and_extended_exports() -> None:
    assert da.TARGET_ARCH == "gfx1103"
    assert da.SUPPORTED_ARCHS == ("gfx1103", "gfx1200")
    assert da.TARGET_ARCH == da.SUPPORTED_ARCHS[0]
    assert da.RX_9060_XT_16GB_MIN_GIB == 10.0

    expected_exports = {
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
    }
    assert expected_exports.issubset(set(da.__all__))
    for symbol in expected_exports:
        assert hasattr(da, symbol), f"Missing export {symbol!r}"


@pytest.mark.parametrize(
    ("raw_arch", "expected"),
    [
        ("gfx1103", "gfx1103"),
        ("gfx1103:xnack-", "gfx1103"),
        ("GFX1103:xnack+", "gfx1103"),
        ("  gfx1103:sramecc-  ", "gfx1103"),
        ("amdgcn-amd-amdhsa--gfx1103", "gfx1103"),
        ("gfx1200", "gfx1200"),
        ("gfx1200:sramecc-", "gfx1200"),
        ("GFX1200:xnack-", "gfx1200"),
        ("  gfx1200:sramecc-  ", "gfx1200"),
        ("amdgcn-amd-amdhsa--gfx1200", "gfx1200"),
    ],
)
def test_match_supported_arch_valid_and_suffixes(raw_arch: str, expected: str) -> None:
    assert da.match_supported_arch(raw_arch) == expected


@pytest.mark.parametrize(
    "bad_arch",
    [
        "",
        "   ",
        None,
        123,
        "gfx1100",
        "gfx1030",
        "gfx1201",
        "gfx12000",
        "gfx12001",
        "gfx11031",
        "gfx11030:xnack-",
        "sm_89",
        "sm_90",
        "cuda",
        "xpu",
        "cpu",
    ],
)
def test_match_supported_arch_rejects_unsupported_and_prefix_traps(bad_arch: object) -> None:
    assert da.match_supported_arch(bad_arch) is None  # type: ignore[arg-type]


def test_arch_profiles_and_vram_aware_get_arch_profile() -> None:
    p_780m = da.ARCH_PROFILES["gfx1103"]
    assert p_780m["family"] == "RDNA 3"
    assert p_780m["codename"] == "Phoenix / Hawk Point"
    assert p_780m["memory_type"] == "UMA"
    assert p_780m["memory_variant"] == "UMA"
    assert p_780m["recommended_precision"] == "bf16"
    assert p_780m["recommended_batch_size"] == 1
    assert p_780m["recommended_grad_accum"] == 16
    assert p_780m["recommended_max_seq_length"] == 1024
    assert p_780m["gradient_checkpointing"] is True
    assert p_780m["dataloader_pin_memory"] is False

    p_9060 = da.ARCH_PROFILES["gfx1200"]
    assert p_9060["family"] == "RDNA 4"
    assert p_9060["codename"] == "Navi 44"
    assert p_9060["memory_type"] == "GDDR6"
    assert p_9060["memory_variant"] == "16GB GDDR6"
    assert p_9060["vram_variants_gb"] == (8, 16)
    assert p_9060["recommended_precision"] == "bf16"
    assert p_9060["recommended_batch_size"] == 2
    assert p_9060["recommended_grad_accum"] == 8
    assert p_9060["recommended_max_seq_length"] == 2048
    assert p_9060["gradient_checkpointing"] is True
    assert p_9060["dataloader_pin_memory"] is True

    # VRAM-aware overrides for RX 9060 XT 8 GB vs 16 GB.
    prof_8gb = da.get_arch_profile("gfx1200:sramecc-", total_memory_gb=8.0)
    assert prof_8gb["memory_variant"] == "8GB GDDR6"
    assert prof_8gb["recommended_batch_size"] == 1
    assert prof_8gb["recommended_grad_accum"] == 16
    assert prof_8gb["recommended_max_seq_length"] == 1024
    assert prof_8gb["gradient_checkpointing"] is True
    assert prof_8gb["dataloader_pin_memory"] is True

    prof_16gb = da.get_arch_profile("gfx1200:sramecc-", total_memory_gb=16.0)
    assert prof_16gb["memory_variant"] == "16GB GDDR6"
    assert prof_16gb["recommended_batch_size"] == 2
    assert prof_16gb["recommended_grad_accum"] == 8
    assert prof_16gb["recommended_max_seq_length"] == 2048
    assert prof_16gb["dataloader_pin_memory"] is True

    # Mutating returned profile must NOT mutate module-level ARCH_PROFILES.
    prof_16gb["recommended_batch_size"] = 99
    assert da.ARCH_PROFILES["gfx1200"]["recommended_batch_size"] == 2

    # Invalid architectures raise ValueError.
    for bad in ("sm_89", "gfx1201", "gfx12000", "", None):
        with pytest.raises(ValueError, match="Unsupported target architecture"):
            da.get_arch_profile(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Mocked get_rocm_device_info() & is_target_arch_available()
# ---------------------------------------------------------------------------


def test_rocm_device_info_torch_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    info = da.get_rocm_device_info()
    assert info["torch_installed"] is False
    assert info["rocm_available"] is False
    assert info["target_arch_detected"] is False
    assert info["detected_arch"] is None
    assert info["detected_device_index"] is None
    assert info["detected_profile"] is None
    assert info["devices"] == []
    assert da.is_target_arch_available() is False
    assert da.is_target_arch_available("gfx1103") is False
    assert da.is_target_arch_available("gfx1200") is False


def test_rocm_device_info_cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch(hip=None, cuda_available=False))
    info = da.get_rocm_device_info()
    assert info["torch_installed"] is True
    assert info["hip_version"] is None
    assert info["rocm_available"] is False
    assert info["target_arch_detected"] is False
    assert da.is_target_arch_available() is False


def test_rocm_device_info_rejects_nvidia_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cuda_torch = _make_fake_torch(
        hip=None,
        cuda_available=True,
        devices=[("NVIDIA GeForce RTX 4090", "sm_89", 24 * _GIB)],
    )
    monkeypatch.setitem(sys.modules, "torch", fake_cuda_torch)
    info = da.get_rocm_device_info()
    assert info["torch_installed"] is True
    assert info["hip_version"] is None
    assert info["rocm_available"] is False
    assert info["target_arch_detected"] is False
    assert info["gfx1103_detected"] is False
    assert info["gfx1200_detected"] is False
    assert info["devices"] == []
    assert da.is_target_arch_available() is False
    assert da.is_target_arch_available("gfx1103") is False
    assert da.is_target_arch_available("gfx1200") is False


def test_rocm_device_info_rocm_no_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch(hip="7.2.0", cuda_available=False))
    info = da.get_rocm_device_info()
    assert info["torch_installed"] is True
    assert info["hip_version"] == "7.2.0"
    assert info["rocm_available"] is False
    assert info["target_arch_detected"] is False
    assert da.is_target_arch_available() is False


def test_rocm_device_info_gfx1103_780m(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _make_fake_torch(
        hip="6.2.41133",
        cuda_available=True,
        devices=[("AMD Radeon 780M Graphics", "gfx1103:xnack-", 16 * _GIB)],
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    info = da.get_rocm_device_info()
    assert info["rocm_available"] is True
    assert info["gfx1103_detected"] is True
    assert info["gfx1200_detected"] is False
    assert info["target_arch_detected"] is True
    assert info["detected_arch"] == "gfx1103"
    assert info["detected_device_index"] == 0
    assert info["detected_profile"]["memory_type"] == "UMA"
    assert info["devices"][0]["total_memory_bytes"] == 16 * _GIB
    assert info["devices"][0]["total_memory_gb"] == 16.0
    assert da.is_target_arch_available() is True
    assert da.is_target_arch_available("gfx1103") is True
    assert da.is_target_arch_available("gfx1200") is False


@pytest.mark.parametrize(
    ("vram_gib", "expected_variant", "expected_bs", "expected_seq"),
    [
        (16, "16GB GDDR6", 2, 2048),
        (8, "8GB GDDR6", 1, 1024),
    ],
)
def test_rocm_device_info_gfx1200_9060xt(
    monkeypatch: pytest.MonkeyPatch,
    vram_gib: int,
    expected_variant: str,
    expected_bs: int,
    expected_seq: int,
) -> None:
    fake_torch = _make_fake_torch(
        hip="7.2.0",
        cuda_available=True,
        devices=[("AMD Radeon RX 9060 XT", "gfx1200:sramecc-", vram_gib * _GIB)],
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    info = da.get_rocm_device_info()
    assert info["rocm_available"] is True
    assert info["gfx1200_detected"] is True
    assert info["gfx1103_detected"] is False
    assert info["target_arch_detected"] is True
    assert info["detected_arch"] == "gfx1200"
    assert info["detected_device_index"] == 0
    assert info["detected_profile"]["memory_type"] == "GDDR6"
    assert info["detected_profile"]["memory_variant"] == expected_variant
    assert info["detected_profile"]["recommended_batch_size"] == expected_bs
    assert info["detected_profile"]["recommended_max_seq_length"] == expected_seq
    assert info["devices"][0]["total_memory_gb"] == float(vram_gib)
    assert da.is_target_arch_available() is True
    assert da.is_target_arch_available("gfx1200") is True
    assert da.is_target_arch_available("gfx1103") is False


def test_rocm_device_info_unsupported_rocm_arch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _make_fake_torch(
        hip="7.2.0",
        cuda_available=True,
        devices=[("AMD Radeon RX 9070 XT", "gfx1201:sramecc-", 16 * _GIB)],
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    info = da.get_rocm_device_info()
    assert info["rocm_available"] is True
    assert info["target_arch_detected"] is False
    assert info["detected_arch"] is None
    assert info["detected_device_index"] is None
    assert info["devices"][0]["matched_arch"] is None
    assert da.is_target_arch_available() is False


def test_rocm_device_info_dual_gpu_prefers_discrete_gfx1200(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _make_fake_torch(
        hip="7.2.0",
        cuda_available=True,
        devices=[
            ("AMD Radeon 780M Graphics", "gfx1103:xnack-", 8 * _GIB),
            ("AMD Radeon RX 9060 XT", "gfx1200:sramecc-", 16 * _GIB),
        ],
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    info = da.get_rocm_device_info()
    assert info["gfx1103_detected"] is True
    assert info["gfx1200_detected"] is True
    assert info["target_arch_detected"] is True
    assert info["detected_arch"] == "gfx1200"
    assert info["detected_device_index"] == 1
    assert info["detected_profile"]["memory_variant"] == "16GB GDDR6"
    assert info["detected_profile"]["recommended_batch_size"] == 2
    assert da.is_target_arch_available("gfx1103") is True
    assert da.is_target_arch_available("gfx1200") is True


def test_is_target_arch_available_validates_before_probing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _should_not_be_called() -> dict[str, object]:
        raise AssertionError("get_rocm_device_info() must not run for invalid arch")

    monkeypatch.setattr(da, "get_rocm_device_info", _should_not_be_called)
    for invalid_arch in ("sm_90", "gfx1201", "gfx12000", "xpu", 123):
        with pytest.raises(ValueError, match="Unsupported target architecture"):
            da.is_target_arch_available(invalid_arch)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# DynamicAttentionConfig, VisualDeltaConfig, and apply(target_arch=...)
# ---------------------------------------------------------------------------


def test_apply_target_arch_and_config_supported_archs() -> None:
    default_cfg = DynamicAttentionConfig()
    assert default_cfg.target_arch == "gfx1103"
    assert default_cfg.supported_archs == ("gfx1103", "gfx1200")
    assert default_cfg.attn_implementation == "sdpa"

    visual_cfg = VisualDeltaConfig()
    assert visual_cfg.target_arch == "gfx1103"
    assert visual_cfg.supported_archs == ("gfx1103", "gfx1200")

    model = DummyHFModel()
    da.apply(model, mode="mad", target_arch="gfx1200:sramecc-")
    assert model.dynamic_attention_config.target_arch == "gfx1200"
    assert model.dynamic_attention_config.supported_archs == ("gfx1103", "gfx1200")
    assert model.dynamic_attention_target_arch == "gfx1200"
    assert model.dynamic_attention_supported_archs == ("gfx1103", "gfx1200")
    assert model.config._attn_implementation == "sdpa"

    for bad_target in ("sm_90", "gfx1201", "gfx12000", ""):
        with pytest.raises(ValueError, match="Unsupported target_arch"):
            da.apply(SimpleNamespace(), target_arch=bad_target)


# ---------------------------------------------------------------------------
# CLI Script Unit Tests (check_780m, check_9060xt, bench, train_lora)
# ---------------------------------------------------------------------------


def test_check_780m_inspect_rocm_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import check_780m

    # 1. RX 9060 XT 16 GB with auto & gfx1200
    monkeypatch.setitem(
        sys.modules,
        "torch",
        _make_fake_torch(
            hip="7.2.0",
            cuda_available=True,
            devices=[("AMD Radeon RX 9060 XT", "gfx1200:sramecc-", 16 * _GIB)],
        ),
    )
    info_auto = check_780m.inspect_rocm_environment(expected_arch="auto")
    assert info_auto["target_arch_detected"] is True
    assert info_auto["matched_arch"] == "gfx1200"
    assert info_auto["gfx1200_detected"] is True
    assert info_auto["status"] == "rocm_gfx1200_ok"
    assert "Full discrete GDDR6 VRAM" in str(info_auto["vram_note"])

    info_req = check_780m.inspect_rocm_environment(expected_arch="GFX1200")
    assert info_req["target_arch_detected"] is True
    assert info_req["expected_arch"] == "gfx1200"

    # 2. RX 9060 XT 8 GB (< 10.0 GiB threshold triggers advisory vram_note)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        _make_fake_torch(
            hip="7.0.2",
            cuda_available=True,
            devices=[("AMD Radeon RX 9060 XT", "gfx1200:sramecc-", 8 * _GIB)],
        ),
    )
    info_8gb = check_780m.inspect_rocm_environment(expected_arch="gfx1200")
    assert info_8gb["target_arch_detected"] is True
    assert "8 GB model" in str(info_8gb["vram_note"])
    assert "ROCm 7.2+" in str(info_8gb["vram_note"])

    # 3. 780M present when gfx1200 is explicitly requested -> rocm_wrong_arch
    monkeypatch.setitem(
        sys.modules,
        "torch",
        _make_fake_torch(
            hip="6.2.41133",
            cuda_available=True,
            devices=[("AMD Radeon 780M", "gfx1103:xnack-", 16 * _GIB)],
        ),
    )
    info_mismatch = check_780m.inspect_rocm_environment(expected_arch="gfx1200")
    assert info_mismatch["gfx1103_detected"] is True
    assert info_mismatch["target_arch_detected"] is False
    assert info_mismatch["status"] == "rocm_wrong_arch"

    # 4. Prefix trap gfx12000 must NOT match gfx1200
    monkeypatch.setitem(
        sys.modules,
        "torch",
        _make_fake_torch(
            hip="7.2.0",
            cuda_available=True,
            devices=[("Hypothetical GPU", "gfx12000", 16 * _GIB)],
        ),
    )
    info_trap = check_780m.inspect_rocm_environment(expected_arch="auto")
    assert info_trap["target_arch_detected"] is False
    assert info_trap["status"] == "rocm_wrong_arch"

    # 5. Out-of-range device index
    info_oob = check_780m.inspect_rocm_environment(device_index=3, expected_arch="auto")
    assert info_oob["status"] == "rocm_invalid_index"

    # 6. NVIDIA CUDA rejected
    monkeypatch.setitem(
        sys.modules,
        "torch",
        _make_fake_torch(
            hip=None,
            cuda_available=True,
            devices=[("NVIDIA RTX 4090", "sm_89", 24 * _GIB)],
        ),
    )
    info_cuda = check_780m.inspect_rocm_environment(expected_arch="auto")
    assert info_cuda["nvidia_cuda_detected"] is True
    assert info_cuda["target_arch_detected"] is False
    assert info_cuda["status"] == "unsupported_nvidia_cuda"

    # 7. CPU-only and torch-missing
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch(hip=None, cuda_available=False))
    assert check_780m.inspect_rocm_environment()["status"] == "cpu_only"

    monkeypatch.setitem(sys.modules, "torch", None)
    assert check_780m.inspect_rocm_environment()["status"] == "torch_missing"

    # 8. Invalid expected_arch raises ValueError
    with pytest.raises(ValueError, match="Unsupported expected_arch"):
        check_780m.inspect_rocm_environment(expected_arch="sm_90")


def test_check_780m_cli_arch_allow_cpu_and_nvidia_rejection(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import check_780m

    # CPU-only host without torch: --allow-cpu passes for auto & gfx1200
    monkeypatch.setitem(sys.modules, "torch", None)
    assert check_780m.main(["--allow-cpu", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["target_arch"] == "gfx1103"
    assert payload["supported_archs"] == ["gfx1103", "gfx1200"]
    assert payload["requested_arch"] == "auto"

    assert check_780m.main(["--arch", "gfx1200", "--allow-cpu", "--json"]) == 0
    payload_1200 = json.loads(capsys.readouterr().out)
    assert payload_1200["passed"] is True
    assert payload_1200["requested_arch"] == "gfx1200"
    assert payload_1200["rocm"]["expected_arch"] == "gfx1200"

    # Without --allow-cpu on CPU-only host -> exit 1
    assert check_780m.main(["--arch", "gfx1200", "--json"]) == 1
    payload_fail = json.loads(capsys.readouterr().out)
    assert payload_fail["passed"] is False

    # Mocked NVIDIA CUDA MUST fail even with --allow-cpu
    monkeypatch.setattr(
        check_780m,
        "inspect_rocm_environment",
        lambda device_index=0, expected_arch="auto": {
            "torch_installed": False,
            "torch_version": "2.6.0+cu124",
            "hip_version": None,
            "rocm_available": False,
            "nvidia_cuda_detected": True,
            "expected_arch": expected_arch,
            "allowed_archs": ["gfx1103", "gfx1200"],
            "gfx1103_detected": False,
            "gfx1200_detected": False,
            "target_arch_detected": False,
            "matched_arch": None,
            "device_count": 0,
            "device_name": None,
            "gcn_arch_name": None,
            "device_memory_total_bytes": None,
            "device_memory_free_bytes": None,
            "vram_note": None,
            "status": "unsupported_nvidia_cuda",
            "message": "UNSUPPORTED: NVIDIA CUDA detected",
        },
    )
    assert check_780m.main(["--allow-cpu", "--json"]) == 1
    payload_cuda = json.loads(capsys.readouterr().out)
    assert payload_cuda["passed"] is False
    assert payload_cuda["rocm"]["nvidia_cuda_detected"] is True

    # Invalid --arch exits with argparse code 2
    with pytest.raises(SystemExit) as exc_info:
        check_780m.main(["--arch", "sm_89"])
    assert exc_info.value.code == 2


def test_check_9060xt_wrapper_delegates_and_shares_module(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import check_780m, check_9060xt

    # Module object must be unified so pytest monkeypatching works transparently.
    assert check_9060xt._check_780m is check_780m

    monkeypatch.setitem(sys.modules, "torch", None)
    assert check_9060xt.main(["--allow-cpu", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["requested_arch"] == "gfx1200"
    assert payload["target_arch"] == "gfx1103"
    assert payload["supported_archs"] == ["gfx1103", "gfx1200"]

    # Explicit --arch passed by caller should not be duplicated.
    captured: list[list[str]] = []
    monkeypatch.setattr(check_780m, "main", lambda argv: (captured.append(list(argv)) or 0))
    assert check_9060xt.main(["--arch", "gfx1103", "--allow-cpu"]) == 0
    assert captured == [["--arch", "gfx1103", "--allow-cpu"]]


def test_bench_detect_rocm_device_and_synthetic_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import bench

    # Accepts gfx1103 and gfx1200:sramecc-
    t_780m = _make_fake_torch(
        hip="6.2.41133",
        cuda_available=True,
        devices=[("AMD Radeon 780M", "gfx1103:xnack-", 16 * _GIB)],
    )
    dev_780m, is_rocm_780m, backend_780m = bench._detect_rocm_device(t_780m, 0, allow_cpu=False)
    assert is_rocm_780m is True
    assert dev_780m.spec == "cuda:0"
    assert "gfx1103" in backend_780m

    t_9060 = _make_fake_torch(
        hip="7.2.0",
        cuda_available=True,
        devices=[("AMD Radeon RX 9060 XT", "gfx1200:sramecc-", 16 * _GIB)],
    )
    dev_9060, is_rocm_9060, backend_9060 = bench._detect_rocm_device(
        t_9060, 0, allow_cpu=False, expected_arch="gfx1200"
    )
    assert is_rocm_9060 is True
    assert dev_9060.spec == "cuda:0"
    assert "gfx1200" in backend_9060

    # Mismatched expected_arch raises RuntimeError
    with pytest.raises(RuntimeError, match="expected one of"):
        bench._detect_rocm_device(t_780m, 0, allow_cpu=False, expected_arch="gfx1200")

    # Rejects NVIDIA CUDA even when allow_cpu=True
    t_cuda = _make_fake_torch(
        hip=None,
        cuda_available=True,
        devices=[("NVIDIA RTX 4090", "sm_89", 24 * _GIB)],
    )
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        bench._detect_rocm_device(t_cuda, 0, allow_cpu=True)

    # Rejects unsupported ROCm arch & prefix trap
    t_bad = _make_fake_torch(
        hip="7.2.0",
        cuda_available=True,
        devices=[("AMD Radeon RX 6800", "gfx1030", 16 * _GIB)],
    )
    with pytest.raises(RuntimeError, match="gcnArchName"):
        bench._detect_rocm_device(t_bad, 0, allow_cpu=False)

    # Rejects out-of-range device_index
    with pytest.raises(RuntimeError, match="out of range"):
        bench._detect_rocm_device(t_9060, 2, allow_cpu=False)

    # Allows CPU only when allow_cpu=True and no NVIDIA CUDA
    t_cpu = _make_fake_torch(hip=None, cuda_available=False)
    dev_cpu, is_rocm_cpu, backend_cpu = bench._detect_rocm_device(t_cpu, 0, allow_cpu=True)
    assert is_rocm_cpu is False
    assert dev_cpu.spec == "cpu"
    assert backend_cpu == "pytorch-cpu-sdpa"

    # End-to-end synthetic CLI with JSON output
    out_json = tmp_path / "bench_report.json"
    rc = bench.main(
        [
            "--synthetic",
            "--num-samples",
            "2",
            "--haystack-lines",
            "16",
            "--max-new-tokens",
            "2",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "gfx1200" in stdout
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["target_arch"] == "gfx1103"
    assert payload["supported_archs"] == ["gfx1103", "gfx1200"]
    assert "detected_arch" in payload
    mad_row = next(r for r in payload["results"] if r["mode"] == "mad")
    assert mad_row["kv_cache_reduction_pct"] > 0.0
    assert mad_row["niah_recall_accuracy"] == 100.0

    # Invalid --modes exits with code 2
    with pytest.raises(SystemExit) as exc_info:
        bench.main(["--synthetic", "--modes", "foo"])
    assert exc_info.value.code == 2


def test_train_lora_detect_rocm_and_profile_autotuning() -> None:
    from scripts import train_lora

    # Backwards-compatible alias preserved
    assert train_lora.detect_rocm_780m is train_lora.detect_rocm_device

    # 1. AMD Radeon 780M (gfx1103) UMA
    t_780m = _make_fake_torch(
        hip="6.2.41133",
        cuda_available=True,
        devices=[("AMD Radeon 780M", "gfx1103:xnack-", 16 * _GIB)],
    )
    dev_780m = train_lora.detect_rocm_device(t_780m, device_index=0, allow_cpu=False)
    assert dev_780m.is_rocm is True
    assert dev_780m.matched_arch == "gfx1103"
    assert dev_780m.profile_name == "gfx1103"

    parser = train_lora.build_arg_parser()
    cfg_780m = train_lora.resolve_effective_config(parser.parse_args([]), device_info=dev_780m)
    assert cfg_780m["hardware_profile"] == "gfx1103"
    assert cfg_780m["batch_size"] == 1
    assert cfg_780m["grad_accum"] == 16
    assert cfg_780m["max_seq_length"] == 1024
    assert cfg_780m["dataloader_pin_memory"] is False
    assert cfg_780m["dataloader_num_workers"] == 0
    assert cfg_780m["output_dir"] == "outputs/lora_780m"
    assert cfg_780m["vram_advisory"] is None

    # 2. AMD Radeon RX 9060 XT 8 GB GDDR6 (< 10.0 GiB)
    t_9060_8gb = _make_fake_torch(
        hip="7.0.2",
        cuda_available=True,
        devices=[("AMD Radeon RX 9060 XT", "gfx1200:sramecc-", 8 * _GIB)],
    )
    dev_8gb = train_lora.detect_rocm_device(t_9060_8gb, device_index=0, allow_cpu=False)
    assert dev_8gb.matched_arch == "gfx1200"
    assert dev_8gb.vram_gb == 8.0
    assert dev_8gb.profile_name == "gfx1200_8gb"

    cfg_8gb = train_lora.resolve_effective_config(parser.parse_args([]), device_info=dev_8gb)
    assert cfg_8gb["hardware_profile"] == "gfx1200_8gb"
    assert cfg_8gb["batch_size"] == 1
    assert cfg_8gb["grad_accum"] == 16
    assert cfg_8gb["max_seq_length"] == 1024
    assert cfg_8gb["dataloader_pin_memory"] is True
    assert cfg_8gb["dataloader_num_workers"] == 2
    assert cfg_8gb["output_dir"] == "outputs/lora_9060xt"
    assert cfg_8gb["vram_advisory"] is not None

    # 3. AMD Radeon RX 9060 XT 16 GB GDDR6 (>= 10.0 GiB)
    t_9060_16gb = _make_fake_torch(
        hip="7.2.0",
        cuda_available=True,
        devices=[("AMD Radeon RX 9060 XT", "gfx1200:sramecc-", 16 * _GIB)],
    )
    dev_16gb = train_lora.detect_rocm_device(t_9060_16gb, device_index=0, allow_cpu=False)
    assert dev_16gb.matched_arch == "gfx1200"
    assert dev_16gb.vram_gb == 16.0
    assert dev_16gb.profile_name == "gfx1200_16gb"

    cfg_16gb = train_lora.resolve_effective_config(parser.parse_args([]), device_info=dev_16gb)
    assert cfg_16gb["hardware_profile"] == "gfx1200_16gb"
    assert cfg_16gb["batch_size"] == 2
    assert cfg_16gb["grad_accum"] == 8
    assert cfg_16gb["max_seq_length"] == 2048
    assert cfg_16gb["dataloader_pin_memory"] is True
    assert cfg_16gb["dataloader_num_workers"] == 2
    assert cfg_16gb["output_dir"] == "outputs/lora_9060xt"
    assert cfg_16gb["vram_advisory"] is None

    # 4. Precedence: explicit CLI flags > --smoke-test > hardware profile
    cfg_override = train_lora.resolve_effective_config(
        parser.parse_args(
            [
                "--batch-size",
                "4",
                "--grad-accum",
                "2",
                "--max-seq-length",
                "1536",
                "--no-dataloader-pin-memory",
                "--dataloader-num-workers",
                "4",
            ]
        ),
        device_info=dev_16gb,
    )
    assert cfg_override["batch_size"] == 4
    assert cfg_override["grad_accum"] == 2
    assert cfg_override["max_seq_length"] == 1536
    assert cfg_override["dataloader_pin_memory"] is False
    assert cfg_override["dataloader_num_workers"] == 4

    cfg_smoke = train_lora.resolve_effective_config(
        parser.parse_args(["--smoke-test"]),
        device_info=dev_16gb,
    )
    assert cfg_smoke["model_id"] == train_lora.SMOKE_TEST_MODEL_ID
    assert cfg_smoke["batch_size"] == 2  # preserved from 16 GB profile
    assert cfg_smoke["grad_accum"] == 4  # smoke-test override
    assert cfg_smoke["max_seq_length"] == 512  # smoke-test override
    assert cfg_smoke["dataloader_num_workers"] == 0  # smoke-test override

    # 5. CPU execution forces dataloader_pin_memory=False & num_workers=0
    cpu_dev = train_lora.DeviceInfo(
        device_str="cpu",
        is_rocm=False,
        hip_version=None,
        device_name="CPU",
        gcn_arch=None,
    )
    cfg_cpu = train_lora.resolve_effective_config(
        parser.parse_args(["--profile", "gfx1200-16gb"]),
        device_info=cpu_dev,
    )
    assert cfg_cpu["dataloader_pin_memory"] is False
    assert cfg_cpu["dataloader_num_workers"] == 0

    # 6. NVIDIA CUDA MUST raise RuntimeError even with allow_cpu=True
    t_cuda = _make_fake_torch(
        hip=None,
        cuda_available=True,
        devices=[("NVIDIA RTX 4090", "sm_89", 24 * _GIB)],
    )
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        train_lora.detect_rocm_device(t_cuda, device_index=0, allow_cpu=True)

    # 7. Unsupported ROCm arch & arch mismatch rejected
    t_rx9070 = _make_fake_torch(
        hip="7.2.0",
        cuda_available=True,
        devices=[("AMD Radeon RX 9070", "gfx1201", 16 * _GIB)],
    )
    with pytest.raises(RuntimeError, match="does not match required target"):
        train_lora.detect_rocm_device(t_rx9070, device_index=0, allow_cpu=False)

    with pytest.raises(RuntimeError, match="does not match required target"):
        train_lora.detect_rocm_device(t_780m, device_index=0, allow_cpu=False, expected_arch="gfx1200")


def test_train_lora_dry_run_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import train_lora

    monkeypatch.setitem(sys.modules, "torch", None)

    assert train_lora.main(["--dry-run"]) == 0
    cfg_default = json.loads(capsys.readouterr().out)
    assert cfg_default["target_arch"] == "gfx1103"
    assert cfg_default["supported_archs"] == ["gfx1103", "gfx1200"]
    assert cfg_default["hardware_profile"] == "gfx1103"
    assert cfg_default["attn_implementation"] == "sdpa"
    assert cfg_default["batch_size"] == 1
    assert cfg_default["dataloader_pin_memory"] is False

    assert train_lora.main(["--dry-run", "--profile", "gfx1200-8gb"]) == 0
    cfg_8gb = json.loads(capsys.readouterr().out)
    assert cfg_8gb["hardware_profile"] == "gfx1200_8gb"
    assert cfg_8gb["batch_size"] == 1
    assert cfg_8gb["grad_accum"] == 16
    assert cfg_8gb["max_seq_length"] == 1024
    assert cfg_8gb["dataloader_pin_memory"] is True
    assert cfg_8gb["vram_advisory"] is not None

    assert train_lora.main(["--dry-run", "--profile", "gfx1200-16gb"]) == 0
    cfg_16gb = json.loads(capsys.readouterr().out)
    assert cfg_16gb["hardware_profile"] == "gfx1200_16gb"
    assert cfg_16gb["batch_size"] == 2
    assert cfg_16gb["grad_accum"] == 8
    assert cfg_16gb["max_seq_length"] == 2048
    assert cfg_16gb["dataloader_pin_memory"] is True
    assert cfg_16gb["output_dir"] == "outputs/lora_9060xt"

    assert (
        train_lora.main(
            [
                "--dry-run",
                "--profile",
                "gfx1200-16gb",
                "--batch-size",
                "4",
                "--max-seq-length",
                "1536",
            ]
        )
        == 0
    )
    cfg_override = json.loads(capsys.readouterr().out)
    assert cfg_override["batch_size"] == 4
    assert cfg_override["max_seq_length"] == 1536

    with pytest.raises(SystemExit) as exc_info:
        train_lora.main(["--dry-run", "--profile", "invalid_profile"])
    assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# M1 Iteration 2 Regression Tests (Challenger 1 & 2 Hardening)
# ---------------------------------------------------------------------------


def _install_fake_torch_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hip: object,
    cuda_available: bool,
    devices: list[tuple[str, str, object]] | None = None,
) -> tuple[object, list[str]]:
    """Install a recording fake ``torch`` + ``torch.nn`` + ``torch.nn.functional`` stack."""
    import contextlib
    import types

    dev_list = list(devices or [])
    cuda_calls: list[str] = []

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

        def view(self, *shape: int) -> _FakeTensor:
            return _FakeTensor(tuple(shape))

        def transpose(self, _d0: int, _d1: int) -> _FakeTensor:
            return _FakeTensor(self.shape)

        def contiguous(self) -> _FakeTensor:
            return self

        def argmax(self, dim: int = -1) -> _FakeTensor:
            return _FakeTensor(self.shape[:-1] if len(self.shape) > 1 else (1,))

        def __getitem__(self, _idx: object) -> _FakeTensor:
            if len(self.shape) == 3:
                return _FakeTensor((self.shape[0], 1, self.shape[2]))
            return self

        def __add__(self, _other: object) -> _FakeTensor:
            return self

    class _FakeModule:
        def __init__(self) -> None:
            pass

        def to(self, **_kwargs: object) -> _FakeModule:
            return self

        def eval(self) -> _FakeModule:
            return self

        def __call__(self, *args: object, **kwargs: object) -> object:
            return self.forward(*args, **kwargs)  # type: ignore[attr-defined]

    class _FakeEmbedding(_FakeModule):
        def __init__(self, _vocab: int, dim: int) -> None:
            super().__init__()
            self._dim = dim

        def forward(self, ids: _FakeTensor) -> _FakeTensor:
            bsz, seq_len = ids.shape[0], ids.shape[1]
            return _FakeTensor((bsz, seq_len, self._dim))

    class _FakeLinear(_FakeModule):
        def __init__(self, _in_f: int, out_f: int, bias: bool = True) -> None:
            super().__init__()
            self._out_f = out_f

        def forward(self, x: _FakeTensor) -> _FakeTensor:
            return _FakeTensor((*x.shape[:-1], self._out_f))

    class _FakeModuleList(list):
        pass

    def _is_available() -> bool:
        cuda_calls.append("cuda.is_available")
        return bool(cuda_available)

    def _device_count() -> int:
        cuda_calls.append("cuda.device_count")
        return len(dev_list)

    def _get_device_properties(idx: int) -> SimpleNamespace:
        cuda_calls.append(f"cuda.get_device_properties({idx})")
        name, gcn_arch, total_mem = dev_list[idx]
        return SimpleNamespace(name=name, gcnArchName=gcn_arch, total_memory=total_mem)

    def _mem_get_info(idx: int = 0) -> tuple[int, int]:
        cuda_calls.append(f"cuda.mem_get_info({idx})")
        _, _, total_mem = dev_list[idx]
        if isinstance(total_mem, (int, float)) and not isinstance(total_mem, bool):
            return int(total_mem * 0.9), int(total_mem)
        raise RuntimeError("mem_get_info unavailable")

    def _synchronize(dev: object = None) -> None:
        cuda_calls.append(f"cuda.synchronize({dev})")

    def _tensor(data: object, device: object = None, dtype: object = None) -> _FakeTensor:
        if isinstance(data, list) and data and isinstance(data[0], list):
            return _FakeTensor((len(data), len(data[0])))
        return _FakeTensor((1, 1))

    def _cat(tensors: list[_FakeTensor], dim: int = 0) -> _FakeTensor:
        return tensors[-1]

    torch_mod = types.ModuleType("torch")
    torch_mod.__version__ = "2.6.0"  # type: ignore[attr-defined]
    torch_mod.version = SimpleNamespace(hip=hip)  # type: ignore[attr-defined]
    torch_mod.float32 = "float32"  # type: ignore[attr-defined]
    torch_mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    torch_mod.long = "long"  # type: ignore[attr-defined]
    torch_mod.Tensor = _FakeTensor  # type: ignore[attr-defined]
    torch_mod.device = lambda spec: SimpleNamespace(type=spec.split(":")[0], spec=spec)  # type: ignore[attr-defined]
    torch_mod.manual_seed = lambda _seed: None  # type: ignore[attr-defined]
    torch_mod.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
    torch_mod.tensor = _tensor  # type: ignore[attr-defined]
    torch_mod.randint = lambda _lo, _hi, shape, device=None, dtype=None: _FakeTensor(tuple(shape))  # type: ignore[attr-defined]
    torch_mod.isfinite = lambda _t: SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True))  # type: ignore[attr-defined]
    torch_mod.cat = _cat  # type: ignore[attr-defined]
    torch_mod.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=_is_available,
        device_count=_device_count,
        get_device_properties=_get_device_properties,
        mem_get_info=_mem_get_info,
        synchronize=_synchronize,
    )

    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = _FakeModule  # type: ignore[attr-defined]
    nn_mod.ModuleList = _FakeModuleList  # type: ignore[attr-defined]
    nn_mod.Embedding = _FakeEmbedding  # type: ignore[attr-defined]
    nn_mod.Linear = _FakeLinear  # type: ignore[attr-defined]

    f_mod = types.ModuleType("torch.nn.functional")
    f_mod.scaled_dot_product_attention = lambda q, k, v, is_causal=False: q  # type: ignore[attr-defined]
    nn_mod.functional = f_mod  # type: ignore[attr-defined]
    torch_mod.nn = nn_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", nn_mod)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", f_mod)
    return torch_mod, cuda_calls


@pytest.mark.parametrize("bad_hip", ["", "   ", False, 0])
def test_falsy_hip_version_rejected_across_package_and_scripts(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_hip: object,
) -> None:
    from scripts import bench, check_780m, train_lora

    # 1. With NVIDIA CUDA available: must NEVER treat as ROCm, must reject CUDA.
    torch_cuda, cuda_calls = _install_fake_torch_stack(
        monkeypatch,
        hip=bad_hip,
        cuda_available=True,
        devices=[("NVIDIA RTX 4090", "sm_89", 24 * _GIB)],
    )

    da_info = da.get_rocm_device_info()
    assert da_info["rocm_available"] is False
    assert da_info["hip_version"] is None
    assert da_info["devices"] == []
    assert cuda_calls == []

    check_info = check_780m.inspect_rocm_environment()
    assert check_info["hip_version"] is None
    assert check_info["status"] == "unsupported_nvidia_cuda"
    assert check_info["nvidia_cuda_detected"] is True
    assert check_info["rocm_available"] is False
    assert all("get_device_properties" not in c for c in cuda_calls)

    # check_780m.main --allow-cpu MUST exit 1 when NVIDIA CUDA is present.
    assert check_780m.main(["--allow-cpu", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["rocm"]["nvidia_cuda_detected"] is True
    assert payload["rocm"]["hip_version"] is None

    cuda_calls.clear()
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        bench._detect_rocm_device(torch_cuda, 0, allow_cpu=True)
    assert all("get_device_properties" not in c for c in cuda_calls)

    cuda_calls.clear()
    samples = bench.generate_niah_samples(num_samples=1, haystack_lines=8, seed=1)
    syn_backend, _ = bench._run_synthetic_torch(
        da=da,
        samples=samples,
        modes=["base", "mad"],
        decode_tokens=1,
        max_macros=16,
        experimental_output_fold=False,
        device_index=0,
    )
    assert syn_backend == "pytorch-cpu-sdpa"
    assert cuda_calls == []

    cuda_calls.clear()
    with pytest.raises(RuntimeError, match="NVIDIA CUDA"):
        train_lora.detect_rocm_device(torch_cuda, device_index=0, allow_cpu=True)
    assert all("get_device_properties" not in c for c in cuda_calls)

    cuda_calls.clear()
    assert train_lora.probe_device_for_dry_run() is None
    assert cuda_calls == []

    # 2. CPU-only build (cuda_available=False) with falsy/empty hip: treated as cpu_only, never ROCm.
    torch_cpu, _ = _install_fake_torch_stack(
        monkeypatch,
        hip=bad_hip,
        cuda_available=False,
    )
    cpu_check = check_780m.inspect_rocm_environment()
    assert cpu_check["status"] == "cpu_only"
    assert cpu_check["hip_version"] is None
    assert cpu_check["rocm_available"] is False

    with pytest.raises(RuntimeError, match="required for real model benchmarking"):
        bench._detect_rocm_device(torch_cpu, 0, allow_cpu=False)

    dev_cpu = train_lora.detect_rocm_device(torch_cpu, device_index=0, allow_cpu=True)
    assert dev_cpu.is_rocm is False
    assert dev_cpu.hip_version is None
    assert "ROCm build" not in dev_cpu.device_name


def test_get_rocm_device_info_runtime_error_and_inf_memory_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _props(idx: int) -> SimpleNamespace:
        if idx == 0:
            raise RuntimeError("HIP error: invalid device ordinal")
        return SimpleNamespace(
            name="AMD Radeon RX 9060 XT",
            gcnArchName="gfx1200:sramecc-",
            total_memory=float("inf"),
        )

    fake_torch = SimpleNamespace(
        version=SimpleNamespace(hip="7.2.0"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_properties=_props,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    info = da.get_rocm_device_info()
    assert info["rocm_available"] is True
    assert info["gfx1200_detected"] is True
    assert info["target_arch_detected"] is True
    assert info["detected_arch"] == "gfx1200"
    assert info["detected_device_index"] == 1
    assert len(info["devices"]) == 1
    assert info["devices"][0]["index"] == 1
    assert info["devices"][0]["total_memory_bytes"] is None
    assert info["devices"][0]["total_memory_gb"] is None
    assert info["detected_profile"]["memory_variant"] == "16GB GDDR6"
    assert da.is_target_arch_available("gfx1200") is True

    # is_available() or device_count() raising RuntimeError must not crash.
    def _raise_runtime() -> bool:
        raise RuntimeError("HIP runtime init failure")

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(hip="7.2.0"),
            cuda=SimpleNamespace(is_available=_raise_runtime, device_count=lambda: 1),
        ),
    )
    err_info = da.get_rocm_device_info()
    assert err_info["rocm_available"] is False
    assert err_info["devices"] == []

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(hip="7.2.0"),
            cuda=SimpleNamespace(is_available=lambda: True, device_count=_raise_runtime),
        ),
    )
    err_count_info = da.get_rocm_device_info()
    assert err_count_info["rocm_available"] is True
    assert err_count_info["devices"] == []


@pytest.mark.parametrize("bad_mem", [None, float("inf"), float("-inf"), float("nan"), -1024, True])
def test_total_memory_none_and_invalid_values_in_scripts(
    monkeypatch: pytest.MonkeyPatch,
    bad_mem: object,
) -> None:
    from scripts import check_780m, train_lora

    def _fail_mem_get_info(_idx: int = 0) -> tuple[int, int]:
        raise RuntimeError("mem_get_info unavailable")

    fake_torch = SimpleNamespace(
        __version__="2.6.0+rocm7.2",
        version=SimpleNamespace(hip="7.2.0"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda _idx: SimpleNamespace(
                name="AMD Radeon RX 9060 XT",
                gcnArchName="gfx1200",
                total_memory=bad_mem,
            ),
            mem_get_info=_fail_mem_get_info,
        ),
        device=lambda spec: SimpleNamespace(type=spec.split(":")[0], spec=spec),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    check_info = check_780m.inspect_rocm_environment(expected_arch="gfx1200")
    assert check_info["status"] == "rocm_gfx1200_ok"
    assert check_info["device_memory_total_bytes"] is None
    assert check_info["device_memory_free_bytes"] is None
    assert check_info["vram_note"] is None

    dev_info = train_lora.detect_rocm_device(fake_torch, expected_arch="gfx1200")
    assert dev_info.matched_arch == "gfx1200"
    assert dev_info.total_memory_bytes is None
    assert dev_info.vram_gb is None
    assert dev_info.profile_name == "gfx1200_16gb"


@pytest.mark.parametrize("arch", ["gfx1103", "gfx1200"])
@pytest.mark.parametrize(
    "bad_mem",
    [0, 0.0, -5.0, float("-inf"), float("nan"), float("inf"), True, False, "8.0"],
)
def test_get_arch_profile_uniform_total_memory_gb_validation(
    arch: str,
    bad_mem: object,
) -> None:
    with pytest.raises(ValueError, match="positive finite number or None"):
        da.get_arch_profile(arch, total_memory_gb=bad_mem)  # type: ignore[arg-type]


def test_match_supported_arch_anchored_rejects_ambiguous_and_negations() -> None:
    rejected = (
        "gfx1103,gfx1200",
        "gfx1200,gfx1103",
        "gfx1200;gfx1103",
        "not-gfx1200",
        "not_gfx1200",
        "sm_90 (not gfx1200)",
        "gfx1200_fake",
        "gfx1200\x00evil",
        "gfx1200\u00e9",
        "gfx1200\u00b2",
        "gfx12000",
    )
    for bad in rejected:
        assert da.match_supported_arch(bad) is None, f"Expected None for {bad!r}"

    accepted = (
        ("gfx1103", "gfx1103"),
        ("gfx1200", "gfx1200"),
        ("gfx1200:sramecc+:xnack-", "gfx1200"),
        ("GFX1103", "gfx1103"),
        ("amdgcn-amd-amdhsa--gfx1200", "gfx1200"),
        ("amdgcn-amd-amdhsa--gfx1200:sramecc-", "gfx1200"),
    )
    for raw, expected in accepted:
        assert da.match_supported_arch(raw) == expected

    # Anchored rejection propagates to apply(), get_arch_profile(), is_target_arch_available().
    for bad in ("gfx1200,gfx1103", "sm_90 (not gfx1200)"):
        with pytest.raises(ValueError, match="Unsupported target_arch"):
            da.apply(SimpleNamespace(), target_arch=bad)
        with pytest.raises(ValueError, match="Unsupported target architecture"):
            da.get_arch_profile(bad)
        with pytest.raises(ValueError, match="Unsupported target architecture"):
            da.is_target_arch_available(bad)


def test_vram_threshold_9_996_gib_agreement_across_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import check_780m, train_lora

    mem_9996 = int(9.996 * _GIB)
    fake_9996 = _make_fake_torch(
        hip="7.2.0",
        cuda_available=True,
        devices=[("AMD Radeon RX 9060 XT", "gfx1200:sramecc-", mem_9996)],
    )
    monkeypatch.setitem(sys.modules, "torch", fake_9996)

    da_info = da.get_rocm_device_info()
    check_info = check_780m.inspect_rocm_environment(expected_arch="gfx1200")
    train_dev = train_lora.detect_rocm_device(fake_9996, expected_arch="gfx1200")
    train_prof = train_lora.select_hardware_profile("gfx1200", total_memory_bytes=mem_9996)

    assert da_info["detected_profile"]["memory_variant"] == "8GB GDDR6"
    assert da_info["detected_profile"]["recommended_batch_size"] == 1
    assert "8 GB model" in str(check_info["vram_note"])
    assert train_dev.profile_name == "gfx1200_8gb"
    assert train_prof["profile_name"] == "gfx1200_8gb"

    # At exact 10.0 GiB, all three modules agree on 16 GB GDDR6.
    mem_10 = 10 * _GIB
    fake_10 = _make_fake_torch(
        hip="7.2.0",
        cuda_available=True,
        devices=[("AMD Radeon RX 9060 XT", "gfx1200:sramecc-", mem_10)],
    )
    monkeypatch.setitem(sys.modules, "torch", fake_10)

    assert da.get_rocm_device_info()["detected_profile"]["memory_variant"] == "16GB GDDR6"
    assert "Full discrete GDDR6 VRAM" in str(
        check_780m.inspect_rocm_environment(expected_arch="gfx1200")["vram_note"]
    )
    assert train_lora.detect_rocm_device(fake_10, expected_arch="gfx1200").profile_name == "gfx1200_16gb"


def test_bench_mocked_gfx1200_json_detected_arch_and_apply_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import bench

    _install_fake_torch_stack(
        monkeypatch,
        hip="7.2.0",
        cuda_available=True,
        devices=[("AMD Radeon RX 9060 XT", "gfx1200:sramecc-", 16 * _GIB)],
    )

    recorded_targets: list[str] = []
    orig_apply = da.apply

    def _spy_apply(model: object, *args: object, **kwargs: object) -> object:
        recorded_targets.append(str(kwargs.get("target_arch")))
        return orig_apply(model, *args, **kwargs)

    monkeypatch.setattr(da, "apply", _spy_apply)

    out_json = tmp_path / "bench_gfx1200.json"
    rc = bench.main(
        [
            "--synthetic",
            "--arch",
            "gfx1200",
            "--num-samples",
            "1",
            "--haystack-lines",
            "8",
            "--max-new-tokens",
            "1",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "AMD Radeon RX 9060 XT / gfx1200" in stdout
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["detected_arch"] == "gfx1200"
    assert payload["backend"] == "pytorch-rocm-sdpa (gfx1200:sramecc-)"
    assert payload["target_arch"] == "gfx1103"
    assert payload["supported_archs"] == ["gfx1103", "gfx1200"]
    assert recorded_targets == ["gfx1200", "gfx1200"]


