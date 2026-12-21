"""Comprehensive test suite for dynamic_attention core package."""

from __future__ import annotations

import inspect
import time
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
