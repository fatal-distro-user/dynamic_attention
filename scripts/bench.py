#!/usr/bin/env python3
"""Benchmark base vs dynamic_attention on token/KV-cache reduction, latency, and NIAH recall.

Supports two execution modes:
1. Real Hugging Face causal LM on AMD Radeon 780M (``gfx1103``) or AMD Radeon
   RX 9060 XT (``gfx1200``) via PyTorch ROCm + native SDPA
   (``--model microsoft/Phi-3.5-mini-instruct`` or
   ``--model Qwen/Qwen2.5-1.5B-Instruct``).
2. Fast zero-download synthetic / CPU smoke benchmark (``--synthetic`` /
   ``--cpu-smoke``) using a tiny local causal SDPA model + whitespace/regex
   tokenizer with atomic ``<DEF_k>`` / ``<END_DEF_k>`` / ``<SYM_k>`` macro tokens.

Usage:
    # Fast CPU verification (no downloads):
    python3 scripts/bench.py --synthetic

    # Real ROCm benchmark (780M gfx1103 or RX 9060 XT gfx1200):
    python3 scripts/bench.py --model microsoft/Phi-3.5-mini-instruct --modes base,mad,safe
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Ensure repo root is importable when running `python3 scripts/bench.py` directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

EXPECTED_TARGET_ARCH = "gfx1103"
DEFAULT_MODEL_ID = "microsoft/Phi-3.5-mini-instruct"
MACRO_TOKEN_RE = re.compile(r"<(?:DEF|END_DEF|SYM)_\d+>|[A-Za-z0-9_.:/-]+|[^\s]")


@dataclass
class NIAHSample:
    """One needle-in-a-haystack evaluation example."""

    sample_id: str
    needle_code: str
    depth_pct: int
    raw_prompt: str


@dataclass
class ModeMetrics:
    """Aggregated benchmark metrics for one mode (base / mad / safe)."""

    mode: str
    num_samples: int
    avg_prompt_tokens: float
    token_reduction_pct: float
    avg_kv_cache_kb: float
    kv_cache_reduction_pct: float
    avg_prefill_ms: float
    avg_decode_ms: float
    avg_total_ms: float
    speedup_vs_base: float
    niah_recall_accuracy: float
    niah_hits: int



def _transformers_supports_dtype_kwarg() -> bool:
    """``dtype=`` replaced the deprecated ``torch_dtype=`` in transformers >= 4.56."""
    import transformers

    try:
        major, minor = (int(p) for p in transformers.__version__.split(".")[:2])
    except ValueError:
        return True
    return (major, minor) >= (4, 56)


def generate_niah_samples(
    num_samples: int = 8,
    haystack_lines: int = 64,
    seed: int = 42,
) -> list[NIAHSample]:
    """Generate deterministic needle-in-a-haystack prompts with hidden ERROR inside OK lines."""
    rng = random.Random(seed)
    services = ["telemetry-node", "kv-router", "rocm-worker", "ingest-daemon"]
    samples: list[NIAHSample] = []

    for idx in range(num_samples):
        svc = services[idx % len(services)]
        ok_line = (
            f"[2026-12-21T10:00:00Z] SERVICE={svc} STATUS=OK "
            f"heartbeat=healthy queue_depth=0 latency_ms=1.20"
        )
        needle_code = f"ERR_{1000 + rng.randint(0, 8999)}"
        depth_frac = (idx + 1) / (num_samples + 1)
        needle_pos = max(1, min(haystack_lines - 2, int(haystack_lines * depth_frac)))
        needle_line = (
            f"[2026-12-21T10:04:{idx:02d}Z] SERVICE={svc} STATUS=ERROR "
            f"code={needle_code} msg=checksum_mismatch_sector_{idx + 11}"
        )

        lines = [ok_line] * needle_pos + [needle_line] + [ok_line] * (haystack_lines - needle_pos - 1)
        prompt = (
            "System Log Audit (identify the exact ERROR code hidden in the log):\n"
            + "\n".join(lines)
            + "\nQuestion: What is the exact ERROR code reported in the log?\nAnswer:"
        )
        samples.append(
            NIAHSample(
                sample_id=f"niah_{idx:03d}",
                needle_code=needle_code,
                depth_pct=int(round(depth_frac * 100)),
                raw_prompt=prompt,
            )
        )
    return samples


class RegexMacroTokenizer:
    """Lightweight whitespace/regex tokenizer that treats <DEF_k>/<END_DEF_k>/<SYM_k> atomically."""

    def __init__(self, special_tokens: list[str]) -> None:
        self.token_to_id: dict[str, int] = {"<PAD>": 0, "<BOS>": 1, "<EOS>": 2}
        self.id_to_token: list[str] = ["<PAD>", "<BOS>", "<EOS>"]
        for tok in special_tokens:
            self._intern(tok)

    def _intern(self, tok: str) -> int:
        tid = self.token_to_id.get(tok)
        if tid is None:
            tid = len(self.id_to_token)
            self.token_to_id[tok] = tid
            self.id_to_token.append(tok)
        return tid

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode(self, text: str) -> list[int]:
        return [self._intern(tok) for tok in MACRO_TOKEN_RE.findall(text)]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.id_to_token[i] for i in ids if 0 <= i < len(self.id_to_token))


def _estimate_kv_cache_kb(
    seq_len: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype_bytes: int,
) -> float:
    """Compute exact KV-cache footprint (K + V tensors) in KiB for one sequence."""
    total_bytes = 2 * num_layers * num_kv_heads * head_dim * seq_len * dtype_bytes
    return total_bytes / 1024.0


def _extract_arch_from_backend(da: Any, backend: str) -> str | None:
    """Extract canonical supported arch from a backend label like 'pytorch-rocm-sdpa (gfx1200:sramecc-)'."""
    if not isinstance(backend, str):
        return None
    direct = da.match_supported_arch(backend)
    if direct is not None:
        return direct
    match = re.search(r"\(([^()]+)\)\s*$", backend.strip())
    if match:
        return da.match_supported_arch(match.group(1))
    return None


def _detect_rocm_device(
    torch_mod: Any,
    device_index: int,
    allow_cpu: bool,
    expected_arch: str = "auto",
) -> tuple[Any, bool, str]:
    """Validate ROCm gfx1103 (780M) or gfx1200 (RX 9060 XT) device (rejecting non-ROCm CUDA)."""
    import dynamic_attention as da

    supported = tuple(getattr(da, "SUPPORTED_ARCHS", ("gfx1103", "gfx1200")))
    normalized_expected = expected_arch.strip().lower() if isinstance(expected_arch, str) else ""
    if normalized_expected not in ("auto", *supported):
        raise ValueError(
            f"Unsupported expected_arch {expected_arch!r}. "
            f"Expected 'auto' or one of {', '.join(supported)}."
        )
    allowed_archs = supported if normalized_expected == "auto" else (normalized_expected,)

    hip_version = da._get_hip_version(torch_mod)
    if hip_version is None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and cuda_mod.is_available():
            raise RuntimeError(
                "Unsupported NVIDIA CUDA runtime detected (torch.version.hip is None). "
                "dynamic_attention supports AMD Radeon 780M (gfx1103) and RX 9060 XT "
                "(gfx1200) via PyTorch ROCm ONLY."
            )
        if allow_cpu:
            return torch_mod.device("cpu"), False, "pytorch-cpu-sdpa"
        raise RuntimeError(
            "PyTorch ROCm (gfx1103 / gfx1200) is required for real model benchmarking. "
            "Pass --synthetic for CPU smoke verification or --allow-cpu for CPU HF runs."
        )

    if not torch_mod.cuda.is_available():
        if allow_cpu:
            return torch_mod.device("cpu"), False, "pytorch-cpu-sdpa"
        raise RuntimeError(f"PyTorch ROCm {hip_version} found, but no HIP device is available.")

    device_count = int(torch_mod.cuda.device_count())
    if device_index < 0 or device_index >= device_count:
        raise RuntimeError(
            f"Requested HIP device index {device_index} is out of range "
            f"(available HIP devices: {device_count})."
        )

    props = torch_mod.cuda.get_device_properties(device_index)
    gcn_arch = str(getattr(props, "gcnArchName", ""))
    matched = da.match_supported_arch(gcn_arch)
    if matched not in allowed_archs:
        raise RuntimeError(
            f"ROCm device '{getattr(props, 'name', 'unknown')}' has gcnArchName='{gcn_arch}', "
            f"expected one of {allowed_archs}."
        )
    return torch_mod.device(f"cuda:{device_index}"), True, f"pytorch-rocm-sdpa ({gcn_arch})"


def _run_synthetic_torch(
    da: Any,
    samples: list[NIAHSample],
    modes: list[str],
    decode_tokens: int,
    max_macros: int,
    experimental_output_fold: bool,
    device_index: int,
    expected_arch: str = "auto",
) -> tuple[str, list[ModeMetrics]]:
    """Run synthetic benchmark with a tiny local PyTorch SDPA model + KV cache."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    supported = tuple(getattr(da, "SUPPORTED_ARCHS", ("gfx1103", "gfx1200")))
    normalized_expected = expected_arch.strip().lower() if isinstance(expected_arch, str) else "auto"
    allowed_archs = supported if normalized_expected == "auto" else (normalized_expected,)

    hip_version = da._get_hip_version(torch)
    use_rocm = False
    detected_arch: str | None = None
    device = torch.device("cpu")
    backend = "pytorch-cpu-sdpa"
    dtype = torch.float32

    if hip_version is not None and torch.cuda.is_available():
        device_count = int(torch.cuda.device_count())
        if 0 <= device_index < device_count:
            props = torch.cuda.get_device_properties(device_index)
            gcn_arch = str(getattr(props, "gcnArchName", ""))
            matched = da.match_supported_arch(gcn_arch)
            if matched in allowed_archs:
                use_rocm = True
                detected_arch = matched
                device = torch.device(f"cuda:{device_index}")
                backend = f"pytorch-rocm-sdpa ({gcn_arch})"
                dtype = torch.bfloat16

    num_layers = 2
    d_model = 64
    n_heads = 4
    head_dim = d_model // n_heads
    dtype_bytes = 2 if dtype == torch.bfloat16 else 4

    class _TinyConfig:
        def __init__(self) -> None:
            self._attn_implementation = "sdpa"
            self.num_hidden_layers = num_layers
            self.num_key_value_heads = n_heads
            self.num_attention_heads = n_heads
            self.hidden_size = d_model

    class _TinyCausalSDPABlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)

        def forward(
            self,
            x: torch.Tensor,
            past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            bsz, seq_len, _ = x.shape
            q = self.q_proj(x).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=(past_kv is None and seq_len > 1))
            out = self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seq_len, d_model))
            return x + out, (k, v)

    class _TinySDPACausalLM(nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.config = _TinyConfig()
            self.embed_tokens = nn.Embedding(vocab_size, d_model)
            self.layers = nn.ModuleList([_TinyCausalSDPABlock() for _ in range(num_layers)])
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
            x = self.embed_tokens(input_ids)
            next_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
            for idx, layer in enumerate(self.layers):
                past_kv = past_key_values[idx] if past_key_values is not None else None
                x, kv = layer(x, past_kv=past_kv)
                next_kvs.append(kv)
            return self.lm_head(x[:, -1:, :]), next_kvs

    tokenizer = RegexMacroTokenizer(da.get_special_tokens(max_macros=max_macros))
    # Pre-populate vocabulary across all modes so embedding table covers every token.
    prepared: dict[str, list[tuple[NIAHSample, str, list[int]]]] = {}
    for mode in modes:
        mode_items = []
        for sample in samples:
            text = (
                sample.raw_prompt
                if mode == "base"
                else da.compress(sample.raw_prompt, mode=mode, max_macros=max_macros)
            )
            ids = tokenizer.encode(text)
            mode_items.append((sample, text, ids))
        prepared[mode] = mode_items

    torch.manual_seed(42)
    base_vocab = tokenizer.vocab_size
    results: list[ModeMetrics] = []
    base_tokens = 0.0
    base_kv_kb = 0.0
    base_total_ms = 0.0

    def _sync() -> None:
        if use_rocm and da._get_hip_version(torch) is not None:
            torch.cuda.synchronize(device)

    for mode in modes:
        model: Any = _TinySDPACausalLM(base_vocab).to(device=device, dtype=dtype)
        model.eval()
        if mode != "base":
            model = da.apply(
                model,
                mode=mode,
                experimental_output_fold=experimental_output_fold,
                namespace="apply.iloveattention.true",
                target_arch=detected_arch or da.TARGET_ARCH,
            )

        # Warmup once.
        with torch.no_grad():
            warm_ids = torch.tensor([prepared[mode][0][2][:16]], device=device, dtype=torch.long)
            _ = model(warm_ids)
            _sync()

        total_tokens = 0
        total_kv_kb = 0.0
        total_prefill_ms = 0.0
        total_decode_ms = 0.0
        hits = 0

        for sample, text, token_ids in prepared[mode]:
            inp = torch.tensor([token_ids], device=device, dtype=torch.long)
            total_tokens += len(token_ids)
            total_kv_kb += _estimate_kv_cache_kb(
                len(token_ids), num_layers, n_heads, head_dim, dtype_bytes
            )

            with torch.no_grad():
                _sync()
                t0 = time.perf_counter()
                logits, past_kv = model(inp)
                _sync()
                t1 = time.perf_counter()

                next_tok = logits.argmax(dim=-1)
                for _ in range(decode_tokens):
                    logits, past_kv = model(next_tok, past_key_values=past_kv)
                    next_tok = logits.argmax(dim=-1)
                _sync()
                t2 = time.perf_counter()

            total_prefill_ms += (t1 - t0) * 1000.0
            total_decode_ms += (t2 - t1) * 1000.0

            # Synthetic NIAH readout: verify needle survives tokenization + macro folding/decompression.
            restored = text if mode == "base" else da.decompress(text)
            if sample.needle_code in restored and sample.needle_code in tokenizer.decode(token_ids):
                hits += 1

        n = len(samples)
        avg_tokens = total_tokens / n
        avg_kv_kb = total_kv_kb / n
        avg_prefill = total_prefill_ms / n
        avg_decode = total_decode_ms / n
        avg_total = avg_prefill + avg_decode

        if mode == "base" or base_tokens == 0.0:
            base_tokens = avg_tokens
            base_kv_kb = avg_kv_kb
            base_total_ms = avg_total

        results.append(
            ModeMetrics(
                mode=mode,
                num_samples=n,
                avg_prompt_tokens=round(avg_tokens, 2),
                token_reduction_pct=round((1.0 - avg_tokens / base_tokens) * 100.0, 2),
                avg_kv_cache_kb=round(avg_kv_kb, 2),
                kv_cache_reduction_pct=round((1.0 - avg_kv_kb / base_kv_kb) * 100.0, 2),
                avg_prefill_ms=round(avg_prefill, 3),
                avg_decode_ms=round(avg_decode, 3),
                avg_total_ms=round(avg_total, 3),
                speedup_vs_base=round(base_total_ms / max(avg_total, 1e-6), 2),
                niah_recall_accuracy=round((hits / n) * 100.0, 2),
                niah_hits=hits,
            )
        )

    return backend, results


def _run_synthetic_pure_python(
    da: Any,
    samples: list[NIAHSample],
    modes: list[str],
    decode_tokens: int,
    max_macros: int,
    experimental_output_fold: bool,
) -> tuple[str, list[ModeMetrics]]:
    """Pure-Python causal SDPA + KV-cache fallback when PyTorch is not installed."""
    import operator

    num_layers = 2
    n_heads = 2
    head_dim = 4
    dtype_bytes = 2  # Simulate bf16 KV cache sizing.
    scale = 1.0 / math.sqrt(head_dim)
    mul = operator.mul

    class _DummyConfig:
        _attn_implementation = "sdpa"

    class _PurePythonSDPAModel:
        def __init__(self) -> None:
            self.config = _DummyConfig()

        def _embed(self, tid: int) -> tuple[float, ...]:
            # Deterministic lightweight projection into head_dim.
            return tuple(math.sin((tid + 1) * (d + 1) * 0.13) for d in range(head_dim))

        def prefill(self, token_ids: list[int]) -> list[tuple[float, ...]]:
            kv_cache: list[tuple[float, ...]] = []
            for tid in token_ids:
                vec = self._embed(tid)
                kv_cache.append(vec)
                # Causal dot-product attention step over cached prefix.
                scores = [sum(map(mul, vec, k)) * scale for k in kv_cache]
                max_s = max(scores)
                exps = [math.exp(s - max_s) for s in scores]
                denom = sum(exps) or 1.0
                _ = [e / denom for e in exps]
            return kv_cache

        def decode_step(self, kv_cache: list[tuple[float, ...]], token_id: int) -> None:
            vec = self._embed(token_id)
            kv_cache.append(vec)
            scores = [sum(map(mul, vec, k)) * scale for k in kv_cache]
            max_s = max(scores)
            exps = [math.exp(s - max_s) for s in scores]
            denom = sum(exps) or 1.0
            _ = [e / denom for e in exps]

    tokenizer = RegexMacroTokenizer(da.get_special_tokens(max_macros=max_macros))
    results: list[ModeMetrics] = []
    base_tokens = 0.0
    base_kv_kb = 0.0
    base_total_ms = 0.0

    for mode in modes:
        model: Any = _PurePythonSDPAModel()
        if mode != "base":
            model = da.apply(
                model,
                mode=mode,
                experimental_output_fold=experimental_output_fold,
                namespace="apply.iloveattention.true",
            )

        total_tokens = 0
        total_kv_kb = 0.0
        total_prefill_ms = 0.0
        total_decode_ms = 0.0
        hits = 0

        for sample in samples:
            text = (
                sample.raw_prompt
                if mode == "base"
                else da.compress(sample.raw_prompt, mode=mode, max_macros=max_macros)
            )
            token_ids = tokenizer.encode(text)
            total_tokens += len(token_ids)
            total_kv_kb += _estimate_kv_cache_kb(
                len(token_ids), num_layers, n_heads, head_dim, dtype_bytes
            )

            t0 = time.perf_counter()
            kv_cache = model.prefill(token_ids)
            t1 = time.perf_counter()
            for step in range(decode_tokens):
                model.decode_step(kv_cache, (token_ids[-1] + step) % 1024)
            t2 = time.perf_counter()

            total_prefill_ms += (t1 - t0) * 1000.0
            total_decode_ms += (t2 - t1) * 1000.0

            restored = text if mode == "base" else da.decompress(text)
            if sample.needle_code in restored and sample.needle_code in tokenizer.decode(token_ids):
                hits += 1

        n = len(samples)
        avg_tokens = total_tokens / n
        avg_kv_kb = total_kv_kb / n
        avg_prefill = total_prefill_ms / n
        avg_decode = total_decode_ms / n
        avg_total = avg_prefill + avg_decode

        if mode == "base" or base_tokens == 0.0:
            base_tokens = avg_tokens
            base_kv_kb = avg_kv_kb
            base_total_ms = avg_total

        results.append(
            ModeMetrics(
                mode=mode,
                num_samples=n,
                avg_prompt_tokens=round(avg_tokens, 2),
                token_reduction_pct=round((1.0 - avg_tokens / base_tokens) * 100.0, 2),
                avg_kv_cache_kb=round(avg_kv_kb, 2),
                kv_cache_reduction_pct=round((1.0 - avg_kv_kb / base_kv_kb) * 100.0, 2),
                avg_prefill_ms=round(avg_prefill, 3),
                avg_decode_ms=round(avg_decode, 3),
                avg_total_ms=round(avg_total, 3),
                speedup_vs_base=round(base_total_ms / max(avg_total, 1e-6), 2),
                niah_recall_accuracy=round((hits / n) * 100.0, 2),
                niah_hits=hits,
            )
        )

    return "pure-python-sdpa-fallback (torch not installed)", results


def _run_hf_model_benchmark(
    da: Any,
    model_id: str,
    adapter_path: str | None,
    samples: list[NIAHSample],
    modes: list[str],
    max_new_tokens: int,
    max_macros: int,
    experimental_output_fold: bool,
    precision: str,
    device_index: int,
    allow_cpu: bool,
    trust_remote_code: bool,
    expected_arch: str = "auto",
) -> tuple[str, list[ModeMetrics]]:
    """Run real Hugging Face causal LM benchmark on AMD ROCm (780M gfx1103 / RX 9060 XT gfx1200) + SDPA."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, is_rocm, backend = _detect_rocm_device(
        torch,
        device_index,
        allow_cpu,
        expected_arch=expected_arch,
    )
    detected_arch = _extract_arch_from_backend(da, backend)
    effective_precision = "fp32" if (not is_rocm and precision == "fp16") else precision
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[effective_precision]
    dtype_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4

    tokenizer_src = adapter_path or model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, trust_remote_code=trust_remote_code)
    special_tokens = da.get_special_tokens(max_macros=max_macros)
    tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype_kwarg = "dtype" if _transformers_supports_dtype_kwarg() else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        **{dtype_kwarg: dtype},
    )
    model.resize_token_embeddings(len(tokenizer))

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    model = model.to(device)
    model.eval()

    cfg = model.config
    num_layers = int(getattr(cfg, "num_hidden_layers", 32))
    num_heads = int(getattr(cfg, "num_attention_heads", 32))
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    hidden_size = int(getattr(cfg, "hidden_size", 3072))
    head_dim = int(getattr(cfg, "head_dim", hidden_size // max(num_heads, 1)))

    def _sync() -> None:
        if is_rocm and da._get_hip_version(torch) is not None:
            torch.cuda.synchronize(device)

    results: list[ModeMetrics] = []
    base_tokens = 0.0
    base_kv_kb = 0.0
    base_total_ms = 0.0

    for mode in modes:
        if mode != "base":
            da.apply(
                model,
                mode=mode,
                experimental_output_fold=experimental_output_fold,
                namespace="apply.iloveattention.true",
                target_arch=detected_arch or da.TARGET_ARCH,
            )

        total_tokens = 0
        total_kv_kb = 0.0
        total_prefill_ms = 0.0
        total_decode_ms = 0.0
        hits = 0

        for sample in samples:
            prompt_text = (
                sample.raw_prompt
                if mode == "base"
                else da.compress(sample.raw_prompt, mode=mode, max_macros=max_macros)
            )
            enc = tokenizer(prompt_text, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            seq_len = int(input_ids.shape[1])
            total_tokens += seq_len
            total_kv_kb += _estimate_kv_cache_kb(
                seq_len, num_layers, num_kv_heads, head_dim, dtype_bytes
            )

            generated_ids: list[int] = []
            with torch.no_grad():
                _sync()
                t0 = time.perf_counter()
                out = model(input_ids=input_ids, use_cache=True)
                _sync()
                t1 = time.perf_counter()

                past_kv = out.past_key_values
                next_token = out.logits[:, -1:, :].argmax(dim=-1)
                generated_ids.append(int(next_token.item()))

                for _ in range(max(0, max_new_tokens - 1)):
                    if tokenizer.eos_token_id is not None and generated_ids[-1] == tokenizer.eos_token_id:
                        break
                    step_out = model(input_ids=next_token, past_key_values=past_kv, use_cache=True)
                    past_kv = step_out.past_key_values
                    next_token = step_out.logits[:, -1:, :].argmax(dim=-1)
                    generated_ids.append(int(next_token.item()))
                _sync()
                t2 = time.perf_counter()

            total_prefill_ms += (t1 - t0) * 1000.0
            total_decode_ms += (t2 - t1) * 1000.0

            decoded = tokenizer.decode(generated_ids, skip_special_tokens=False)
            if mode != "base":
                decoded = da.decompress(decoded)
            if sample.needle_code in decoded:
                hits += 1

        n = len(samples)
        avg_tokens = total_tokens / n
        avg_kv_kb = total_kv_kb / n
        avg_prefill = total_prefill_ms / n
        avg_decode = total_decode_ms / n
        avg_total = avg_prefill + avg_decode

        if mode == "base" or base_tokens == 0.0:
            base_tokens = avg_tokens
            base_kv_kb = avg_kv_kb
            base_total_ms = avg_total

        results.append(
            ModeMetrics(
                mode=mode,
                num_samples=n,
                avg_prompt_tokens=round(avg_tokens, 2),
                token_reduction_pct=round((1.0 - avg_tokens / base_tokens) * 100.0, 2),
                avg_kv_cache_kb=round(avg_kv_kb, 2),
                kv_cache_reduction_pct=round((1.0 - avg_kv_kb / base_kv_kb) * 100.0, 2),
                avg_prefill_ms=round(avg_prefill, 3),
                avg_decode_ms=round(avg_decode, 3),
                avg_total_ms=round(avg_total, 3),
                speedup_vs_base=round(base_total_ms / max(avg_total, 1e-6), 2),
                niah_recall_accuracy=round((hits / n) * 100.0, 2),
                niah_hits=hits,
            )
        )

    return backend, results


def format_comparison_table(rows: list[ModeMetrics]) -> str:
    """Format benchmark results into a crisp Markdown/ASCII comparison table."""
    headers = [
        "Mode",
        "Prompt Toks",
        "KV Red. (%)",
        "KV Cache (KiB)",
        "Prefill (ms)",
        "Decode (ms)",
        "Total (ms)",
        "Speedup",
        "NIAH Recall",
    ]
    data_rows = [
        [
            r.mode,
            f"{r.avg_prompt_tokens:.1f}",
            f"{r.kv_cache_reduction_pct:+.1f}%",
            f"{r.avg_kv_cache_kb:.1f}",
            f"{r.avg_prefill_ms:.2f}",
            f"{r.avg_decode_ms:.2f}",
            f"{r.avg_total_ms:.2f}",
            f"{r.speedup_vs_base:.2f}x",
            f"{r.niah_recall_accuracy:.1f}% ({r.niah_hits}/{r.num_samples})",
        ]
        for r in rows
    ]

    widths = [
        max(len(headers[i]), max((len(row[i]) for row in data_rows), default=0))
        for i in range(len(headers))
    ]
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    lines = [
        "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |",
        sep,
    ]
    for row in data_rows:
        lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(row))) + " |")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark base vs dynamic_attention (mad / safe) on token/KV-cache reduction, "
            "prefill+decode latency, and needle-in-a-haystack recall for AMD Radeon 780M "
            "(gfx1103) and AMD Radeon RX 9060 XT (gfx1200) via PyTorch ROCm + native SDPA."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=(
            "Hugging Face model ID for real ROCm (780M gfx1103 / RX 9060 XT gfx1200) "
            "benchmarking (ignored with --synthetic)."
        ),
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional PEFT LoRA adapter directory produced by scripts/train_lora.py.",
    )
    parser.add_argument(
        "--synthetic",
        "--cpu-smoke",
        action="store_true",
        dest="synthetic",
        help=(
            "Run fast zero-download synthetic SDPA benchmark on CPU "
            "(or AMD Radeon 780M / RX 9060 XT ROCm GPU if present)."
        ),
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="base,mad,safe",
        help="Comma-separated benchmark modes to compare (subset of: base, mad, safe).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Number of needle-in-a-haystack benchmark prompts.",
    )
    parser.add_argument(
        "--haystack-lines",
        type=int,
        default=64,
        help="Number of log lines per needle-in-a-haystack prompt.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=16,
        help="Number of decode steps to time per prompt.",
    )
    parser.add_argument(
        "--max-macros",
        type=int,
        default=64,
        help="Maximum 0-indexed macro slots for dynamic_attention compression.",
    )
    parser.add_argument(
        "--experimental-output-fold",
        action="store_true",
        help="Pass experimental_output_fold=True to da.apply().",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
        help="Model precision for real Hugging Face model runs.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["auto", "gfx1103", "gfx1200"],
        default="auto",
        help="Required AMD ROCm target architecture ('auto' accepts gfx1103 or gfx1200).",
    )
    parser.add_argument("--device-index", type=int, default=0, help="ROCm HIP device index.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for NIAH generator.")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help=(
            "Allow CPU execution for real Hugging Face models when ROCm "
            "gfx1103/gfx1200 is absent (NVIDIA CUDA is always rejected)."
        ),
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading Hugging Face models.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write full JSON benchmark report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    valid_modes = {"base", "mad", "safe"}
    invalid = [m for m in modes if m not in valid_modes]
    if invalid or not modes:
        parser.error(f"Invalid --modes {args.modes!r}; allowed values: base, mad, safe.")

    import dynamic_attention as da

    if getattr(da, "TARGET_ARCH", None) != EXPECTED_TARGET_ARCH:
        raise RuntimeError(
            f"dynamic_attention.TARGET_ARCH={getattr(da, 'TARGET_ARCH', None)!r}, "
            f"expected {EXPECTED_TARGET_ARCH!r}."
        )
    supported_archs = tuple(getattr(da, "SUPPORTED_ARCHS", ("gfx1103", "gfx1200")))

    samples = generate_niah_samples(
        num_samples=args.num_samples,
        haystack_lines=args.haystack_lines,
        seed=args.seed,
    )

    if args.synthetic:
        try:
            import torch  # noqa: F401

            backend, results = _run_synthetic_torch(
                da=da,
                samples=samples,
                modes=modes,
                decode_tokens=args.max_new_tokens,
                max_macros=args.max_macros,
                experimental_output_fold=args.experimental_output_fold,
                device_index=args.device_index,
                expected_arch=args.arch,
            )
        except ImportError:
            backend, results = _run_synthetic_pure_python(
                da=da,
                samples=samples,
                modes=modes,
                decode_tokens=args.max_new_tokens,
                max_macros=args.max_macros,
                experimental_output_fold=args.experimental_output_fold,
            )
        model_label = "synthetic-tiny-sdpa"
    else:
        backend, results = _run_hf_model_benchmark(
            da=da,
            model_id=args.model,
            adapter_path=args.adapter_path,
            samples=samples,
            modes=modes,
            max_new_tokens=args.max_new_tokens,
            max_macros=args.max_macros,
            experimental_output_fold=args.experimental_output_fold,
            precision=args.precision,
            device_index=args.device_index,
            allow_cpu=args.allow_cpu,
            trust_remote_code=args.trust_remote_code,
            expected_arch=args.arch,
        )
        model_label = args.model

    detected_arch = _extract_arch_from_backend(da, backend)
    if detected_arch == "gfx1200":
        banner_gpu = "AMD Radeon RX 9060 XT / gfx1200"
    elif detected_arch == "gfx1103":
        banner_gpu = "AMD Radeon 780M / gfx1103"
    else:
        banner_gpu = "AMD ROCm 780M gfx1103 / RX 9060 XT gfx1200"

    print("=" * 88)
    print(f"dynamic_attention Benchmark ({banner_gpu} | Native SDPA)")
    print("=" * 88)
    print(
        f"Model: {model_label} | Backend: {backend} | "
        f"Samples: {args.num_samples} (haystack_lines={args.haystack_lines}, decode={args.max_new_tokens})"
    )
    print()
    print(format_comparison_table(results))
    print("=" * 88)

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "target_arch": da.TARGET_ARCH,
            "supported_archs": list(supported_archs),
            "detected_arch": detected_arch,
            "model": model_label,
            "adapter_path": args.adapter_path,
            "synthetic": bool(args.synthetic),
            "backend": backend,
            "num_samples": args.num_samples,
            "haystack_lines": args.haystack_lines,
            "max_new_tokens": args.max_new_tokens,
            "max_macros": args.max_macros,
            "results": [asdict(r) for r in results],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[saved] JSON report written to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
