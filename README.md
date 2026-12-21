# `dynamic_attention`

Macro-based sequence and KV-cache compression (D-MAC / LZA style) built specifically for **AMD Radeon 780M (`gfx1103`)** using **PyTorch ROCm** and **native PyTorch SDPA**.

## Architecture Overview

`dynamic_attention` reduces effective sequence length and KV-cache memory pressure by folding repeated spans into compact 0-indexed macro tokens (`k = 0..max_macros-1`, default `64`):

- **Definition**: the first occurrence of a repeated span is wrapped in `<DEF_k>...<END_DEF_k>`.
- **Reference**: subsequent occurrences (including repeated context, logs, code templates, and reasoning spans) are replaced with `<SYM_k>`.
- **Break-even economics**: the deterministic LZW/BPE-style compressor (`dynamic_attention.compressor`) only introduces a macro when `pattern_length * repeat_count` strictly saves characters/tokens after accounting for `<DEF_k>`, `<END_DEF_k>`, and `<SYM_k>` overhead.
- **Exact lossless round-trip**: `decompress(compress(text)) == text` across standard text, unicode, repeated lines, interleaved patterns, and literal angle-bracket edge cases.

### Compression Modes

- **`mode="mad"`** (default — *Macro-Adaptive Dictionary*): prioritizes higher sequence and KV-cache compression using break-even thresholds.
- **`mode="safe"`**: uses stricter minimum pattern length and repeat-count thresholds for conservative folding.

### Streaming Output Folding (`experimental_output_fold=True`)

When `experimental_output_fold=True` is passed to `da.apply(...)`, the patched model attaches streaming decompression support (`decompress_stream`) that:

1. Incrementally resolves `<DEF_k>...<END_DEF_k>` and `<SYM_k>` into clean human-readable text across arbitrary chunk boundaries (including splits mid-tag).
2. Explicitly clears and drops the temporary macro dictionary at end-of-stream (EOS) so per-generation state is not leaked across requests.

### Phase 2 Visual Stub

`dynamic_attention.visual` provides the minimal Phase 2 interface stub for future image/video patch and gradient delta encoding (not yet implemented in v1).

## Strict v1 Hardware & Runtime Scope

`dynamic_attention` v1 (`TARGET_ARCH = "gfx1103"`) targets **AMD Radeon 780M (`gfx1103`)** via **PyTorch ROCm + native `sdpa` (`attn_implementation="sdpa"`) ONLY**.

Explicitly out of scope in v1:

- No NVIDIA CUDA dependencies or CUDA fallbacks (HIP device checks are strictly gated on `torch.version.hip is not None` and `gfx1103` `gcnArchName`).
- No Intel XPU support.
- No `flash_attn` dependency or fallback.
- No kernel-stacking or wrapping on top of other attention kernels.
- No Google Colab setup or workflows.

## Installation

Install the pure-Python core package:

```bash
pip install -e .
```

For AMD Radeon 780M (`gfx1103`) training and benchmarking, install **PyTorch ROCm** from the official PyTorch ROCm wheel index, then install the optional extras:

```bash
# 1. Install PyTorch ROCm (example for ROCm 6.2; match your host ROCm version)
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2

# 2. Install dynamic_attention with ROCm/training/dev extras
pip install -e ".[rocm,dev]"
```

## Quick API Example

```python
import dynamic_attention as da

# Verify v1 target architecture
assert da.TARGET_ARCH == "gfx1103"

# Attach dynamic_attention (native SDPA, no kernel-stacking)
model = da.apply(
    model,
    mode="mad",
    experimental_output_fold=False,
    namespace="apply.iloveattention.true",
)
```

Direct compressor and streaming usage:

```python
import dynamic_attention as da

compressed = da.compress(text, mode="mad", max_macros=64)
restored = da.decompress(compressed)
assert restored == text

# Streaming decompression (handles arbitrary chunk boundaries and drops dict at EOS)
streamed = "".join(da.decompress_stream(chunks))

# Special macro tokens for tokenizer registration
special_tokens = da.get_special_tokens(max_macros=64)
```

## One-Line Radeon 780M Verification

Run the self-contained smoke check locally on your Radeon 780M machine (no model downloads required):

```bash
python scripts/check_780m.py
```

This verifies `TARGET_ARCH == "gfx1103"`, PyTorch ROCm (`torch.version.hip`) and `gfx1103` device detection, HIP/UMA + host memory reporting, and a native `scaled_dot_product_attention` forward pass with `da.apply(...)` plus `compress`/`decompress`/`experimental_output_fold`.

For CPU-only CI or development hosts without a Radeon 780M GPU:

```bash
python scripts/check_780m.py --allow-cpu
```

## Dataset: `hiimreaLLYBOREDllm/iloveattention-macros-v1`

The dataset consists of 5,000 synthetic JSONL examples balanced evenly across three macro-compression tasks:

1. **`macro_dereferencing`**: expanding specific `<SYM_k>` definitions, counting occurrences, and answering factual questions over compressed context.
2. **`needle_in_haystack`**: locating a unique `ERROR` entry (code, component, timestamp, message) embedded at varying depths inside compressed repeated `OK` status logs.
3. **`interleaved_multi_pattern`**: tracking state across multiple interleaved repeating log/code patterns (`<DEF_0>`, `<DEF_1>`, `<DEF_2>`, ...).

Generate the dataset locally and verify lossless decompression on every row:

```bash
# Full 5,000-example dataset
python scripts/build_text_dataset.py \
  --num-examples 5000 \
  --output data/iloveattention_macros_v1.jsonl \
  --verify

# Fast 50-example CPU smoke generation
python scripts/build_text_dataset.py \
  --num-examples 50 \
  --output data/smoke_50.jsonl \
  --verify
```

## LoRA Fine-Tuning on Radeon 780M (`scripts/train_lora.py`)

`scripts/train_lora.py` uses `transformers` + `peft` tuned for low-VRAM / UMA AMD Radeon 780M (`gfx1103`) with native SDPA (`attn_implementation="sdpa"`), gradient checkpointing, small micro-batch size with gradient accumulation, and `bf16` support.

- **Default model**: `microsoft/Phi-3.5-mini-instruct` (full MHA for maximum KV-cache compression impact).
- **Smoke-test model (`--smoke-test`)**: `Qwen/Qwen2.5-1.5B-Instruct` with minimal steps and subset size for quick 780M validation.
- Registers `<DEF_k>`, `<END_DEF_k>`, and `<SYM_k>` via `get_special_tokens(...)`, resizes token embeddings, applies `da.apply(...)`, and trains LoRA on `q_proj`, `k_proj`, `v_proj`, `o_proj` plus `embed_tokens` and `lm_head`.

```bash
# Fast 780M smoke test (Qwen/Qwen2.5-1.5B-Instruct)
python scripts/train_lora.py --smoke-test

# Full LoRA run from Hugging Face dataset (microsoft/Phi-3.5-mini-instruct)
python scripts/train_lora.py \
  --dataset-repo hiimreaLLYBOREDllm/iloveattention-macros-v1 \
  --mode mad \
  --output-dir outputs/phi35-macro-lora

# Or train from a locally generated JSONL file
python scripts/train_lora.py \
  --dataset-path data/iloveattention_macros_v1.jsonl \
  --mode mad \
  --output-dir outputs/phi35-macro-lora
```

## Benchmarking (`scripts/bench.py`)

`scripts/bench.py` compares baseline vs `dynamic_attention` (`mode="mad"` and `"safe"`) across:

- Token / KV-cache reduction (%)
- Prefill and decode latency (ms)
- Needle-in-a-haystack `ERROR` recall accuracy

```bash
# Benchmark with a Hugging Face model on Radeon 780M
python scripts/bench.py --model microsoft/Phi-3.5-mini-instruct

# Fast synthetic CPU smoke benchmark (no model download)
python scripts/bench.py --synthetic
```

## Running Tests

```bash
pytest
```
