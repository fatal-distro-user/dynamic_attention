<div align="center">

# `dynamic_attention`

**Macro-based sequence & KV-cache compression for AMD GPUs — ~94–96% smaller KV cache on repetitive long contexts.**

[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-iloveattention--macros--v1-yellow)](https://huggingface.co/datasets/imaquantinizer/iloveattention-macros-v1)
[![LoRA](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-iloveattention--lora--phi--3.5--mini-orange)](https://huggingface.co/imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![ROCm](https://img.shields.io/badge/AMD%20ROCm-gfx1103%20%7C%20gfx1200-red)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

| Resource | Link |
|---|---|
| Code | https://github.com/fatal-distro-user/dynamic_attention |
| Dataset (`imaquantinizer`) | https://huggingface.co/datasets/imaquantinizer/iloveattention-macros-v1 |
| LoRA adapter (`imaquantinizer`, [details](#the-lora-adapter-imaquantinizeriloveattention-lora-phi-35-mini-instruct)) | https://huggingface.co/imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct |

Built for **AMD Radeon 780M (`gfx1103`, RDNA 3 UMA)** and **AMD Radeon RX 9060 XT (`gfx1200`, RDNA 4, 16 GB GDDR6)** using **PyTorch ROCm** and **native PyTorch SDPA**.

## How it works

Repeated spans are folded into 0-indexed macro tokens with a streaming LZW/BPE-style compressor: the first occurrence becomes `<DEF_k> ... <END_DEF_k>`, every later occurrence becomes `<SYM_k>`. A shorter prompt means a proportionally smaller KV cache and faster prefill. With `experimental_output_fold=True`, generated macro output is streamed back through `decompress_stream` into plain text. Round-trips are lossless.

## The LoRA adapter (`imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct`)

The base model has never seen `<DEF_k>`, `<END_DEF_k>` or `<SYM_k>`, so compression alone isn't enough. The LoRA adapter teaches it to read them.

| | |
|---|---|
| Adapter | [`imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct`](https://huggingface.co/imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct) |
| Base model | [`microsoft/Phi-3.5-mini-instruct`](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) (32 layers, 32 KV heads, full MHA) |
| Training data | [`imaquantinizer/iloveattention-macros-v1`](https://huggingface.co/datasets/imaquantinizer/iloveattention-macros-v1) (5,000 examples) |
| Special tokens | 64 macro slots = 192 tokens (`<DEF_k>`, `<END_DEF_k>`, `<SYM_k>`, `k = 0..63`) |
| Trained | LoRA on the attention/MLP projections (`qkv_proj`, `o_proj`, ...) plus resized `embed_tokens` and `lm_head` |
| Trainer | `scripts/train_lora.py` (ROCm) or `notebooks/train_colab.ipynb` (CUDA) |

**Why use it:** on the RX 9060 XT benchmarks below, the base model + adapter keeps 100% needle-in-a-haystack recall (8/8) while the KV cache shrinks 94-96% and total latency drops 3.4-4.8x.

**Two things to remember when loading it:**
1. Load the tokenizer from the adapter repo, not the base model.
2. Call `model.resize_token_embeddings(len(tokenizer))` before `PeftModel.from_pretrained`.

See [Quickstart](#quickstart-load-the-lora-adapter) for the code. It was trained mostly on synthetic, repetitive data, so expect smaller gains on natural text.

## Benchmarks — RX 9060 XT (`gfx1200`), real hardware

PyTorch ROCm 7.16, native SDPA, `microsoft/Phi-3.5-mini-instruct` + [`imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct`](https://huggingface.co/imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct).

### Test 1 — `haystack_lines=64, decode=16, samples=8`

| Mode | Prompt Toks | KV Red. (%) | KV Cache (KiB) | Prefill (ms) | Decode (ms) | Total (ms) | Speedup | NIAH Recall |
| ---- | ----------- | ----------- | -------------- | ------------ | ----------- | ---------- | ------- | ----------- |
| base | 3634.0      | +0.0%       | 1395456.0      | 1562.36      | 605.63      | 2167.99    | 1.00x   | 100.0% (8/8) |
| mad  | 210.5       | +94.2%      | 80832.0        | 118.68       | 515.00      | 633.68     | 3.42x   | 100.0% (8/8) |
| safe | 210.5       | +94.2%      | 80832.0        | 117.75       | 511.06      | 628.81     | 3.45x   | 100.0% (8/8) |

### Test 2 — `haystack_lines=128, decode=64, samples=8`

| Mode | Prompt Toks | KV Red. (%) | KV Cache (KiB) | Prefill (ms) | Decode (ms) | Total (ms) | Speedup | NIAH Recall |
| ---- | ----------- | ----------- | -------------- | ------------ | ----------- | ---------- | ------- | ----------- |
| base | 7234.0      | +0.0%       | 2777856.0      | 3400.89      | 834.96      | 4235.85    | 1.00x   | 100.0% (8/8) |
| mad  | 294.6       | +95.9%      | 113136.0       | 172.39       | 716.19      | 888.58     | 4.77x   | 100.0% (8/8) |
| safe | 296.4       | +95.9%      | 113808.0       | 171.74       | 714.03      | 885.76     | 4.78x   | 100.0% (8/8) |

> At `haystack_lines=256` the uncompressed `base` run hit OOM on 16 GiB VRAM (`HIPCachingAllocator` ran out during the `base` forward pass). `haystack_lines=128` succeeded with `base` close to the VRAM ceiling.

Run command:

```bash
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 scripts/bench.py --arch gfx1200 --model microsoft/Phi-3.5-mini-instruct \
  --adapter-path imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct \
  --haystack-lines 128 --max-new-tokens 64 --num-samples 8
```

## Quickstart: load the LoRA adapter

Load the tokenizer from the adapter repo and resize embeddings *before* `PeftModel.from_pretrained`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "microsoft/Phi-3.5-mini-instruct"
ADAPTER = "imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct"

# Tokenizer MUST come from the adapter repo (it contains <DEF_k>/<END_DEF_k>/<SYM_k>).
tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
model = AutoModelForCausalLM.from_pretrained(
    BASE, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
)
# Resize BEFORE loading the adapter so embedding shapes match.
model.resize_token_embeddings(len(tokenizer))
model = PeftModel.from_pretrained(model, ADAPTER)

import dynamic_attention as da   # pip install git+https://github.com/fatal-distro-user/dynamic_attention
model = da.apply(model, mode="mad", experimental_output_fold=False,
                 namespace="apply.iloveattention.true")

prompt = da.compress(long_text, mode="mad")          # fold repeated spans into <DEF_k>/<SYM_k>
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=64)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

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

`dynamic_attention` v1 targets **AMD Radeon 780M (`gfx1103`)** and **AMD Radeon RX 9060 XT (`gfx1200`)** via **PyTorch ROCm + native `sdpa` (`attn_implementation="sdpa"`) ONLY**. `TARGET_ARCH = "gfx1103"` is preserved at the top of `dynamic_attention/__init__.py` for backwards compatibility alongside `SUPPORTED_ARCHS = ("gfx1103", "gfx1200")`.

| GPU | Target (`gcnArchName`) | Architecture / Die | Memory | ROCm Version | Default Batch / Accum | Default Max Seq Len | `pin_memory` |
|---|---|---|---|---|---|---|---|
| **AMD Radeon 780M** | `gfx1103` | RDNA 3 (Phoenix / Hawk Point) | UMA (shared host RAM) | ROCm 6.2+ | `1` / `16` | `1024` | `False` |
| **AMD Radeon RX 9060 XT (8 GB)** | `gfx1200` | RDNA 4 (Navi 44) | 8 GB discrete GDDR6 | ROCm 7.0.2+ | `1` / `16` | `1024` | `True` |
| **AMD Radeon RX 9060 XT (16 GB)** | `gfx1200` | RDNA 4 (Navi 44) | 16 GB discrete GDDR6 | ROCm 7.0.2+ (7.2+ recommended) | `2` / `8` | `2048` | `True` |

Explicitly out of scope in v1:

- No NVIDIA CUDA dependencies or CUDA fallbacks (HIP device checks are strictly gated on `torch.version.hip is not None` and `gfx1103` / `gfx1200` `gcnArchName`).
- No Intel XPU support.
- No `flash_attn` dependency or fallback.
- No kernel-stacking or wrapping on top of other attention kernels.
- The library itself is ROCm-only. `notebooks/train_colab.ipynb` is a standalone CUDA training helper and does not touch library code.

## Installation

Install the pure-Python core package:

```bash
pip install -e .
```

For AMD Radeon 780M (`gfx1103`) or AMD Radeon RX 9060 XT (`gfx1200`) training and benchmarking, install **PyTorch ROCm** from the official PyTorch ROCm wheel index matching your GPU/ROCm stack, then install the optional extras:

```bash
# 1a. AMD Radeon 780M (gfx1103, RDNA 3 UMA) — ROCm 6.2+
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2

# 1b. AMD Radeon RX 9060 XT (gfx1200, RDNA 4 / Navi 44) — ROCm 7.0.2+
#     (ROCm 7.2+ recommended for full 16 GB VRAM stability)
pip install torch --index-url https://download.pytorch.org/whl/rocm7.2

# 2. Install dynamic_attention with ROCm/training/dev extras
pip install -e ".[rocm,dev]"
```

## Quick API Example

```python
import dynamic_attention as da

# Verify target architecture exports (TARGET_ARCH preserved for backwards compatibility)
assert da.TARGET_ARCH == "gfx1103"
assert da.SUPPORTED_ARCHS == ("gfx1103", "gfx1200")

# Inspect hardware tuning profiles (including 8 GB vs 16 GB RX 9060 XT differentiation)
profile_16gb = da.get_arch_profile("gfx1200", total_memory_gb=16.0)
profile_8gb = da.get_arch_profile("gfx1200", total_memory_gb=8.0)
has_9060xt = da.is_target_arch_available("gfx1200")

# Attach dynamic_attention (native SDPA, no kernel-stacking)
model = da.apply(
    model,
    mode="mad",
    experimental_output_fold=False,
    namespace="apply.iloveattention.true",
    target_arch="gfx1200" if has_9060xt else da.TARGET_ARCH,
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

## One-Line ROCm Verification (Radeon 780M & RX 9060 XT)

Run the self-contained smoke check locally (no model downloads required):

```bash
# Auto-detect supported AMD ROCm GPU (780M gfx1103 or RX 9060 XT gfx1200)
python3 scripts/check_780m.py

# Dedicated AMD Radeon RX 9060 XT (gfx1200) check
python3 scripts/check_9060xt.py
# Equivalent explicit architecture flag:
python3 scripts/check_780m.py --arch gfx1200
```

This verifies `TARGET_ARCH == "gfx1103"` and `SUPPORTED_ARCHS`, PyTorch ROCm (`torch.version.hip`) and `gfx1103` / `gfx1200` device detection (explicitly rejecting NVIDIA CUDA), HIP UMA / GDDR6 VRAM + host memory reporting, and a native `scaled_dot_product_attention` forward pass with `da.apply(...)` plus `compress`/`decompress`/`experimental_output_fold`.

For CPU-only CI or development hosts without an AMD ROCm GPU:

```bash
python3 scripts/check_780m.py --allow-cpu
python3 scripts/check_9060xt.py --allow-cpu
```

## Dataset: `imaquantinizer/iloveattention-macros-v1`

The dataset consists of 5,000 synthetic JSONL examples balanced evenly across three macro-compression tasks:

1. **`macro_dereferencing`**: expanding specific `<SYM_k>` definitions, counting occurrences, and answering factual questions over compressed context.
2. **`needle_in_haystack`**: locating a unique `ERROR` entry (code, component, timestamp, message) embedded at varying depths inside compressed repeated `OK` status logs.
3. **`interleaved_multi_pattern`**: tracking state across multiple interleaved repeating log/code patterns (`<DEF_0>`, `<DEF_1>`, `<DEF_2>`, ...).

Generate the dataset locally and verify lossless decompression on every row:

```bash
# Full 5,000-example dataset
python3 scripts/build_text_dataset.py \
  --num-examples 5000 \
  --output data/iloveattention_macros_v1.jsonl \
  --verify

# Fast 50-example CPU smoke generation
python3 scripts/build_text_dataset.py \
  --num-examples 50 \
  --output data/smoke_50.jsonl \
  --verify
```

## LoRA Fine-Tuning on Radeon 780M & RX 9060 XT (`scripts/train_lora.py`)

`scripts/train_lora.py` uses `transformers` + `peft` with native SDPA (`attn_implementation="sdpa"`), gradient checkpointing, `bf16` mixed precision, and automatic 3-tier hardware profile tuning:

- **Radeon 780M (`gfx1103`, UMA)**: `batch_size=1`, `grad_accum=16`, `max_seq_length=1024`, `dataloader_pin_memory=False`, `dataloader_num_workers=0`, default `output_dir=outputs/lora_780m`.
- **Radeon RX 9060 XT 8 GB (`gfx1200`, `< 10 GiB` GDDR6)**: `batch_size=1`, `grad_accum=16`, `max_seq_length=1024`, `dataloader_pin_memory=True`, `dataloader_num_workers=2`, default `output_dir=outputs/lora_9060xt` (with VRAM advisory).
- **Radeon RX 9060 XT 16 GB (`gfx1200`, `>= 10 GiB` GDDR6)**: `batch_size=2`, `grad_accum=8`, `max_seq_length=2048`, `dataloader_pin_memory=True`, `dataloader_num_workers=2`, default `output_dir=outputs/lora_9060xt`.
- **Default model**: `microsoft/Phi-3.5-mini-instruct` (full MHA for maximum KV-cache compression impact).
- **Smoke-test model (`--smoke-test`)**: `Qwen/Qwen2.5-1.5B-Instruct` with minimal steps (`max_steps=10`, `max_samples=32`, `max_seq_length=512`) for quick validation.
- Registers `<DEF_k>`, `<END_DEF_k>`, and `<SYM_k>` via `get_special_tokens(...)`, resizes token embeddings, applies `da.apply(...)`, and trains LoRA on `q_proj`, `k_proj`, `v_proj`, `o_proj` (auto-adapting to `qkv_proj` on Phi-3.5) plus `embed_tokens` and `lm_head`.

```bash
# Fast smoke test (auto-detects 780M or RX 9060 XT)
python3 scripts/train_lora.py --smoke-test

# Full LoRA run from Hugging Face dataset (auto-tuned for detected ROCm GPU)
python3 scripts/train_lora.py \
  --dataset-repo imaquantinizer/iloveattention-macros-v1 \
  --mode mad \
  --output-dir outputs/phi35-macro-lora

# Force a specific RX 9060 XT profile or preview config offline with --dry-run
python3 scripts/train_lora.py --dry-run --profile gfx1200-16gb
python3 scripts/train_lora.py --dry-run --profile gfx1200-8gb
python3 scripts/train_lora.py --arch gfx1200 --dataset-path data/iloveattention_macros_v1.jsonl --mode mad
```

## Benchmarking (`scripts/bench.py`)

`scripts/bench.py` compares baseline vs `dynamic_attention` (`mode="mad"` and `"safe"`) across:

- Token / KV-cache reduction (%)
- Prefill and decode latency (ms)
- Needle-in-a-haystack `ERROR` recall accuracy

```bash
# Benchmark with a Hugging Face model on Radeon 780M (gfx1103) or RX 9060 XT (gfx1200)
python3 scripts/bench.py --model microsoft/Phi-3.5-mini-instruct

# Require specifically RX 9060 XT (gfx1200)
python3 scripts/bench.py --arch gfx1200 --model microsoft/Phi-3.5-mini-instruct

# Fast synthetic CPU smoke benchmark (no model download)
python3 scripts/bench.py --synthetic
```

### Real-world logs and code (`scripts/bench_real_logs.py`)

The tables above use perfectly repetitive synthetic haystacks. `bench_real_logs.py` tests messy text instead: it cuts windows from a real file (`--log-file`, a journalctl/build log, or a directory used as a multi-file code dump), hides one error code or function name in each window, and reports tokens, KV cache, prefill/decode latency, hidden-needle recall and whether compression was lossless.

```bash
# CPU only, no model: compression + lossless check
python3 scripts/bench_real_logs.py --builtin journal --compression-only

# Real run on your own log (RX 9060 XT / 780M)
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 scripts/bench_real_logs.py --log-file ./build.log --arch gfx1200 \
  --adapter-path imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct
```

Expect much smaller savings than on the synthetic tests. CPU-only runs on messy data gave roughly 34-49% fewer tokens on varied system logs, 36-42% on build output and only 2-6% on source code. These are regex-token counts, not measured on a GPU.

## Running Tests

```bash
pytest
```
