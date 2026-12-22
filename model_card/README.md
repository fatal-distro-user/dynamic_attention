---
license: mit
library_name: peft
base_model: microsoft/Phi-3.5-mini-instruct
datasets:
- imaquantinizer/iloveattention-macros-v1
pipeline_tag: text-generation
language:
- en
tags:
- lora
- peft
- transformers
- rocm
- amd
- kv-cache
- context-compression
- dynamic-attention
---

# iloveattention-lora-phi-3.5-mini-instruct

LoRA adapter for [`microsoft/Phi-3.5-mini-instruct`](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) that teaches the model the macro tokens used by [`dynamic_attention`](https://github.com/fatal-distro-user/dynamic_attention): `<DEF_k>`, `<END_DEF_k>` and `<SYM_k>` (`k = 0..63`). The token embeddings (`embed_tokens`, `lm_head`) are resized and trained, so the **tokenizer from this repo is required**.

- Code: https://github.com/fatal-distro-user/dynamic_attention
- Dataset: https://huggingface.co/datasets/imaquantinizer/iloveattention-macros-v1

## How it works
Repeated spans are folded: the first occurrence becomes `<DEF_k> ... <END_DEF_k>`, later occurrences become `<SYM_k>`. This shortens the prompt, so the KV cache shrinks by the same fraction. The adapter lets the model read and answer questions over that compressed form.

## Usage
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

## Benchmarks (real hardware)
AMD Radeon RX 9060 XT (`gfx1200`, 16 GB), PyTorch ROCm 7.16, native SDPA, base `microsoft/Phi-3.5-mini-instruct` + this adapter.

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

## Limitations
- Trained mainly on **synthetic**, highly repetitive data (macro dereferencing, needle-in-a-haystack, interleaved log/code patterns). Gains on natural, low-redundancy text will be much smaller.
- NIAH recall of 100% is on the synthetic benchmark (8 samples per test), not a general long-context guarantee.
- Benchmarks come from a single GPU; the Radeon 780M (`gfx1103`) is supported by the code but was not benchmarked here.
- Requires the resized tokenizer and `resize_token_embeddings(len(tokenizer))` before loading the adapter.
- If loading fails with an unexpected `astra_config` argument, upgrade `peft` (the adapter was saved with peft 0.22.0) or delete the `astra_config` key from `adapter_config.json`.
