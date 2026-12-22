---
license: mit
language:
- en
pretty_name: iloveattention-macros-v1
size_categories:
- 1K<n<10K
task_categories:
- text-generation
tags:
- kv-cache
- context-compression
- macro-compression
- needle-in-a-haystack
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
---

# iloveattention-macros-v1

5,000 synthetic, lossless-verified JSONL examples for training models to read macro-compressed context (`<DEF_k> ... <END_DEF_k>` / `<SYM_k>`).

- Code: https://github.com/fatal-distro-user/dynamic_attention
- LoRA adapter trained on it: https://huggingface.co/imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct

## Composition
| Task | Examples |
|---|---|
| `macro_dereferencing` | 1,667 |
| `needle_in_haystack` | 1,667 |
| `interleaved_multi_pattern` | 1,666 |

- Average compression ratio: **0.2243** (compressed / raw characters)
- Average **3.47** macros per example
- Every row round-trips: `decompress(compress(text)) == text`

## Fields
`id`, `task_type`, `prompt`, `completion`, `messages`, `metadata` (mode, raw/compressed chars, macro count).

## Limitations
Synthetic and highly repetitive by design; not representative of natural text.
