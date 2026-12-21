#!/usr/bin/env python3
"""LoRA fine-tuning script for dynamic_attention on AMD Radeon 780M (gfx1103).

Strictly targets AMD Radeon 780M (gfx1103) via PyTorch ROCm and native PyTorch
SDPA (``attn_implementation="sdpa"``). Tuned for low-VRAM / Unified Memory
Architecture (UMA) systems with gradient checkpointing, small micro-batches,
gradient accumulation, and bf16 mixed precision.

Examples:
    # Full run (default: microsoft/Phi-3.5-mini-instruct, full MHA)
    python3 scripts/train_lora.py \\
        --dataset-repo hiimreaLLYBOREDllm/iloveattention-macros-v1 \\
        --output-dir outputs/phi35_mad_lora

    # Fast 780M smoke test (switches to Qwen/Qwen2.5-1.5B-Instruct, 10 steps)
    python3 scripts/train_lora.py --smoke-test --dataset-path data/iloveattention_macros_v1.jsonl
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure repo root is importable when running `python3 scripts/train_lora.py` directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_MODEL_ID = "microsoft/Phi-3.5-mini-instruct"
SMOKE_TEST_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_DATASET_REPO = "hiimreaLLYBOREDllm/iloveattention-macros-v1"
DEFAULT_NAMESPACE = "apply.iloveattention.true"
DEFAULT_LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
DEFAULT_MODULES_TO_SAVE = ["embed_tokens", "lm_head"]
EXPECTED_TARGET_ARCH = "gfx1103"


@dataclass
class DeviceInfo:
    """Resolved execution device metadata for ROCm gfx1103 validation."""

    device_str: str
    is_rocm: bool
    hip_version: str | None
    device_name: str
    gcn_arch: str | None


def detect_rocm_780m(
    torch_mod: Any,
    device_index: int = 0,
    allow_cpu: bool = False,
) -> DeviceInfo:
    """Validate AMD Radeon 780M (gfx1103) via PyTorch ROCm.

    On PyTorch ROCm, HIP devices are exposed through the ``torch.cuda``
    compatibility namespace ONLY when ``torch.version.hip is not None``.
    Non-ROCm GPU runtimes (``torch.version.hip is None``) are explicitly
    rejected rather than fallen back to.
    """
    hip_version = getattr(torch_mod.version, "hip", None)

    if hip_version is None:
        if torch_mod.cuda.is_available():
            raise RuntimeError(
                "Unsupported non-ROCm GPU runtime detected (torch.version.hip is None). "
                "dynamic_attention v1 strictly targets AMD Radeon 780M (gfx1103) via "
                "PyTorch ROCm + native SDPA; NVIDIA CUDA is not supported."
            )
        if allow_cpu:
            return DeviceInfo(
                device_str="cpu",
                is_rocm=False,
                hip_version=None,
                device_name="CPU (--allow-cpu override)",
                gcn_arch=None,
            )
        raise RuntimeError(
            "PyTorch ROCm is not available (torch.version.hip is None) and no "
            "gfx1103 HIP device was detected. Install PyTorch for ROCm targeting "
            "AMD Radeon 780M (gfx1103), or pass --allow-cpu for CPU-only testing."
        )

    # Strictly gated on torch.version.hip is not None: access HIP device via ROCm layer.
    if not torch_mod.cuda.is_available():
        if allow_cpu:
            return DeviceInfo(
                device_str="cpu",
                is_rocm=False,
                hip_version=str(hip_version),
                device_name="CPU (ROCm build, no HIP device visible; --allow-cpu)",
                gcn_arch=None,
            )
        raise RuntimeError(
            f"PyTorch ROCm {hip_version} detected, but no HIP GPU device is available. "
            "Verify /dev/kfd permissions and ROCm driver visibility for gfx1103."
        )

    device_count = torch_mod.cuda.device_count()
    if device_index < 0 or device_index >= device_count:
        raise RuntimeError(
            f"Requested HIP device index {device_index} is out of range "
            f"(available HIP devices: {device_count})."
        )

    props = torch_mod.cuda.get_device_properties(device_index)
    device_name = str(getattr(props, "name", "unknown"))
    gcn_arch = str(getattr(props, "gcnArchName", ""))

    if EXPECTED_TARGET_ARCH not in gcn_arch.lower():
        raise RuntimeError(
            f"Detected ROCm GPU '{device_name}' with gcnArchName='{gcn_arch}', "
            f"which does not match required v1 target '{EXPECTED_TARGET_ARCH}' "
            "(AMD Radeon 780M)."
        )

    return DeviceInfo(
        device_str=f"cuda:{device_index}",
        is_rocm=True,
        hip_version=str(hip_version),
        device_name=device_name,
        gcn_arch=gcn_arch,
    )


def resolve_lora_target_modules(model: Any, requested: list[str]) -> list[str]:
    """Resolve LoRA target module leaf names against the loaded model architecture.

    Supports both separate attention projections (``q_proj``, ``k_proj``,
    ``v_proj``, ``o_proj`` as in Qwen2.5) and fused QKV projections
    (``qkv_proj``, ``o_proj`` as in Phi-3.5-mini-instruct) when the standard
    attention projections are requested.
    """
    present_leaf_names = {
        name.rsplit(".", 1)[-1]
        for name, _ in model.named_modules()
        if name
    }

    matched = [m for m in requested if m in present_leaf_names]

    # Phi-3.5-mini-instruct fuses q_proj/k_proj/v_proj into qkv_proj while keeping o_proj.
    sep_qkv = {"q_proj", "k_proj", "v_proj"}
    if (
        sep_qkv.intersection(requested)
        and not sep_qkv.intersection(matched)
        and "qkv_proj" in present_leaf_names
    ):
        matched = ["qkv_proj"] + matched

    # Deduplicate while preserving order.
    deduped = list(dict.fromkeys(matched))
    if not deduped:
        raise ValueError(
            f"None of the requested LoRA target modules {requested} were found in "
            f"model. Inspect model.named_modules() and pass --target-modules."
        )
    return deduped


def resolve_modules_to_save(model: Any, requested: list[str]) -> list[str]:
    """Filter modules_to_save to those actually present on the model."""
    present_leaf_names = {
        name.rsplit(".", 1)[-1]
        for name, _ in model.named_modules()
        if name
    }
    return [m for m in requested if m in present_leaf_names]


def load_raw_records(
    dataset_path: str | None,
    dataset_repo: str,
    dataset_split: str,
    max_samples: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Load dataset records from a local JSONL file or Hugging Face dataset repo."""
    records: list[dict[str, Any]] = []

    if dataset_path:
        path = Path(dataset_path)
        if not path.is_file():
            raise FileNotFoundError(f"Local dataset file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            for line_num, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_num} of {path}: {exc}"
                    ) from exc
                records.append(obj)
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "Loading from Hugging Face requires the `datasets` package. "
                "Install it (`pip install datasets`) or pass --dataset-path <local.jsonl>."
            ) from exc
        ds = load_dataset(dataset_repo, split=dataset_split)
        records = [dict(row) for row in ds]

    if not records:
        raise ValueError("Loaded dataset contains 0 examples.")

    rng = random.Random(seed)
    rng.shuffle(records)

    if max_samples is not None and max_samples > 0:
        records = records[:max_samples]

    return records


def format_and_tokenize_record(
    record: dict[str, Any],
    tokenizer: Any,
    max_seq_length: int,
) -> dict[str, list[int]]:
    """Convert one dataset row into ``input_ids``, ``attention_mask``, and ``labels``.

    Masks prompt/system/user tokens with ``-100`` so cross-entropy loss is
    focused on the assistant completion tokens (including macro dereferencing
    and needle recall outputs).
    """
    messages = record.get("messages")
    has_chat_template = bool(getattr(tokenizer, "chat_template", None))

    prompt_text: str
    full_text: str

    if isinstance(messages, list) and messages and has_chat_template:
        # Split into prefix messages (system + user) and full conversation.
        if messages[-1].get("role") == "assistant":
            prefix_messages = messages[:-1]
            prompt_text = tokenizer.apply_chat_template(
                prefix_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        else:
            prompt_text = ""
            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
    else:
        prompt = str(record.get("prompt", ""))
        completion = str(record.get("completion", ""))
        if not prompt and isinstance(messages, list):
            parts = []
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "assistant":
                    completion = content
                else:
                    parts.append(f"[{role}]\n{content}")
            prompt = "\n\n".join(parts)
        eos = tokenizer.eos_token or ""
        prompt_text = f"{prompt}\n\nAssistant:\n"
        full_text = f"{prompt_text}{completion}{eos}"

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_seq_length,
    )["input_ids"]

    full_enc = tokenizer(
        full_text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_seq_length,
    )
    input_ids: list[int] = list(full_enc["input_ids"])
    attention_mask: list[int] = list(full_enc["attention_mask"])

    labels = list(input_ids)
    # Mask prompt tokens; keep at least the final token unmasked if truncated.
    mask_len = min(len(prompt_ids), max(0, len(labels) - 1))
    for i in range(mask_len):
        labels[i] = -100

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "LoRA fine-tuning for dynamic_attention on AMD Radeon 780M (gfx1103) "
            "using PyTorch ROCm + native SDPA."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    model_group = parser.add_argument_group("Model & dynamic_attention")
    model_group.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            f"Base Hugging Face model ID or local path. Defaults to "
            f"'{DEFAULT_MODEL_ID}' (or '{SMOKE_TEST_MODEL_ID}' with --smoke-test)."
        ),
    )
    model_group.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            f"Fast 780M validation run: defaults model to '{SMOKE_TEST_MODEL_ID}', "
            "caps dataset to 32 examples, max_seq_length=512, max_steps=10."
        ),
    )
    model_group.add_argument(
        "--mode",
        type=str,
        choices=["mad", "safe"],
        default="mad",
        help="dynamic_attention compression mode passed to da.apply().",
    )
    model_group.add_argument(
        "--max-macros",
        type=int,
        default=64,
        help="Number of 0-indexed macro slots (<DEF_k>, <END_DEF_k>, <SYM_k>) to register.",
    )
    model_group.add_argument(
        "--experimental-output-fold",
        action="store_true",
        help="Enable experimental_output_fold=True in da.apply().",
    )
    model_group.add_argument(
        "--namespace",
        type=str,
        default=DEFAULT_NAMESPACE,
        help="Namespace passed to da.apply().",
    )
    model_group.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading Hugging Face tokenizer/model.",
    )

    data_group = parser.add_argument_group("Dataset")
    data_group.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to local JSONL dataset (overrides --dataset-repo when provided).",
    )
    data_group.add_argument(
        "--dataset-repo",
        type=str,
        default=DEFAULT_DATASET_REPO,
        help="Hugging Face dataset repo ID when --dataset-path is not set.",
    )
    data_group.add_argument(
        "--dataset-split",
        type=str,
        default="train",
        help="Dataset split to load from --dataset-repo.",
    )
    data_group.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on total loaded examples (defaults to 32 in --smoke-test).",
    )
    data_group.add_argument(
        "--eval-ratio",
        type=float,
        default=0.05,
        help="Fraction of examples reserved for evaluation (0 disables eval).",
    )
    data_group.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Maximum tokenized sequence length (default: 1024, or 512 in --smoke-test).",
    )

    lora_group = parser.add_argument_group("LoRA Configuration")
    lora_group.add_argument("--lora-r", type=int, default=None, help="LoRA rank (default: 16, or 8 in --smoke-test).")
    lora_group.add_argument("--lora-alpha", type=int, default=None, help="LoRA alpha (default: 32, or 16 in --smoke-test).")
    lora_group.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout probability.")
    lora_group.add_argument(
        "--target-modules",
        type=str,
        default=",".join(DEFAULT_LORA_TARGET_MODULES),
        help=(
            "Comma-separated LoRA target module names. Automatically adapts "
            "q_proj/k_proj/v_proj -> qkv_proj on fused-QKV architectures like Phi-3.5."
        ),
    )

    train_group = parser.add_argument_group("780M UMA Training Hyperparameters")
    train_group.add_argument(
        "--output-dir",
        type=str,
        default="outputs/lora_780m",
        help="Directory to write LoRA adapter weights, tokenizer, and run metadata.",
    )
    train_group.add_argument(
        "--precision",
        type=str,
        choices=["bf16", "fp16", "fp32"],
        default="bf16",
        help="Model & compute precision (bf16 recommended on RDNA3 gfx1103).",
    )
    train_group.add_argument("--epochs", type=float, default=1.0, help="Number of training epochs.")
    train_group.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override total optimizer steps (-1 uses --epochs; --smoke-test defaults to 10).",
    )
    train_group.add_argument("--batch-size", type=int, default=1, help="Per-device micro-batch size (UMA-friendly default: 1).")
    train_group.add_argument(
        "--grad-accum",
        type=int,
        default=None,
        help="Gradient accumulation steps (default: 16, or 4 in --smoke-test).",
    )
    train_group.add_argument("--lr", type=float, default=2e-4, help="Peak AdamW learning rate.")
    train_group.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    train_group.add_argument("--warmup-ratio", type=float, default=0.05, help="Linear/cosine warmup ratio.")
    train_group.add_argument("--logging-steps", type=int, default=None, help="Logging interval in steps.")
    train_group.add_argument("--save-steps", type=int, default=200, help="Checkpoint save interval in steps.")
    train_group.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing (not recommended on 780M UMA).",
    )
    train_group.add_argument("--seed", type=int, default=42, help="Random seed.")

    hw_group = parser.add_argument_group("Hardware & Diagnostics")
    hw_group.add_argument("--device-index", type=int, default=0, help="ROCm HIP device index.")
    hw_group.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU fallback for CI/devbox dry validation when gfx1103 ROCm is absent.",
    )
    hw_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved training plan and exit before loading model weights.",
    )
    return parser


def resolve_effective_config(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve smoke-test overrides and concrete defaults."""
    smoke = bool(args.smoke_test)
    model_id = args.model or (SMOKE_TEST_MODEL_ID if smoke else DEFAULT_MODEL_ID)
    max_seq_length = args.max_seq_length if args.max_seq_length is not None else (512 if smoke else 1024)
    max_steps = args.max_steps if args.max_steps is not None else (10 if smoke else -1)
    max_samples = args.max_samples if args.max_samples is not None else (32 if smoke else None)
    grad_accum = args.grad_accum if args.grad_accum is not None else (4 if smoke else 16)
    lora_r = args.lora_r if args.lora_r is not None else (8 if smoke else 16)
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else (16 if smoke else 32)
    logging_steps = args.logging_steps if args.logging_steps is not None else (1 if smoke else 10)
    eval_ratio = 0.0 if smoke else args.eval_ratio
    target_modules = [t.strip() for t in args.target_modules.split(",") if t.strip()]

    return {
        "model_id": model_id,
        "smoke_test": smoke,
        "mode": args.mode,
        "max_macros": args.max_macros,
        "experimental_output_fold": bool(args.experimental_output_fold),
        "namespace": args.namespace,
        "trust_remote_code": bool(args.trust_remote_code),
        "dataset_path": args.dataset_path,
        "dataset_repo": args.dataset_repo,
        "dataset_split": args.dataset_split,
        "max_samples": max_samples,
        "eval_ratio": eval_ratio,
        "max_seq_length": max_seq_length,
        "output_dir": args.output_dir,
        "precision": args.precision,
        "epochs": args.epochs,
        "max_steps": max_steps,
        "batch_size": args.batch_size,
        "grad_accum": grad_accum,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "logging_steps": logging_steps,
        "save_steps": args.save_steps,
        "gradient_checkpointing": not args.no_gradient_checkpointing,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_modules,
        "modules_to_save": list(DEFAULT_MODULES_TO_SAVE),
        "attn_implementation": "sdpa",
        "seed": args.seed,
        "device_index": args.device_index,
        "allow_cpu": bool(args.allow_cpu),
    }


def run_training(cfg: dict[str, Any]) -> None:
    """Execute LoRA fine-tuning with dynamic_attention on AMD Radeon 780M."""
    import dynamic_attention as da

    if getattr(da, "TARGET_ARCH", None) != EXPECTED_TARGET_ARCH:
        raise RuntimeError(
            f"dynamic_attention.TARGET_ARCH is {getattr(da, 'TARGET_ARCH', None)!r}, "
            f"expected {EXPECTED_TARGET_ARCH!r}."
        )

    try:
        import torch
        from torch.utils.data import Dataset as TorchDataset
    except ImportError as exc:
        raise ImportError(
            "PyTorch (ROCm build for gfx1103) is required to run training."
        ) from exc

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise ImportError(
            "`transformers` is required to run training. Install optional extras: "
            "pip install -e '.[train]'"
        ) from exc

    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "`peft` is required to run training. Install optional extras: "
            "pip install -e '.[train]'"
        ) from exc

    device_info = detect_rocm_780m(
        torch,
        device_index=cfg["device_index"],
        allow_cpu=cfg["allow_cpu"],
    )

    print("=" * 72)
    print("dynamic_attention LoRA Training (AMD Radeon 780M / gfx1103)")
    print("=" * 72)
    print(f"Target Arch   : {da.TARGET_ARCH}")
    print(f"Device        : {device_info.device_str} ({device_info.device_name})")
    print(f"ROCm HIP      : {device_info.hip_version or 'N/A (CPU mode)'} | gcnArchName={device_info.gcn_arch or 'N/A'}")
    print(f"Model         : {cfg['model_id']} (smoke_test={cfg['smoke_test']})")
    print(f"Attention     : native PyTorch SDPA (attn_implementation='sdpa')")
    print(f"DA Mode       : mode={cfg['mode']!r}, max_macros={cfg['max_macros']}, namespace={cfg['namespace']!r}")
    print(f"Precision     : {cfg['precision']} | grad_ckpt={cfg['gradient_checkpointing']}")
    print(f"Batch / Accum : {cfg['batch_size']} x {cfg['grad_accum']} | max_seq_len={cfg['max_seq_length']}")
    print("=" * 72)

    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])

    # Determine torch dtype (CPU mode defaults safely to fp32 unless bf16 explicitly chosen).
    effective_precision = cfg["precision"]
    if not device_info.is_rocm and effective_precision == "fp16":
        print("[warn] fp16 is unsupported on CPU; switching to fp32.")
        effective_precision = "fp32"

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    model_dtype = dtype_map[effective_precision]

    # 1. Load tokenizer and register 0-indexed macro special tokens.
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_id"],
        trust_remote_code=cfg["trust_remote_code"],
    )
    special_tokens = da.get_special_tokens(max_macros=cfg["max_macros"])
    num_added = tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(
        f"[tokenizer] Added {num_added} macro special tokens "
        f"({special_tokens[0]} .. {special_tokens[-1]}); vocab_size={len(tokenizer)}"
    )

    # 2. Load dataset and tokenize.
    raw_records = load_raw_records(
        dataset_path=cfg["dataset_path"],
        dataset_repo=cfg["dataset_repo"],
        dataset_split=cfg["dataset_split"],
        max_samples=cfg["max_samples"],
        seed=cfg["seed"],
    )
    tokenized = [
        format_and_tokenize_record(rec, tokenizer, cfg["max_seq_length"])
        for rec in raw_records
    ]

    eval_count = int(len(tokenized) * cfg["eval_ratio"]) if cfg["eval_ratio"] > 0 else 0
    if eval_count >= len(tokenized):
        eval_count = 0
    eval_items = tokenized[:eval_count] if eval_count > 0 else None
    train_items = tokenized[eval_count:] if eval_count > 0 else tokenized
    print(f"[dataset] Train examples: {len(train_items)} | Eval examples: {len(eval_items or [])}")

    class _ListDataset(TorchDataset):
        def __init__(self, items: list[dict[str, list[int]]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self._items[idx]

    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    def collate_causal_lm(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    # 3. Load base model strictly with native PyTorch SDPA (zero kernel stacking).
    from_pretrained_sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    dtype_kwarg = "dtype" if "dtype" in from_pretrained_sig.parameters else "torch_dtype"
    load_kwargs: dict[str, Any] = {
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
        "trust_remote_code": cfg["trust_remote_code"],
        dtype_kwarg: model_dtype,
    }
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **load_kwargs)

    # Resize token embeddings for the new <DEF_k>, <END_DEF_k>, <SYM_k> tokens.
    model.resize_token_embeddings(len(tokenizer))

    # Apply dynamic_attention contract onto the model.
    model = da.apply(
        model,
        mode=cfg["mode"],
        experimental_output_fold=cfg["experimental_output_fold"],
        namespace=cfg["namespace"],
    )

    if cfg["gradient_checkpointing"]:
        model.config.use_cache = False
        gc_kwargs = {"use_reentrant": False}
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    # 4. Attach LoRA adapters + trainable embeddings/lm_head for new macro tokens.
    resolved_targets = resolve_lora_target_modules(model, cfg["target_modules"])
    resolved_modules_to_save = resolve_modules_to_save(model, cfg["modules_to_save"])
    print(f"[lora] target_modules={resolved_targets} | modules_to_save={resolved_modules_to_save}")

    lora_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=resolved_targets,
        modules_to_save=resolved_modules_to_save or None,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. Configure UMA-tuned TrainingArguments & Trainer.
    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    ta_kwargs: dict[str, Any] = {
        "output_dir": cfg["output_dir"],
        "num_train_epochs": cfg["epochs"],
        "max_steps": cfg["max_steps"],
        "per_device_train_batch_size": cfg["batch_size"],
        "per_device_eval_batch_size": cfg["batch_size"],
        "gradient_accumulation_steps": cfg["grad_accum"],
        "learning_rate": cfg["lr"],
        "weight_decay": cfg["weight_decay"],
        "warmup_ratio": cfg["warmup_ratio"],
        "lr_scheduler_type": "cosine",
        "optim": "adamw_torch",
        "logging_steps": cfg["logging_steps"],
        "save_strategy": "no" if cfg["smoke_test"] else "steps",
        "save_steps": cfg["save_steps"],
        "save_total_limit": 2,
        "bf16": effective_precision == "bf16" and device_info.is_rocm,
        "fp16": effective_precision == "fp16" and device_info.is_rocm,
        "gradient_checkpointing": cfg["gradient_checkpointing"],
        "dataloader_pin_memory": False,  # Avoid pinning host pages on UMA 780M.
        "dataloader_num_workers": 0,
        "remove_unused_columns": False,
        "report_to": "none",
        "seed": cfg["seed"],
    }

    eval_strat_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    ta_kwargs[eval_strat_key] = "steps" if eval_items else "no"
    if eval_items:
        ta_kwargs["eval_steps"] = cfg["save_steps"]

    if not device_info.is_rocm:
        if "use_cpu" in ta_params:
            ta_kwargs["use_cpu"] = True
        elif "no_cuda" in ta_params:
            ta_kwargs["no_cuda"] = True

    if cfg["gradient_checkpointing"] and "gradient_checkpointing_kwargs" in ta_params:
        ta_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    # Drop any keys not supported by the installed transformers version.
    filtered_ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_params}
    training_args = TrainingArguments(**filtered_ta_kwargs)

    trainer_params = set(inspect.signature(Trainer.__init__).parameters)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": _ListDataset(train_items),
        "eval_dataset": _ListDataset(eval_items) if eval_items else None,
        "data_collator": collate_causal_lm,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    train_result = trainer.train()

    # 6. Persist LoRA adapter, updated tokenizer, and run metadata.
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "target_arch": da.TARGET_ARCH,
        "device": device_info.__dict__,
        "config": cfg,
        "resolved_target_modules": resolved_targets,
        "resolved_modules_to_save": resolved_modules_to_save,
        "vocab_size": len(tokenizer),
        "train_metrics": dict(train_result.metrics),
    }
    summary_path = output_dir / "dynamic_attention_train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Saved LoRA adapter & tokenizer to {output_dir}")
    print(f"[done] Metrics: {train_result.metrics}")


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = resolve_effective_config(args)

    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return 0

    run_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
