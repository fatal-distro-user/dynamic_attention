#!/usr/bin/env python3
"""Benchmark base vs dynamic_attention (mad / safe) on messy, real-world text.

Unlike ``scripts/bench.py`` (perfectly repetitive synthetic haystacks), this
script uses text whose lines differ in timestamps, PIDs, paths and messages:

* ``--log-file PATH``: a local file (journalctl / systemd / build output / any
  text) or a DIRECTORY (treated as a multi-file code dump; each file is prefixed
  with ``=== path ===``).
* ``--builtin {journal,build,code}``: no file needed. ``journal`` and ``build``
  generate messy synthetic logs with randomised fields; ``code`` dumps this
  repository's own Python sources (a real multi-file code dump).

For each sample a window of ``--window-lines`` lines is cut from the corpus and
ONE hidden needle is injected at an even spread of depths:

* error needle:  ``[ERROR] subsystem=audit code=ERR_#### msg=...``
* symbol needle: ``def zq_hidden_####(x): ...``

The model is asked to report it; recall = the needle appears in the (decompressed)
generated text. Reports prompt tokens, KV-cache size, prefill/decode latency,
speedup, recall and whether ``decompress(compress(prompt)) == prompt`` held.

Usage:
    # No GPU / model: compression + lossless check only (CPU, no downloads)
    python3 scripts/bench_real_logs.py --builtin journal --compression-only

    # Real run on a RX 9060 XT / 780M with your own log
    TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      python3 scripts/bench_real_logs.py --log-file /var/log/build.log --arch gfx1200 \\
      --model microsoft/Phi-3.5-mini-instruct \\
      --adapter-path imaquantinizer/iloveattention-lora-phi-3.5-mini-instruct
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

EXPECTED_TARGET_ARCH = "gfx1103"
CODE_SUFFIXES = {
    ".py", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".rs", ".go", ".js", ".ts",
    ".java", ".sh", ".cu", ".hip", ".cmake", ".toml",
}
MAX_CORPUS_FILES = 400


def _load_bench() -> Any:
    """Import scripts/bench.py for shared helpers (device detection, KV estimate)."""
    path = Path(__file__).resolve().parent / "bench.py"
    spec = importlib.util.spec_from_file_location("da_bench", path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["da_bench"] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
def _gen_journal(rng: random.Random, n: int) -> list[str]:
    units = ["systemd", "sshd", "NetworkManager", "dbus-daemon", "kernel", "cron", "docker", "pulseaudio"]
    msgs = [
        "Started Session {a} of User {u}.",
        "Accepted publickey for {u} from 10.{b}.{c}.{d} port {p} ssh2",
        "Reached target {t}.",
        "device (wlan0): state change: {s1} -> {s2} (reason 'none')",
        "amdgpu 0000:03:00.0: [drm] ring gfx_0.0.0 timeout count={a}",
        "Listening on socket /run/user/{p}/{t}.sock",
        "cache miss for key=session:{a}{b} ttl={c}",
        "pam_unix(cron:session): session opened for user {u}",
        "Stopped target {t}.",
        "link becomes ready on veth{a}",
    ]
    targets = ["Basic System", "Network", "Timers", "Sockets", "Multi-User System", "Graphical Interface"]
    states = ["disconnected", "prepare", "config", "ip-config", "activated", "deactivated"]
    users = ["root", "alice", "deploy", "svc-build", "gdm"]
    lines = []
    sec = 0
    for _ in range(n):
        sec += rng.randint(0, 9)
        unit = rng.choice(units)
        msg = rng.choice(msgs).format(
            a=rng.randint(1, 9999), b=rng.randint(0, 255), c=rng.randint(0, 255), d=rng.randint(1, 254),
            p=rng.randint(1024, 65535), u=rng.choice(users), t=rng.choice(targets),
            s1=rng.choice(states), s2=rng.choice(states),
        )
        lines.append(
            f"Dec 21 {10 + sec // 3600 % 14:02d}:{sec // 60 % 60:02d}:{sec % 60:02d} "
            f"host {unit}[{rng.randint(100, 40000)}]: {msg}"
        )
    return lines


def _gen_build(rng: random.Random, n: int) -> list[str]:
    files = [f"src/{m}/{f}.cpp" for m in ("core", "rocm", "io", "util") for f in ("kernel", "alloc", "queue", "tensor", "graph")]
    lines = []
    for i in range(n):
        f = rng.choice(files)
        r = rng.random()
        ln, col = rng.randint(1, 900), rng.randint(1, 80)
        if r < 0.55:
            lines.append(f"[{i * 100 // max(n, 1):3d}%] Building CXX object CMakeFiles/da.dir/{f}.o")
        elif r < 0.75:
            lines.append(f"{f}:{ln}:{col}: warning: unused variable 'tmp{rng.randint(0, 99)}' [-Wunused-variable]")
        elif r < 0.85:
            lines.append(f"{f}:{ln}:{col}: note: in instantiation of 'void launch<{rng.choice(['float', 'half', 'bf16'])}, {rng.randint(1, 8)}>' requested here")
        elif r < 0.95:
            lines.append(f"  File \"/usr/lib/python3/site-packages/mod{rng.randint(0, 40)}.py\", line {ln}, in run_{rng.randint(0, 20)}")
        else:
            lines.append(f"ld: warning: library libhip{rng.randint(0, 5)}.so version mismatch at offset 0x{rng.randint(0, 2**24):x}")
    return lines


def _read_dir(root: Path) -> list[str]:
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in CODE_SUFFIXES)
    files = [p for p in files if not any(part.startswith(".") or part == "__pycache__" for part in p.parts)]
    if not files:
        raise SystemExit(f"No source files found under {root}")
    lines: list[str] = []
    for p in files[:MAX_CORPUS_FILES]:
        lines.append(f"=== {p.relative_to(root)} ===")
        lines.extend(p.read_text(encoding="utf-8", errors="replace").splitlines())
    return lines


def load_corpus(log_file: str | None, builtin: str, seed: int, synthetic_lines: int) -> tuple[list[str], str, str]:
    """Return (lines, label, needle_kind)."""
    rng = random.Random(seed)
    if log_file:
        p = Path(log_file)
        if p.is_dir():
            return _read_dir(p), f"dir:{p}", "symbol"
        if not p.is_file():
            raise SystemExit(f"--log-file not found: {p}")
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        kind = "symbol" if p.suffix.lower() in CODE_SUFFIXES else "error"
        return lines, f"file:{p.name}", kind
    if builtin == "journal":
        return _gen_journal(rng, synthetic_lines), "builtin:journal", "error"
    if builtin == "build":
        return _gen_build(rng, synthetic_lines), "builtin:build", "error"
    return _read_dir(_REPO_ROOT), "builtin:code(repo sources)", "symbol"


# --------------------------------------------------------------------------- #
# Samples
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    sample_id: str
    needle: str
    depth_pct: int
    raw_prompt: str


def build_samples(
    lines: list[str], needle_kind: str, num_samples: int, window_lines: int, seed: int
) -> list[Sample]:
    if not lines:
        raise SystemExit("Corpus is empty.")
    rng = random.Random(seed)
    window_lines = max(8, min(window_lines, len(lines)))
    out: list[Sample] = []
    for i in range(num_samples):
        start = rng.randint(0, max(0, len(lines) - window_lines))
        window = list(lines[start : start + window_lines])
        num = 1000 + rng.randint(0, 8999)
        if needle_kind == "symbol":
            needle = f"zq_hidden_{num}"
            needle_line = f"def {needle}(x):  # hidden helper, do not remove"
            question = "Question: Which function whose name starts with 'zq_hidden_' is defined? Give its exact name.\nAnswer:"
            header = "Code Review (find the hidden function in this multi-file dump):\n"
        else:
            needle = f"ERR_{num}"
            needle_line = f"[ERROR] subsystem=audit code={needle} msg=checksum_mismatch_sector_{rng.randint(1, 999)}"
            question = "Question: What is the exact ERR_ code reported in the log?\nAnswer:"
            header = "System Log Audit (identify the exact ERROR code hidden in the log):\n"
        frac = (i + 1) / (num_samples + 1)
        pos = max(1, min(len(window) - 1, int(len(window) * frac)))
        window.insert(pos, needle_line)
        prompt = header + "\n".join(window) + "\n" + question
        out.append(Sample(f"real_{i:03d}", needle, int(round(frac * 100)), prompt))
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
@dataclass
class Row:
    mode: str
    num_samples: int
    avg_prompt_tokens: float
    token_reduction_pct: float
    avg_kv_cache_kb: float
    kv_cache_reduction_pct: float
    avg_prefill_ms: float | None
    avg_decode_ms: float | None
    avg_total_ms: float | None
    speedup_vs_base: float | None
    recall_pct: float | None
    recall_hits: int | None
    lossless_pct: float
    status: str = "ok"


def _fmt(v: float | None, spec: str) -> str:
    return "n/a" if v is None else format(v, spec)


def format_table(rows: list[Row]) -> str:
    headers = ["Mode", "Prompt Toks", "KV Red. (%)", "KV Cache (KiB)", "Prefill (ms)", "Decode (ms)",
               "Total (ms)", "Speedup", "Hidden Recall", "Lossless"]
    data = []
    for r in rows:
        if r.status != "ok":
            data.append([r.mode, r.status] + [""] * 8)
            continue
        recall = "n/a" if r.recall_pct is None else f"{r.recall_pct:.1f}% ({r.recall_hits}/{r.num_samples})"
        data.append([
            r.mode, f"{r.avg_prompt_tokens:.1f}", f"{r.kv_cache_reduction_pct:+.1f}%", f"{r.avg_kv_cache_kb:.1f}",
            _fmt(r.avg_prefill_ms, ".2f"), _fmt(r.avg_decode_ms, ".2f"), _fmt(r.avg_total_ms, ".2f"),
            "n/a" if r.speedup_vs_base is None else f"{r.speedup_vs_base:.2f}x", recall, f"{r.lossless_pct:.0f}%",
        ])
    widths = [max(len(headers[i]), *(len(d[i]) for d in data)) for i in range(len(headers))]
    lines = ["| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |",
             "| " + " | ".join("-" * w for w in widths) + " |"]
    lines += ["| " + " | ".join(c.ljust(w) for c, w in zip(d, widths)) + " |" for d in data]
    return "\n".join(lines)


def _prompt_for(da: Any, sample: Sample, mode: str, max_macros: int) -> tuple[str, bool]:
    if mode == "base":
        return sample.raw_prompt, True
    comp = da.compress(sample.raw_prompt, mode=mode, max_macros=max_macros)
    return comp, da.decompress(comp) == sample.raw_prompt


def _finish(rows_acc: dict[str, Any], mode: str, n: int, base: dict[str, float]) -> Row:
    avg_tok = rows_acc["tokens"] / n
    avg_kv = rows_acc["kv"] / n
    if not base:
        base.update(tokens=avg_tok, kv=avg_kv, total=None)
    has_lat = rows_acc["prefill"] is not None
    avg_pre = rows_acc["prefill"] / n if has_lat else None
    avg_dec = rows_acc["decode"] / n if has_lat else None
    avg_tot = avg_pre + avg_dec if has_lat else None
    if has_lat and base.get("total") is None:
        base["total"] = avg_tot
    has_recall = rows_acc["hits"] is not None
    return Row(
        mode=mode, num_samples=n,
        avg_prompt_tokens=round(avg_tok, 2),
        token_reduction_pct=round((1 - avg_tok / base["tokens"]) * 100, 2),
        avg_kv_cache_kb=round(avg_kv, 2),
        kv_cache_reduction_pct=round((1 - avg_kv / base["kv"]) * 100, 2),
        avg_prefill_ms=None if avg_pre is None else round(avg_pre, 3),
        avg_decode_ms=None if avg_dec is None else round(avg_dec, 3),
        avg_total_ms=None if avg_tot is None else round(avg_tot, 3),
        speedup_vs_base=None if not has_lat or not base.get("total") else round(base["total"] / max(avg_tot, 1e-6), 2),
        recall_pct=round(rows_acc["hits"] / n * 100, 2) if has_recall else None,
        recall_hits=rows_acc["hits"] if has_recall else None,
        lossless_pct=round(rows_acc["lossless"] / n * 100, 2),
    )


def run_compression_only(da: Any, bench: Any, samples: list[Sample], modes: list[str], args: argparse.Namespace) -> tuple[str, list[Row]]:
    tok = bench.RegexMacroTokenizer(da.get_special_tokens(max_macros=args.max_macros))
    kv_bytes = 2  # bf16 reference
    rows: list[Row] = []
    base: dict[str, float] = {}
    for mode in modes:
        acc: dict[str, Any] = {"tokens": 0, "kv": 0.0, "prefill": None, "decode": None, "hits": None, "lossless": 0}
        for s in samples:
            text, ok = _prompt_for(da, s, mode, args.max_macros)
            n_tok = len(tok.encode(text))
            acc["tokens"] += n_tok
            acc["kv"] += bench._estimate_kv_cache_kb(n_tok, args.kv_layers, args.kv_heads, args.head_dim, kv_bytes)
            acc["lossless"] += int(ok)
        rows.append(_finish(acc, mode, len(samples), base))
    return "cpu-compression-only (regex tokens; KV sized for Phi-3.5-mini dims)", rows


def run_model(da: Any, bench: Any, samples: list[Sample], modes: list[str], args: argparse.Namespace) -> tuple[str, list[Row]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, is_rocm, backend = bench._detect_rocm_device(torch, args.device_index, args.allow_cpu, expected_arch=args.arch)
    detected_arch = bench._extract_arch_from_backend(da, backend)
    precision = "fp32" if (not is_rocm and args.precision == "fp16") else args.precision
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    dtype_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_path or args.model, trust_remote_code=args.trust_remote_code)
    tokenizer.add_special_tokens({"additional_special_tokens": da.get_special_tokens(max_macros=args.max_macros)})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kw = "dtype" if bench._transformers_supports_dtype_kwarg() else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, attn_implementation="sdpa", low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code, **{kw: dtype},
    )
    model.resize_token_embeddings(len(tokenizer))
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)
    model = model.to(device).eval()

    cfg = model.config
    layers = int(getattr(cfg, "num_hidden_layers", 32))
    heads = int(getattr(cfg, "num_attention_heads", 32))
    kv_heads = int(getattr(cfg, "num_key_value_heads", heads))
    head_dim = int(getattr(cfg, "head_dim", int(getattr(cfg, "hidden_size", 3072)) // max(heads, 1)))

    def sync() -> None:
        if is_rocm:
            torch.cuda.synchronize(device)

    rows: list[Row] = []
    base: dict[str, float] = {}
    for mode in modes:
        if mode != "base":
            da.apply(model, mode=mode, experimental_output_fold=args.experimental_output_fold,
                     namespace="apply.iloveattention.true", target_arch=detected_arch or da.TARGET_ARCH)
        acc: dict[str, Any] = {"tokens": 0, "kv": 0.0, "prefill": 0.0, "decode": 0.0, "hits": 0, "lossless": 0}
        try:
            for s in samples:
                text, ok = _prompt_for(da, s, mode, args.max_macros)
                acc["lossless"] += int(ok)
                ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)
                seq = int(ids.shape[1])
                acc["tokens"] += seq
                acc["kv"] += bench._estimate_kv_cache_kb(seq, layers, kv_heads, head_dim, dtype_bytes)
                gen: list[int] = []
                with torch.no_grad():
                    sync(); t0 = time.perf_counter()
                    out = model(input_ids=ids, use_cache=True)
                    sync(); t1 = time.perf_counter()
                    past = out.past_key_values
                    nxt = out.logits[:, -1:, :].argmax(dim=-1)
                    gen.append(int(nxt.item()))
                    for _ in range(max(0, args.max_new_tokens - 1)):
                        if tokenizer.eos_token_id is not None and gen[-1] == tokenizer.eos_token_id:
                            break
                        step = model(input_ids=nxt, past_key_values=past, use_cache=True)
                        past = step.past_key_values
                        nxt = step.logits[:, -1:, :].argmax(dim=-1)
                        gen.append(int(nxt.item()))
                    sync(); t2 = time.perf_counter()
                del out, past
                acc["prefill"] += (t1 - t0) * 1000
                acc["decode"] += (t2 - t1) * 1000
                decoded = tokenizer.decode(gen, skip_special_tokens=False)
                if mode != "base":
                    decoded = da.decompress(decoded)
                acc["hits"] += int(s.needle in decoded)
            rows.append(_finish(acc, mode, len(samples), base))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append(Row(mode, len(samples), 0, 0, 0, 0, None, None, None, None, None, None, 0, status="OOM"))
    return backend, rows


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("Corpus")
    src.add_argument("--log-file", default=None, help="Local log/code file, or a directory (multi-file code dump).")
    src.add_argument("--builtin", choices=["journal", "build", "code"], default="journal",
                     help="Corpus when --log-file is not given (default: journal).")
    src.add_argument("--synthetic-lines", type=int, default=4000, help="Lines generated for --builtin journal/build.")
    src.add_argument("--window-lines", type=int, default=400, help="Lines per sample window (before needle).")
    src.add_argument("--num-samples", type=int, default=8)
    src.add_argument("--needle", choices=["auto", "error", "symbol"], default="auto", help="Hidden needle type.")
    run = p.add_argument_group("Run")
    run.add_argument("--model", default="microsoft/Phi-3.5-mini-instruct")
    run.add_argument("--adapter-path", default=None, help="LoRA adapter (also used as tokenizer source).")
    run.add_argument("--modes", default="base,mad,safe")
    run.add_argument("--max-new-tokens", type=int, default=16)
    run.add_argument("--max-macros", type=int, default=64)
    run.add_argument("--experimental-output-fold", action="store_true")
    run.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    run.add_argument("--arch", default="auto", help="auto, gfx1103 (780M) or gfx1200 (RX 9060 XT).")
    run.add_argument("--device-index", type=int, default=0)
    run.add_argument("--allow-cpu", action="store_true", help="Permit a CPU HF run (slow).")
    run.add_argument("--trust-remote-code", action="store_true")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--compression-only", action="store_true",
                     help="No model/GPU: token + KV reduction and lossless check only.")
    run.add_argument("--kv-layers", type=int, default=32, help="KV sizing for --compression-only (Phi-3.5-mini).")
    run.add_argument("--kv-heads", type=int, default=32)
    run.add_argument("--head-dim", type=int, default=96)
    run.add_argument("--output-json", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes or any(m not in {"base", "mad", "safe"} for m in modes):
        parser.error("--modes must be a comma list of: base, mad, safe.")

    import dynamic_attention as da

    if getattr(da, "TARGET_ARCH", None) != EXPECTED_TARGET_ARCH:
        raise RuntimeError(f"dynamic_attention.TARGET_ARCH={da.TARGET_ARCH!r}, expected {EXPECTED_TARGET_ARCH!r}.")
    bench = _load_bench()

    lines, label, needle_kind = load_corpus(args.log_file, args.builtin, args.seed, args.synthetic_lines)
    if args.needle != "auto":
        needle_kind = args.needle
    samples = build_samples(lines, needle_kind, args.num_samples, args.window_lines, args.seed)

    if args.compression_only:
        backend, rows = run_compression_only(da, bench, samples, modes, args)
    else:
        backend, rows = run_model(da, bench, samples, modes, args)

    print("=" * 96)
    print("dynamic_attention REAL-LOG Benchmark (AMD ROCm gfx1103 / gfx1200 | Native SDPA)")
    print("=" * 96)
    print(f"Corpus: {label} ({len(lines)} lines) | needle={needle_kind} | samples={len(samples)} "
          f"window_lines={args.window_lines} | Backend: {backend}")
    if not args.compression_only:
        print(f"Model: {args.model}" + (f" + {args.adapter_path}" if args.adapter_path else "")
              + f" | decode={args.max_new_tokens}")
    print()
    print(format_table(rows))
    print("=" * 96)

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "corpus": label, "corpus_lines": len(lines), "needle_kind": needle_kind, "backend": backend,
            "model": None if args.compression_only else args.model, "adapter_path": args.adapter_path,
            "window_lines": args.window_lines, "num_samples": len(samples),
            "max_new_tokens": args.max_new_tokens, "results": [asdict(r) for r in rows],
        }, indent=2) + "\n", encoding="utf-8")
        print(f"[saved] JSON report written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
