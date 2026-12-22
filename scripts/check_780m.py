#!/usr/bin/env python3
"""One-command AMD ROCm smoke test for dynamic_attention (780M gfx1103 & RX 9060 XT gfx1200).

Checks:
1. ``dynamic_attention.TARGET_ARCH == "gfx1103"`` and ``SUPPORTED_ARCHS`` exports.
2. PyTorch ROCm availability (``torch.version.hip is not None``) and supported
   ``gcnArchName`` detection (``gfx1103`` Radeon 780M or ``gfx1200`` Radeon RX
   9060 XT), explicitly rejecting non-ROCm NVIDIA CUDA runtimes.
3. Host RAM (via ``/proc/meminfo`` / ``os.sysconf``) and HIP VRAM / UMA memory.
4. Macro compression, lossless decompression, mid-tag streaming decompression,
   and ``da.apply(...)`` + ``experimental_output_fold=True`` with a tiny
   self-contained native SDPA model (zero model weight downloads).

Usage:
    # Auto-detect supported AMD ROCm GPU (780M gfx1103 or RX 9060 XT gfx1200):
    python3 scripts/check_780m.py

    # Require specifically Radeon RX 9060 XT (gfx1200):
    python3 scripts/check_9060xt.py
    python3 scripts/check_780m.py --arch gfx1200

    # On CPU-only CI/devbox:
    python3 scripts/check_780m.py --allow-cpu
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when running `python3 scripts/check_780m.py` directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

EXPECTED_TARGET_ARCH = "gfx1103"
SUPPORTED_ARCHS: tuple[str, ...] = ("gfx1103", "gfx1200")
ARCH_DISPLAY_NAMES: dict[str, str] = {
    "gfx1103": "AMD Radeon 780M (RDNA 3 UMA)",
    "gfx1200": "AMD Radeon RX 9060 XT (RDNA 4 GDDR6)",
}


def read_host_memory_bytes() -> dict[str, int | None]:
    """Read host RAM stats from /proc/meminfo with os.sysconf fallback."""
    mem_total: int | None = None
    mem_available: int | None = None
    mem_free: int | None = None

    proc_meminfo = Path("/proc/meminfo")
    if proc_meminfo.is_file():
        try:
            for line in proc_meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    mem_total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    mem_available = int(line.split()[1]) * 1024
                elif line.startswith("MemFree:"):
                    mem_free = int(line.split()[1]) * 1024
        except (OSError, ValueError):
            pass

    if mem_total is None and hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            if page_size > 0 and phys_pages > 0:
                mem_total = page_size * phys_pages
        except (OSError, ValueError):
            pass

    return {
        "total_bytes": mem_total,
        "available_bytes": mem_available,
        "free_bytes": mem_free,
    }


def _fmt_gib(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown"
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def inspect_rocm_environment(
    device_index: int = 0,
    expected_arch: str = "auto",
) -> dict[str, Any]:
    """Inspect PyTorch, ROCm HIP, and gfx1103/gfx1200 device properties safely.

    Strictly gates all ``torch.cuda.*`` device queries on
    ``torch.version.hip is not None`` (and explicitly reports non-ROCm NVIDIA
    CUDA as unsupported rather than falling back to it).
    """
    import dynamic_attention as da

    if not isinstance(expected_arch, str):
        raise ValueError(
            f"Unsupported expected_arch {expected_arch!r}. "
            f"Expected 'auto' or one of {', '.join(SUPPORTED_ARCHS)}."
        )
    expected_arch = expected_arch.strip().lower()
    if expected_arch not in ("auto", *SUPPORTED_ARCHS):
        raise ValueError(
            f"Unsupported expected_arch {expected_arch!r}. "
            f"Expected 'auto' or one of {', '.join(SUPPORTED_ARCHS)}."
        )

    allowed_archs = SUPPORTED_ARCHS if expected_arch == "auto" else (expected_arch,)
    vram_16gb_min_gib = float(getattr(da, "RX_9060_XT_16GB_MIN_GIB", 10.0))

    info: dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "hip_version": None,
        "rocm_available": False,
        "nvidia_cuda_detected": False,
        "expected_arch": expected_arch,
        "allowed_archs": list(allowed_archs),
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
        "status": "cpu_only",
        "message": "",
    }

    try:
        import torch
    except ImportError:
        info["status"] = "torch_missing"
        info["message"] = (
            "PyTorch is not installed. Install PyTorch ROCm for AMD Radeon 780M "
            "(gfx1103) or AMD Radeon RX 9060 XT (gfx1200)."
        )
        return info

    info["torch_installed"] = True
    info["torch_version"] = str(getattr(torch, "__version__", "unknown"))
    hip_version = da._get_hip_version(torch)
    info["hip_version"] = hip_version

    if hip_version is None:
        # Non-ROCm PyTorch build: check if an unsupported NVIDIA CUDA device is present.
        cuda_mod = getattr(torch, "cuda", None)
        if cuda_mod is not None and cuda_mod.is_available():
            info["nvidia_cuda_detected"] = True
            info["status"] = "unsupported_nvidia_cuda"
            info["message"] = (
                "UNSUPPORTED: NVIDIA CUDA detected (torch.version.hip is None). "
                "dynamic_attention targets AMD Radeon 780M (gfx1103) and RX 9060 XT "
                "(gfx1200) via PyTorch ROCm ONLY."
            )
        else:
            info["status"] = "cpu_only"
            info["message"] = (
                "CPU-only PyTorch build detected (torch.version.hip is None; no ROCm GPU)."
            )
        return info

    # Strictly gated on verified non-empty torch.version.hip: query HIP device via ROCm layer.
    if not torch.cuda.is_available():
        info["status"] = "rocm_no_device"
        info["message"] = (
            f"PyTorch ROCm {hip_version} installed, but no HIP GPU is visible."
        )
        return info

    info["rocm_available"] = True
    count = int(torch.cuda.device_count())
    info["device_count"] = count
    if device_index < 0 or device_index >= count:
        info["status"] = "rocm_invalid_index"
        info["message"] = (
            f"Requested HIP device index {device_index} out of range (count={count})."
        )
        return info

    props = torch.cuda.get_device_properties(device_index)
    name = str(getattr(props, "name", "unknown"))
    gcn_arch = str(getattr(props, "gcnArchName", ""))
    total_mem = da._parse_positive_memory_bytes(getattr(props, "total_memory", None))
    free_mem: int | None = None
    try:
        free_b, total_b = torch.cuda.mem_get_info(device_index)
        if (
            isinstance(free_b, (int, float))
            and not isinstance(free_b, bool)
            and math.isfinite(free_b)
            and free_b >= 0
        ):
            free_mem = int(free_b)
        parsed_total_b = da._parse_positive_memory_bytes(total_b)
        if parsed_total_b is not None:
            total_mem = parsed_total_b
    except Exception:
        pass

    info["device_name"] = name
    info["gcn_arch_name"] = gcn_arch
    info["device_memory_total_bytes"] = total_mem
    info["device_memory_free_bytes"] = free_mem

    detected_arch = da.match_supported_arch(gcn_arch)
    if detected_arch == "gfx1103":
        info["gfx1103_detected"] = True
    elif detected_arch == "gfx1200":
        info["gfx1200_detected"] = True

    matched = detected_arch if detected_arch in allowed_archs else None
    if matched is not None:
        info["matched_arch"] = matched
        info["target_arch_detected"] = True
        info["status"] = f"rocm_{matched}_ok"
        label = ARCH_DISPLAY_NAMES.get(matched, matched)
        info["message"] = (
            f"{label} ({gcn_arch}) verified on PyTorch ROCm {hip_version}."
        )
        if matched == "gfx1200" and total_mem is not None:
            gib = total_mem / (1024 ** 3)
            if gib < vram_16gb_min_gib:
                info["vram_note"] = (
                    f"Detected ~{gib:.1f} GiB VRAM on gfx1200 (8 GB model, or older ROCm "
                    "build capping 16 GB RX 9060 XT at ~8 GiB; ROCm 7.2+ recommended for 16 GB)."
                )
            else:
                info["vram_note"] = f"Full discrete GDDR6 VRAM detected (~{gib:.1f} GiB)."
    else:
        info["status"] = "rocm_wrong_arch"
        expected_str = "/".join(allowed_archs)
        info["message"] = (
            f"ROCm device '{name}' has gcnArchName='{gcn_arch}', which does not match "
            f"supported target '{expected_str}'."
        )

    return info


def run_compressor_and_stream_checks(da: Any) -> dict[str, Any]:
    """Verify macro tokens, mad/safe compression, lossless round-trip, and streaming."""
    special_tokens = da.get_special_tokens(max_macros=8)
    expected_prefix = ["<DEF_0>", "<END_DEF_0>", "<SYM_0>"]
    for tok in expected_prefix:
        if tok not in special_tokens:
            raise AssertionError(f"Expected macro special token {tok!r} in get_special_tokens().")

    repeated_line = "[2026-12-21T12:00:00Z] NODE=radeon-780m STATUS=OK temp_c=54.2\n"
    needle_line = "[2026-12-21T12:00:19Z] NODE=radeon-780m STATUS=ERROR code=ERR_780M_CHECK\n"
    sample = (repeated_line * 14) + needle_line + (repeated_line * 14)

    compressed_mad = da.compress(sample, mode="mad")
    restored_mad = da.decompress(compressed_mad)
    if restored_mad != sample:
        raise AssertionError("mode='mad' compress -> decompress round-trip mismatch!")
    if len(compressed_mad) >= len(sample):
        raise AssertionError(
            f"Expected mode='mad' to shrink repetitive sample "
            f"(raw={len(sample)}, compressed={len(compressed_mad)})."
        )

    compressed_safe = da.compress(sample, mode="safe")
    restored_safe = da.decompress(compressed_safe)
    if restored_safe != sample:
        raise AssertionError("mode='safe' compress -> decompress round-trip mismatch!")

    # Chunk at 3 characters to force splits inside <DEF_0>, <END_DEF_0>, and <SYM_0>.
    chunks = [compressed_mad[i : i + 3] for i in range(0, len(compressed_mad), 3)]
    streamed = "".join(da.decompress_stream(chunks))
    if streamed != sample:
        raise AssertionError("decompress_stream() mid-tag chunking round-trip mismatch!")

    return {
        "special_tokens_count": len(special_tokens),
        "raw_chars": len(sample),
        "mad_chars": len(compressed_mad),
        "safe_chars": len(compressed_safe),
        "mad_reduction_pct": round((1.0 - len(compressed_mad) / len(sample)) * 100.0, 2),
        "stream_roundtrip_ok": True,
        "sample_compressed_mad": compressed_mad,
        "sample_raw": sample,
    }


def _verify_output_fold_on_model(
    patched_model: Any,
    compressed_text: str,
    expected_raw: str,
) -> str:
    """Verify experimental_output_fold helpers and EOS dict cleanup on the patched model."""
    fold_stream = getattr(patched_model, "fold_output_stream", None)
    if callable(fold_stream):
        chunks = [compressed_text[i : i + 4] for i in range(0, len(compressed_text), 4)]
        out = "".join(fold_stream(chunks))
        if out != expected_raw:
            raise AssertionError("Patched model.fold_output_stream() returned mismatched text.")
        decompressor = getattr(patched_model, "_last_output_fold_decompressor", None)
        if decompressor is not None:
            if not getattr(decompressor, "is_closed", False):
                raise AssertionError("Expected stream decompressor to be closed at EOS.")
            if getattr(decompressor, "active_macros", None) != {}:
                raise AssertionError("Expected temporary macro dict to be dropped at EOS.")

        fold_text = getattr(patched_model, "fold_output_text", None)
        if callable(fold_text) and fold_text(compressed_text) != expected_raw:
            raise AssertionError("Patched model.fold_output_text() returned mismatched text.")
        return "fold_output_stream() + EOS dict cleanup verified"

    raise AssertionError(
        "da.apply(..., experimental_output_fold=True) did not attach fold_output_stream()."
    )


def run_sdpa_forward_check(
    da: Any,
    rocm_info: dict[str, Any],
    device_index: int,
    compressed_text: str,
    expected_raw: str,
) -> dict[str, Any]:
    """Run da.apply() and a tiny native PyTorch SDPA forward pass (zero downloads)."""
    if not rocm_info["torch_installed"]:
        # Lightweight pure-Python dummy model check when PyTorch is not installed.
        class _DummyConfig:
            _attn_implementation = "eager"

        class _DummyModel:
            def __init__(self) -> None:
                self.config = _DummyConfig()

        dummy = _DummyModel()
        apply_target = rocm_info.get("matched_arch") or da.TARGET_ARCH
        patched = da.apply(
            dummy,
            mode="mad",
            experimental_output_fold=True,
            namespace="apply.iloveattention.true",
            target_arch=apply_target,
        )
        fold_status = _verify_output_fold_on_model(patched, compressed_text, expected_raw)
        return {
            "backend": "dummy-no-torch",
            "device": "none (torch not installed)",
            "matched_arch": rocm_info.get("matched_arch"),
            "sdpa_forward_ran": False,
            "attn_implementation": getattr(patched.config, "_attn_implementation", None),
            "output_fold_check": fold_status,
        }

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _TinyConfig:
        def __init__(self) -> None:
            self._attn_implementation = "sdpa"
            self.hidden_size = 64
            self.num_attention_heads = 4

    class _TinySDPAModel(nn.Module):
        """Self-contained tiny causal SDPA block requiring zero downloads."""

        def __init__(self, vocab_size: int = 256, d_model: int = 64, n_heads: int = 4) -> None:
            super().__init__()
            self.config = _TinyConfig()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.embed_tokens = nn.Embedding(vocab_size, d_model)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            bsz, seq_len = input_ids.shape
            x = self.embed_tokens(input_ids)
            q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            return self.lm_head(self.o_proj(attn_out))

    # Strictly choose HIP device ONLY when a verified ROCm target GPU is detected.
    if rocm_info.get("target_arch_detected") and da._get_hip_version(torch) is not None:
        device = torch.device(f"cuda:{device_index}")
        backend = "pytorch-rocm-sdpa"
        dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        backend = "pytorch-cpu-sdpa"
        dtype = torch.float32

    apply_target = rocm_info.get("matched_arch") or da.TARGET_ARCH
    torch.manual_seed(42)
    model = _TinySDPAModel().to(device=device, dtype=dtype)
    model = da.apply(
        model,
        mode="mad",
        experimental_output_fold=True,
        namespace="apply.iloveattention.true",
        target_arch=apply_target,
    )

    sample_ids = torch.randint(0, 256, (1, 32), device=device, dtype=torch.long)
    with torch.no_grad():
        logits = model(sample_ids)
    if device.type != "cpu" and da._get_hip_version(torch) is not None:
        torch.cuda.synchronize(device)

    if tuple(logits.shape) != (1, 32, 256):
        raise AssertionError(f"Unexpected logits shape: {tuple(logits.shape)}")
    if not bool(torch.isfinite(logits).all().item()):
        raise AssertionError("Non-finite values produced by tiny SDPA forward pass!")

    fold_status = _verify_output_fold_on_model(model, compressed_text, expected_raw)

    # Also validate mode="safe" attachment on a fresh model instance.
    safe_model = da.apply(
        _TinySDPAModel(),
        mode="safe",
        experimental_output_fold=False,
        target_arch=apply_target,
    )
    safe_attn = getattr(safe_model.config, "_attn_implementation", None)

    return {
        "backend": backend,
        "device": str(device),
        "matched_arch": rocm_info.get("matched_arch"),
        "dtype": str(dtype),
        "sdpa_forward_ran": True,
        "output_shape": list(logits.shape),
        "attn_implementation": getattr(model.config, "_attn_implementation", None),
        "safe_mode_attn_implementation": safe_attn,
        "output_fold_check": fold_status,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "One-command smoke test for dynamic_attention on AMD Radeon 780M (gfx1103) "
            "and AMD Radeon RX 9060 XT (gfx1200) via PyTorch ROCm + native SDPA."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["auto", *SUPPORTED_ARCHS],
        default="auto",
        help=(
            "Required AMD ROCm target architecture ('auto' accepts gfx1103 or gfx1200; "
            "pass 'gfx1103' for 780M only or 'gfx1200' for RX 9060 XT only)."
        ),
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help=(
            "Allow passing on CPU-only hosts (CI/devbox) while still reporting "
            "ROCm gfx1103/gfx1200 status (NVIDIA CUDA is always rejected)."
        ),
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="ROCm HIP device index to probe.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Emit machine-readable JSON summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    import dynamic_attention as da

    target_arch = getattr(da, "TARGET_ARCH", None)
    arch_ok = target_arch == EXPECTED_TARGET_ARCH
    if not arch_ok:
        raise RuntimeError(
            f"dynamic_attention.TARGET_ARCH={target_arch!r}, expected {EXPECTED_TARGET_ARCH!r}"
        )

    supported_archs = tuple(getattr(da, "SUPPORTED_ARCHS", ()))
    supported_ok = set(SUPPORTED_ARCHS).issubset(set(supported_archs))
    if not supported_ok:
        raise RuntimeError(
            f"dynamic_attention.SUPPORTED_ARCHS={supported_archs!r}, "
            f"expected at least {SUPPORTED_ARCHS!r}"
        )

    host_mem = read_host_memory_bytes()
    rocm_info = inspect_rocm_environment(
        device_index=args.device_index,
        expected_arch=args.arch,
    )
    comp_info = run_compressor_and_stream_checks(da)
    sdpa_info = run_sdpa_forward_check(
        da,
        rocm_info=rocm_info,
        device_index=args.device_index,
        compressed_text=comp_info["sample_compressed_mad"],
        expected_raw=comp_info["sample_raw"],
    )

    hardware_ok = bool(rocm_info["target_arch_detected"])
    passed = (
        arch_ok
        and supported_ok
        and (hardware_ok or (args.allow_cpu and not rocm_info["nvidia_cuda_detected"]))
    )

    # Strip large sample strings from report payload.
    comp_summary = {
        k: v for k, v in comp_info.items() if k not in ("sample_compressed_mad", "sample_raw")
    }
    report = {
        "passed": passed,
        "allow_cpu": bool(args.allow_cpu),
        "target_arch": target_arch,
        "supported_archs": list(supported_archs),
        "requested_arch": args.arch,
        "matched_arch": rocm_info["matched_arch"],
        "hardware_target_ok": hardware_ok,
        "hardware_gfx1103_ok": bool(rocm_info["gfx1103_detected"]),
        "hardware_gfx1200_ok": bool(rocm_info["gfx1200_detected"]),
        "rocm": rocm_info,
        "host_memory": host_mem,
        "compressor_check": comp_summary,
        "sdpa_apply_check": sdpa_info,
    }

    if args.output_json:
        print(json.dumps(report, indent=2))
    else:
        effective_arch = rocm_info["matched_arch"] or (args.arch if args.arch != "auto" else None)
        if effective_arch == "gfx1200":
            banner_title = "dynamic_attention AMD Radeon RX 9060 XT (gfx1200) Smoke Check"
            target_label = "AMD Radeon RX 9060 XT (gfx1200)"
        elif effective_arch == "gfx1103":
            banner_title = "dynamic_attention AMD Radeon 780M (gfx1103) Smoke Check"
            target_label = "AMD Radeon 780M (gfx1103)"
        else:
            banner_title = "dynamic_attention AMD ROCm (780M gfx1103 / RX 9060 XT gfx1200) Smoke Check"
            target_label = "AMD Radeon 780M (gfx1103) / RX 9060 XT (gfx1200)"

        print("=" * 72)
        print(banner_title)
        print("=" * 72)
        print(f"[PASS] TARGET_ARCH         : {target_arch}")
        print(f"[PASS] SUPPORTED_ARCHS     : {', '.join(supported_archs)}")
        hw_tag = (
            "PASS"
            if hardware_ok
            else ("WARN" if (args.allow_cpu and not rocm_info["nvidia_cuda_detected"]) else "FAIL")
        )
        rocm_label = f"ROCm Target ({args.arch})".ljust(20)
        print(f"[{hw_tag}] {rocm_label}: {rocm_info['message']}")
        if rocm_info["torch_installed"]:
            print(
                f"       PyTorch / HIP       : torch={rocm_info['torch_version']} | "
                f"hip={rocm_info['hip_version'] or 'None'}"
            )
        if rocm_info["rocm_available"]:
            print(
                f"       HIP Device / Arch   : {rocm_info['device_name']} | "
                f"gcnArchName={rocm_info['gcn_arch_name']}"
            )
            if rocm_info["matched_arch"] == "gfx1103":
                print(
                    f"       HIP/UMA Memory      : total={_fmt_gib(rocm_info['device_memory_total_bytes'])} | "
                    f"free={_fmt_gib(rocm_info['device_memory_free_bytes'])} (UMA shares host RAM)"
                )
            elif rocm_info["matched_arch"] == "gfx1200":
                print(
                    f"       HIP/GDDR6 VRAM      : total={_fmt_gib(rocm_info['device_memory_total_bytes'])} | "
                    f"free={_fmt_gib(rocm_info['device_memory_free_bytes'])} (discrete GDDR6)"
                )
                if rocm_info["vram_note"]:
                    print(f"       VRAM Note           : {rocm_info['vram_note']}")
            else:
                print(
                    f"       HIP Device Memory   : total={_fmt_gib(rocm_info['device_memory_total_bytes'])} | "
                    f"free={_fmt_gib(rocm_info['device_memory_free_bytes'])}"
                )
        print(
            f"[INFO] Host RAM            : total={_fmt_gib(host_mem['total_bytes'])} | "
            f"available={_fmt_gib(host_mem['available_bytes'])}"
        )
        print(
            f"[PASS] Compressor & Stream : raw={comp_summary['raw_chars']} chars -> "
            f"mad={comp_summary['mad_chars']} chars (-{comp_summary['mad_reduction_pct']}%), "
            f"safe={comp_summary['safe_chars']} chars | lossless stream OK"
        )
        sdpa_tag = "PASS" if sdpa_info["sdpa_forward_ran"] else "INFO"
        print(
            f"[{sdpa_tag}] da.apply() + SDPA   : backend={sdpa_info['backend']} | "
            f"device={sdpa_info['device']} | attn={sdpa_info['attn_implementation']} | "
            f"{sdpa_info['output_fold_check']}"
        )
        print("=" * 72)
        if passed and hardware_ok:
            print(f"RESULT: PASS ({target_label} ROCm + native SDPA ready)")
        elif passed:
            print(f"RESULT: PASS (--allow-cpu mode; ROCm {target_label} not present on this host)")
        elif rocm_info["nvidia_cuda_detected"]:
            print(
                f"RESULT: FAIL (NVIDIA CUDA is unsupported; {target_label} via PyTorch ROCm is required)"
            )
        else:
            print(
                f"RESULT: FAIL ({target_label} via PyTorch ROCm is required; "
                "use --allow-cpu for CPU-only CI)"
            )

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
