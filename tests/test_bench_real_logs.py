"""CPU-only tests for scripts/bench_real_logs.py (no model / GPU required)."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "bench_real_logs.py"
_spec = importlib.util.spec_from_file_location("bench_real_logs", _PATH)
brl = importlib.util.module_from_spec(_spec)
import sys
sys.modules["bench_real_logs"] = brl
_spec.loader.exec_module(brl)


def test_samples_contain_hidden_needle_once():
    lines, _, kind = brl.load_corpus(None, "journal", 1, 500)
    samples = brl.build_samples(lines, kind, 4, 100, 1)
    assert len(samples) == 4
    for s in samples:
        assert s.raw_prompt.count(s.needle) == 1


def test_compression_only_is_lossless(capsys):
    assert brl.main(["--builtin", "build", "--compression-only", "--num-samples", "2", "--window-lines", "60"]) == 0
    out = capsys.readouterr().out
    assert "100%" in out and "mad" in out and "safe" in out


def test_log_file_directory_symbol_needle(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n" * 30)
    lines, _, kind = brl.load_corpus(str(tmp_path), "journal", 1, 10)
    assert kind == "symbol" and lines[0].startswith("=== a.py")
