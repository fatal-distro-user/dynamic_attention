"""Deterministic LZW/BPE-style macro compressor and streaming decompressor.

Implements v1 text macro compression using 0-indexed special tokens:
- Definition start: ``<DEF_k>``
- Definition end: ``<END_DEF_k>``
- Reference symbol: ``<SYM_k>``

Only macros that strictly satisfy break-even length and token-overhead
thresholds are emitted. Streaming decompression handles arbitrary chunk
boundaries (including mid-tag splits) and explicitly drops the temporary
macro dictionary at end-of-stream.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

DEFAULT_MAX_MACROS = 64
VALID_MODES = ("mad", "safe")

# Matches canonical non-negative integer macro IDs (0, 1, 2, ..., no leading zeros).
_TAG_FULL_RE = re.compile(
    r"^<(?:(?P<esc>(?:ESC_)+))?(?P<kind>DEF|END_DEF|SYM)_(?P<id>0|[1-9]\d*)>$"
)
# Matches literal macro-like tags (or already-escaped forms) in raw input so
# round-tripping raw text containing literal `<DEF_0>` / `<SYM_0>` is lossless.
_LITERAL_TAG_OR_ESC_RE = re.compile(
    r"<((?:ESC_)*(?:DEF|END_DEF|SYM)_(?:0|[1-9]\d*))>"
)
# Lightweight deterministic token estimator for break-even economics.
_TOKEN_EST_RE = re.compile(r"\w+|[^\w\s]|\n")

_MAX_ID_DIGITS = 10
_MAX_SEEDS_PER_ROUND = 256


@dataclass(frozen=True)
class CompressionThresholds:
    """Break-even and eligibility thresholds for a compression mode."""

    mode: str
    min_pattern_len: int
    min_repeats: int
    min_char_savings: int
    min_token_savings: int
    max_pattern_len: int = 1024


MODE_THRESHOLDS: Dict[str, CompressionThresholds] = {
    "mad": CompressionThresholds(
        mode="mad",
        min_pattern_len=12,
        min_repeats=2,
        min_char_savings=1,
        min_token_savings=1,
        max_pattern_len=1024,
    ),
    "safe": CompressionThresholds(
        mode="safe",
        min_pattern_len=24,
        min_repeats=3,
        min_char_savings=16,
        min_token_savings=4,
        max_pattern_len=1024,
    ),
}


def validate_mode(mode: str) -> str:
    """Validate and return the compression mode ('mad' or 'safe')."""
    if not isinstance(mode, str) or mode not in MODE_THRESHOLDS:
        raise ValueError(
            f"Invalid compression mode {mode!r}; expected one of {VALID_MODES}."
        )
    return mode


def get_special_tokens(max_macros: int = DEFAULT_MAX_MACROS) -> List[str]:
    """Return the ordered list of 0-indexed macro special tokens.

    For each ``k`` in ``0 .. max_macros - 1``, emits:
    ``<DEF_k>``, ``<END_DEF_k>``, ``<SYM_k>``.
    """
    if not isinstance(max_macros, int) or isinstance(max_macros, bool) or max_macros < 0:
        raise ValueError(f"max_macros must be a non-negative integer, got {max_macros!r}.")
    tokens: List[str] = []
    for k in range(max_macros):
        tokens.append(f"<DEF_{k}>")
        tokens.append(f"<END_DEF_{k}>")
        tokens.append(f"<SYM_{k}>")
    return tokens


def estimate_token_count(text: str) -> int:
    """Deterministically estimate LLM token count for break-even scoring."""
    if not text:
        return 0
    regex_tokens = len(_TOKEN_EST_RE.findall(text))
    char_approx = (len(text) + 3) // 4
    return max(1, regex_tokens, char_approx)


def _common_prefix(a: str, b: str) -> str:
    """Return the longest common prefix of two strings."""
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return a[:i]


def _primitive_period(pattern: str) -> str:
    """Return the shortest string ``u`` such that ``pattern == u * m`` (``m >= 1``)."""
    if not pattern:
        return pattern
    idx = (pattern + pattern).find(pattern, 1)
    if 0 < idx < len(pattern):
        return pattern[:idx]
    return pattern


def _escape_literal_tags(text: str) -> str:
    """Escape literal macro tags in raw text so compression is 100% lossless."""
    if "<" not in text or not _LITERAL_TAG_OR_ESC_RE.search(text):
        return text
    return _LITERAL_TAG_OR_ESC_RE.sub(r"<ESC_\1>", text)


def _is_valid_tag_prefix(buf: str) -> bool:
    """Return True if ``buf`` (starting with '<', no '>') can still become a valid tag."""
    if not buf or buf[0] != "<":
        return False
    rest = buf[1:]
    if not rest:
        return True

    # Consume zero or more complete "ESC_" prefixes.
    while rest.startswith("ESC_"):
        rest = rest[4:]
        if not rest:
            return True

    # Could `rest` be a partial prefix of "ESC_" or one of the tag kinds?
    prefixes = ("ESC_", "DEF_", "END_DEF_", "SYM_")
    if any(p.startswith(rest) for p in prefixes):
        return True

    # Otherwise `rest` must start with a complete tag kind followed by canonical digits.
    for kind_prefix in ("DEF_", "END_DEF_", "SYM_"):
        if rest.startswith(kind_prefix):
            digits = rest[len(kind_prefix) :]
            if not digits:
                return True
            if len(digits) > _MAX_ID_DIGITS or not digits.isascii() or not digits.isdigit():
                return False
            # Reject leading zeros like "00" or "01".
            if len(digits) > 1 and digits[0] == "0":
                return False
            return True

    return False


class StreamDecompressor:
    """Incremental streaming decompressor for macro-encoded text.

    Handles arbitrary chunk splits (including 1-character chunks and mid-tag
    splits such as ``"<DE"`` + ``"F_0>"``), emits clean human-readable text
    incrementally, and explicitly drops its temporary macro dictionary upon
    ``close()`` / end-of-stream.
    """

    def __init__(self) -> None:
        self._macros: Dict[int, str] = {}
        self._active_defs: List[Tuple[int, List[str]]] = []
        self._pending: str = ""
        self._closed: bool = False

    @property
    def active_macros(self) -> Dict[int, str]:
        """Return a shallow copy of the current temporary macro dictionary."""
        return dict(self._macros)

    @property
    def dictionary_size(self) -> int:
        """Number of macro definitions currently held in memory."""
        return len(self._macros)

    @property
    def is_closed(self) -> bool:
        """Whether the stream has ended and the temporary dictionary was dropped."""
        return self._closed

    def _emit_literal(self, text: str, out: List[str]) -> None:
        if not text:
            return
        out.append(text)
        for _, parts in self._active_defs:
            parts.append(text)

    def _handle_complete_tag(self, tag: str, out: List[str]) -> None:
        match = _TAG_FULL_RE.match(tag)
        if match is None:
            self._emit_literal(tag, out)
            return

        esc = match.group("esc")
        kind = match.group("kind")
        macro_id = int(match.group("id"))

        # Escaped literal tag: strip one leading "ESC_" layer and emit verbatim.
        if esc:
            unescaped = f"<{esc[4:]}{kind}_{macro_id}>"
            self._emit_literal(unescaped, out)
            return

        if kind == "DEF":
            self._active_defs.append((macro_id, []))
        elif kind == "END_DEF":
            # Close the matching open definition (innermost first).
            for idx in range(len(self._active_defs) - 1, -1, -1):
                open_id, parts = self._active_defs[idx]
                if open_id == macro_id:
                    self._active_defs.pop(idx)
                    self._macros[macro_id] = "".join(parts)
                    return
            # Stray <END_DEF_k> with no matching open <DEF_k>: preserve verbatim.
            self._emit_literal(tag, out)
        elif kind == "SYM":
            if macro_id in self._macros:
                self._emit_literal(self._macros[macro_id], out)
            else:
                # Unknown symbol reference: preserve verbatim rather than losing text.
                self._emit_literal(tag, out)

    def feed(self, chunk: str) -> str:
        """Process one incoming text chunk and return clean emitted text."""
        if self._closed:
            raise RuntimeError("Cannot feed chunks into a closed StreamDecompressor.")
        if not chunk:
            return ""

        out: List[str] = []

        # Fast path when no partial tag is buffered and chunk has no '<'.
        if not self._pending and "<" not in chunk:
            self._emit_literal(chunk, out)
            return "".join(out)

        pos = 0
        n = len(chunk)
        while pos < n:
            if not self._pending:
                lt = chunk.find("<", pos)
                if lt == -1:
                    self._emit_literal(chunk[pos:], out)
                    break
                if lt > pos:
                    self._emit_literal(chunk[pos:lt], out)
                self._pending = "<"
                pos = lt + 1
            else:
                ch = chunk[pos]
                pos += 1
                if ch == ">":
                    candidate = self._pending + ">"
                    self._pending = ""
                    self._handle_complete_tag(candidate, out)
                elif _is_valid_tag_prefix(self._pending + ch):
                    self._pending += ch
                else:
                    flushed = self._pending
                    self._pending = ""
                    self._emit_literal(flushed, out)
                    if ch == "<":
                        self._pending = "<"
                    else:
                        self._emit_literal(ch, out)

        return "".join(out)

    def close(self) -> str:
        """Flush any remaining buffered text and explicitly drop the macro dictionary."""
        if self._closed:
            return ""
        out: List[str] = []
        if self._pending:
            flushed = self._pending
            self._pending = ""
            self._emit_literal(flushed, out)
        # Explicitly drop temporary dictionary state at end-of-stream.
        self._macros.clear()
        self._active_defs.clear()
        self._pending = ""
        self._closed = True
        return "".join(out)

    def stream(self, chunks: Iterable[str]) -> Iterator[str]:
        """Yield clean decompressed text incrementally and drop dict at EOS."""
        try:
            for chunk in chunks:
                emitted = self.feed(chunk)
                if emitted:
                    yield emitted
        finally:
            residual = self.close()
            if residual:
                yield residual


class MacroCompressor:
    """Deterministic LZW/BPE-style macro compressor with explicit break-even economics.

    Wraps the first occurrence of each selected repeating substring in
    ``<DEF_k>...<END_DEF_k>`` and replaces subsequent occurrences with
    ``<SYM_k>``.
    """

    def __init__(
        self,
        mode: str = "mad",
        max_macros: int = DEFAULT_MAX_MACROS,
        *,
        min_pattern_len: Optional[int] = None,
        min_repeats: Optional[int] = None,
        min_char_savings: Optional[int] = None,
        min_token_savings: Optional[int] = None,
        max_pattern_len: Optional[int] = None,
    ) -> None:
        self.mode = validate_mode(mode)
        if not isinstance(max_macros, int) or isinstance(max_macros, bool) or max_macros < 0:
            raise ValueError(f"max_macros must be a non-negative integer, got {max_macros!r}.")
        self.max_macros = max_macros

        defaults = MODE_THRESHOLDS[self.mode]
        self.min_pattern_len = (
            defaults.min_pattern_len if min_pattern_len is None else min_pattern_len
        )
        self.min_repeats = defaults.min_repeats if min_repeats is None else min_repeats
        self.min_char_savings = (
            defaults.min_char_savings if min_char_savings is None else min_char_savings
        )
        self.min_token_savings = (
            defaults.min_token_savings if min_token_savings is None else min_token_savings
        )
        self.max_pattern_len = (
            defaults.max_pattern_len if max_pattern_len is None else max_pattern_len
        )

        if self.min_pattern_len < 1:
            raise ValueError("min_pattern_len must be >= 1.")
        if self.min_repeats < 2:
            raise ValueError("min_repeats must be >= 2.")
        if self.max_pattern_len < self.min_pattern_len:
            raise ValueError("max_pattern_len must be >= min_pattern_len.")

        # Exposed for observability/testing of streaming dictionary cleanup.
        self.last_stream_decompressor: Optional[StreamDecompressor] = None

    @staticmethod
    def compute_savings(
        pattern: str, repeat_count: int, macro_id: int = 0
    ) -> Tuple[int, int]:
        """Compute ``(char_savings, est_token_savings)`` after wrapper tag overhead.

        Original character cost: ``repeat_count * len(pattern)``.
        Compressed character cost:
        ``len(<DEF_k>) + len(pattern) + len(<END_DEF_k>) + (repeat_count - 1) * len(<SYM_k>)``.

        Estimated token cost treats ``<DEF_k>``, ``<END_DEF_k>``, and ``<SYM_k>``
        as 1 special token each:
        ``token_savings = (repeat_count - 1) * (est_tokens - 1) - 2``.
        """
        if repeat_count < 2 or not pattern:
            return (-1, -1)

        pat_len = len(pattern)
        def_open_len = len(f"<DEF_{macro_id}>")
        def_close_len = len(f"<END_DEF_{macro_id}>")
        sym_len = len(f"<SYM_{macro_id}>")

        original_chars = repeat_count * pat_len
        compressed_chars = (
            def_open_len + pat_len + def_close_len + (repeat_count - 1) * sym_len
        )
        char_savings = original_chars - compressed_chars

        est_tokens = estimate_token_count(pattern)
        token_savings = (repeat_count - 1) * (est_tokens - 1) - 2
        return (char_savings, token_savings)

    def _meets_thresholds(
        self, pattern: str, repeat_count: int, macro_id: int
    ) -> Tuple[bool, int, int]:
        if len(pattern) < self.min_pattern_len or repeat_count < self.min_repeats:
            return (False, -1, -1)
        char_savings, token_savings = self.compute_savings(
            pattern, repeat_count, macro_id
        )
        ok = (
            char_savings >= self.min_char_savings
            and token_savings >= self.min_token_savings
        )
        return (ok, char_savings, token_savings)

    def _collect_candidates(self, lit_segs: Sequence[str]) -> set[str]:
        """Deterministically discover repeating candidate substrings across literal segments."""
        min_len = self.min_pattern_len
        min_rep = self.min_repeats
        max_len = self.max_pattern_len
        candidates: set[str] = set()

        # 1. Exact repeated lines (with and without trailing newline).
        line_counts: Counter[str] = Counter()
        stripped_line_counts: Counter[str] = Counter()
        for seg in lit_segs:
            if "\n" not in seg:
                continue
            for line in seg.splitlines(keepends=True):
                if len(line) >= min_len:
                    line_counts[line] += 1
                stripped = line.rstrip("\r\n")
                if len(stripped) >= min_len and stripped != line:
                    stripped_line_counts[stripped] += 1

        for line, cnt in line_counts.items():
            if cnt >= min_rep and len(line) <= max_len:
                candidates.add(line)
        for line, cnt in stripped_line_counts.items():
            if cnt >= min_rep and len(line) <= max_len:
                candidates.add(line)

        # 2. Seeded left-maximal suffix-bucket extension (LZW/BPE-style mining).
        seed_occ: Dict[str, List[Tuple[int, int]]] = {}
        for seg_idx, seg in enumerate(lit_segs):
            limit = len(seg) - min_len + 1
            if limit <= 0:
                continue
            for pos in range(limit):
                seed = seg[pos : pos + min_len]
                bucket = seed_occ.get(seed)
                if bucket is None:
                    seed_occ[seed] = [(seg_idx, pos)]
                else:
                    bucket.append((seg_idx, pos))

        # Keep only repeating seeds that are left-maximal.
        left_max_seeds: List[Tuple[int, str, List[Tuple[int, int]]]] = []
        for seed, occs in seed_occ.items():
            if len(occs) < min_rep:
                continue
            first_si, first_pos = occs[0]
            if first_pos > 0:
                prev_ch = lit_segs[first_si][first_pos - 1]
                all_same_prev = True
                for si, pos in occs[1:]:
                    if pos == 0 or lit_segs[si][pos - 1] != prev_ch:
                        all_same_prev = False
                        break
                if all_same_prev:
                    continue
            left_max_seeds.append((len(occs), seed, occs))

        # Deterministic priority ordering for worst-case bounded scan.
        left_max_seeds.sort(key=lambda item: (-item[0], item[1]))
        for _, seed, occs in left_max_seeds[:_MAX_SEEDS_PER_ROUND]:
            candidates.add(seed)
            slice_counts: Counter[str] = Counter(
                lit_segs[si][pos : pos + max_len] for si, pos in occs
            )
            sorted_slices = sorted(slice_counts.items())

            # Any identical full right-context occurring >= min_rep times is a candidate.
            for s, cnt in sorted_slices:
                if cnt >= min_rep and len(s) >= min_len:
                    candidates.add(s)

            # Adjacent LCPs in sorted order capture every maximal right-extension.
            for i in range(len(sorted_slices) - 1):
                lcp = _common_prefix(sorted_slices[i][0], sorted_slices[i + 1][0])
                if len(lcp) >= min_len:
                    candidates.add(lcp)

        # 3. Add primitive periods and newline-aligned trims for cleaner semantic units.
        extra: List[str] = []
        for cand in candidates:
            prim = _primitive_period(cand)
            if len(prim) < len(cand) and len(prim) >= min_len:
                extra.append(prim)
            if "\n" in cand:
                last_nl = cand.rfind("\n")
                if last_nl + 1 >= min_len and last_nl + 1 < len(cand):
                    extra.append(cand[: last_nl + 1])
                first_nl = cand.find("\n")
                after_nl = cand[first_nl + 1 :]
                if len(after_nl) >= min_len:
                    extra.append(after_nl)
        candidates.update(extra)
        return candidates

    def _find_best_candidate(
        self, segments: Sequence[Tuple[bool, str]], macro_id: int
    ) -> Optional[str]:
        """Select the highest-value repeating pattern meeting break-even thresholds."""
        lit_segs = [
            text
            for is_lit, text in segments
            if is_lit and len(text) >= self.min_pattern_len
        ]
        if not lit_segs:
            return None

        candidates = self._collect_candidates(lit_segs)
        if not candidates:
            return None

        # Precompute exact non-overlapping counts and validity for all candidates.
        valid: Dict[str, Tuple[int, int, int]] = {}  # pat -> (token_sav, char_sav, count)
        for cand in candidates:
            count = sum(seg.count(cand) for seg in lit_segs)
            ok, char_sav, token_sav = self._meets_thresholds(cand, count, macro_id)
            if ok:
                valid[cand] = (token_sav, char_sav, count)

        if not valid:
            return None

        best_pattern: Optional[str] = None
        best_key: Optional[Tuple[int, int, int, int, str]] = None

        for cand in sorted(valid):
            # Prefer atomic primitive period over redundant self-multiples (u * m)
            # whenever the primitive period itself passes all break-even checks.
            prim = _primitive_period(cand)
            if len(prim) < len(cand) and prim in valid:
                continue

            token_sav, char_sav, count = valid[cand]
            # Maximize token savings, then char savings, then repeat count, then shorter
            # atomic length; deterministic tie-break on pattern text.
            score_key = (token_sav, char_sav, count, -len(cand), cand)
            if best_key is None or score_key > best_key:
                best_key = score_key
                best_pattern = cand

        return best_pattern

    @staticmethod
    def _initial_segments(working: str) -> List[Tuple[bool, str]]:
        """Split escaped text into literal segments and protected `<ESC_...>` tokens."""
        if "<ESC_" not in working:
            return [(True, working)]

        segments: List[Tuple[bool, str]] = []
        last = 0
        for match in _LITERAL_TAG_OR_ESC_RE.finditer(working):
            start, end = match.span()
            if start > last:
                segments.append((True, working[last:start]))
            segments.append((False, match.group(0)))
            last = end
        if last < len(working):
            segments.append((True, working[last:]))
        return segments

    @staticmethod
    def _apply_macro(
        segments: Sequence[Tuple[bool, str]], pattern: str, slot_id: int
    ) -> List[Tuple[bool, str]]:
        """Replace first occurrence with DEF placeholder and rest with SYM placeholder."""
        # Use tagged segments: (False, ("DEF", slot_id, pattern)) / ("SYM", slot_id)
        # Encoded as structured tuples via internal token markers until final renumber.
        new_segments: List[Tuple[bool, str]] = []
        seen_first = False
        pat_len = len(pattern)

        for is_lit, text in segments:
            if not is_lit or pattern not in text:
                new_segments.append((is_lit, text))
                continue

            pos = 0
            while True:
                idx = text.find(pattern, pos)
                if idx == -1:
                    if pos < len(text):
                        new_segments.append((True, text[pos:]))
                    break
                if idx > pos:
                    new_segments.append((True, text[pos:idx]))
                if not seen_first:
                    new_segments.append((False, f"<DEF_{slot_id}>{pattern}<END_DEF_{slot_id}>"))
                    seen_first = True
                else:
                    new_segments.append((False, f"<SYM_{slot_id}>"))
                pos = idx + pat_len

        return new_segments

    @staticmethod
    def _renumber_in_order(
        segments: Sequence[Tuple[bool, str]],
    ) -> str:
        """Renumber emitted macros 0..M-1 in order of first appearance in the text."""
        mapping: Dict[int, int] = {}
        next_id = 0
        out: List[str] = []

        def _remap_match(match: re.Match[str]) -> str:
            nonlocal next_id
            esc = match.group(1)
            if esc:
                return match.group(0)
            kind = match.group(2)
            old_id = int(match.group(3))
            if old_id not in mapping:
                mapping[old_id] = next_id
                next_id += 1
            return f"<{kind}_{mapping[old_id]}>"

        tag_re = re.compile(r"<((?:ESC_)+)?(DEF|END_DEF|SYM)_(0|[1-9]\d*)>")
        for is_lit, text in segments:
            if is_lit:
                out.append(text)
            else:
                out.append(tag_re.sub(_remap_match, text))
        return "".join(out)

    def compress(self, text: str) -> str:
        """Compress ``text`` using deterministic macro substitution."""
        if not text:
            return ""

        working = _escape_literal_tags(text)
        if self.max_macros == 0 or len(working) < self.min_pattern_len * self.min_repeats:
            return working

        segments = self._initial_segments(working)
        macros_created = 0

        for slot_id in range(self.max_macros):
            pattern = self._find_best_candidate(segments, slot_id)
            if pattern is None:
                break
            segments = self._apply_macro(segments, pattern, slot_id)
            macros_created += 1

        if macros_created == 0:
            return working

        return self._renumber_in_order(segments)

    def create_stream_decompressor(self) -> StreamDecompressor:
        """Create a fresh stateful ``StreamDecompressor`` instance."""
        return StreamDecompressor()

    def decompress_stream(self, chunks: Iterable[str]) -> Iterator[str]:
        """Incrementally decompress an iterable of text chunks.

        Handles arbitrary chunk boundaries and drops the temporary macro
        dictionary upon stream exhaustion (inspectable via
        ``self.last_stream_decompressor``).
        """
        decompressor = self.create_stream_decompressor()
        self.last_stream_decompressor = decompressor
        return decompressor.stream(chunks)

    def decompress(self, text: str) -> str:
        """Losslessly decompress macro-encoded ``text``."""
        if not text:
            return ""
        decompressor = self.create_stream_decompressor()
        self.last_stream_decompressor = decompressor
        try:
            body = decompressor.feed(text)
            tail = decompressor.close()
            return body + tail
        finally:
            if not decompressor.is_closed:
                decompressor.close()


def compress(
    text: str, mode: str = "mad", max_macros: int = DEFAULT_MAX_MACROS
) -> str:
    """Compress ``text`` with a deterministic ``MacroCompressor``."""
    return MacroCompressor(mode=mode, max_macros=max_macros).compress(text)


def decompress(text: str) -> str:
    """Losslessly decompress macro-encoded ``text``."""
    return MacroCompressor().decompress(text)


def decompress_stream(chunks: Iterable[str]) -> Iterator[str]:
    """Incrementally decompress macro-encoded ``chunks`` and drop dict at EOS."""
    return StreamDecompressor().stream(chunks)


__all__ = [
    "CompressionThresholds",
    "DEFAULT_MAX_MACROS",
    "MODE_THRESHOLDS",
    "MacroCompressor",
    "StreamDecompressor",
    "VALID_MODES",
    "compress",
    "decompress",
    "decompress_stream",
    "estimate_token_count",
    "get_special_tokens",
    "validate_mode",
]
