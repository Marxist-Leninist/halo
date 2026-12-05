"""Degenerate-reasoning repetition loop detection for long/unbounded thinking runs.

Separates degenerate looping (`status='loop_stop'`) from wrong answers and
timeouts without penalizing legitimate long multi-step derivations.
"""
from __future__ import annotations

import collections
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

WORD_RE = re.compile(r"[A-Za-z0-9_]+")
WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class LoopDetection:
    triggered: bool
    kind: str | None = None
    period: int | None = None
    repeats: int | None = None
    span: int | None = None
    detail: str | None = None

    def to_dict(self) -> dict:
        return {
            "triggered": self.triggered,
            "kind": self.kind,
            "period": self.period,
            "repeats": self.repeats,
            "span": self.span,
            "detail": self.detail,
        }


def detect_token_loop(
    token_ids: Sequence[int],
    *,
    min_period: int = 1,
    max_period: int = 128,
    min_repeats: int = 4,
    min_span: int = 96,
    single_token_span: int = 48,
) -> LoopDetection:
    """Detect exact periodic repetition at the tail of a generated token sequence."""
    n = len(token_ids)
    if n < min(min_span, single_token_span):
        return LoopDetection(False)

    # 1. Fast check for single-token stuck loops (e.g., repeated newline/punctuation/EOS drift)
    if min_period <= 1 and n >= single_token_span:
        last = token_ids[-1]
        run = 0
        for idx in range(n - 1, -1, -1):
            if token_ids[idx] == last:
                run += 1
            else:
                break
        if run >= single_token_span:
            return LoopDetection(
                True,
                kind="token_single_repeat",
                period=1,
                repeats=run,
                span=run,
                detail=f"token {last} repeated {run} times consecutively",
            )

    # 2. Periodic cycle check over tail for periods 2..max_period
    upper_p = min(max_period, n // min_repeats)
    for p in range(max(2, min_period), upper_p + 1):
        need_span = max(min_span, p * min_repeats)
        if n < need_span:
            continue
        unit = token_ids[n - p : n]
        # Count how many full contiguous copies of `unit` sit at the tail
        reps = 1
        pos = n - 2 * p
        while pos >= 0 and token_ids[pos : pos + p] == unit:
            reps += 1
            pos -= p
        span = reps * p
        if reps >= min_repeats and span >= min_span:
            return LoopDetection(
                True,
                kind="token_cycle",
                period=p,
                repeats=reps,
                span=span,
                detail=f"exact {p}-token cycle repeated {reps} times ({span} tokens)",
            )

    return LoopDetection(False)


def detect_text_loop(
    text: str,
    *,
    min_line_chars: int = 24,
    min_line_repeats: int = 4,
    ngram_words: int = 10,
    window_words: int = 160,
    min_unique_ngram_ratio: float = 0.55,
    hard_ngram_repeat_count: int = 5,
) -> LoopDetection:
    """Detect degenerate text-level repetition even under minor spacing/tokenization drift.

    Designed to avoid false positives on valid long derivations with structured equations.
    """
    if not text or len(text) < min_line_chars * min_line_repeats:
        return LoopDetection(False)

    # 1. Contiguous identical normalized non-empty lines at tail
    lines = [WS_RE.sub(" ", ln).strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= min_line_repeats:
        last_line = lines[-1]
        if len(last_line) >= min_line_chars:
            reps = 0
            for ln in reversed(lines):
                if ln == last_line:
                    reps += 1
                else:
                    break
            if reps >= min_line_repeats:
                return LoopDetection(
                    True,
                    kind="text_line_repeat",
                    period=len(last_line),
                    repeats=reps,
                    span=len(last_line) * reps,
                    detail=f"normalized line ({len(last_line)} chars) repeated {reps} times",
                )

    # 2. Multi-line block repeat (periods 2..8 lines)
    if len(lines) >= 2 * min_line_repeats:
        for p in range(2, min(9, len(lines) // min_line_repeats + 1)):
            block = lines[-p:]
            block_chars = sum(len(x) for x in block)
            if block_chars < min_line_chars:
                continue
            reps = 1
            pos = len(lines) - 2 * p
            while pos >= 0 and lines[pos : pos + p] == block:
                reps += 1
                pos -= p
            if reps >= min_line_repeats:
                return LoopDetection(
                    True,
                    kind="text_block_repeat",
                    period=p,
                    repeats=reps,
                    span=block_chars * reps,
                    detail=f"{p}-line block ({block_chars} chars) repeated {reps} times",
                )

    # 3. Rolling n-gram diversity collapse on tail window (catches near-duplicate rants)
    words = [w.lower() for w in WORD_RE.findall(text)]
    if len(words) >= window_words:
        tail = words[-window_words:]
        ngrams = [tuple(tail[i : i + ngram_words]) for i in range(len(tail) - ngram_words + 1)]
        if ngrams:
            counts = collections.Counter(ngrams)
            top_ng, top_cnt = counts.most_common(1)[0]
            unique_ratio = len(counts) / len(ngrams)
            if top_cnt >= hard_ngram_repeat_count or (
                top_cnt >= 4 and unique_ratio < min_unique_ngram_ratio
            ):
                return LoopDetection(
                    True,
                    kind="text_ngram_collapse",
                    period=ngram_words,
                    repeats=top_cnt,
                    span=window_words,
                    detail=(
                        f"{ngram_words}-gram repeated {top_cnt}x in last {window_words} words "
                        f"(unique ratio {unique_ratio:.3f} < {min_unique_ngram_ratio})"
                    ),
                )

    return LoopDetection(False)


class StreamingLoopMonitor:
    """Stateful incremental monitor suitable for HF StoppingCriteria or streaming decoders."""

    def __init__(
        self,
        *,
        check_every: int = 8,
        min_tokens_before_check: int = 48,
        max_period: int = 128,
        min_repeats: int = 4,
        min_span: int = 96,
        single_token_span: int = 48,
    ) -> None:
        self.check_every = max(1, check_every)
        self.min_tokens_before_check = min_tokens_before_check
        self.max_period = max_period
        self.min_repeats = min_repeats
        self.min_span = min_span
        self.single_token_span = single_token_span
        self.last_detection = LoopDetection(False)
        self._steps = 0

    def reset(self) -> None:
        self.last_detection = LoopDetection(False)
        self._steps = 0

    def check_tokens(self, generated_ids: Sequence[int], force: bool = False) -> LoopDetection:
        self._steps += 1
        if len(generated_ids) < self.min_tokens_before_check:
            return LoopDetection(False)
        if not force and (self._steps % self.check_every) != 0:
            return self.last_detection
        det = detect_token_loop(
            generated_ids,
            max_period=self.max_period,
            min_repeats=self.min_repeats,
            min_span=self.min_span,
            single_token_span=self.single_token_span,
        )
        if det.triggered:
            self.last_detection = det
        return det

    def check_text(self, generated_text: str) -> LoopDetection:
        det = detect_text_loop(generated_text)
        if det.triggered:
            self.last_detection = det
        return det
