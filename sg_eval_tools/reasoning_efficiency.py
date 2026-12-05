"""Correctness-first reasoning token-efficiency evaluator.

Separates `loop_stop`, `timeout`, `context`, `unsupported`, and `error` from
scored `natural` completions so degenerate loops are never misclassified as
wrong answers and token efficiency is only rewarded without losing accuracy.
"""
from __future__ import annotations

from statistics import mean, median
from typing import Any, Mapping, Sequence

VALID_STATUSES = frozenset({"natural", "loop_stop", "timeout", "context", "unsupported", "error"})


def _check_nonneg_int(value: Any, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a non-negative int, got {value!r}")
    return value


def summarize_arm(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate and summarize one evaluation arm's verifier-produced rows."""
    if not rows:
        raise ValueError("Arm rows must be non-empty")

    ids = []
    status_counts = {k: 0 for k in sorted(VALID_STATUSES)}
    correct = 0
    reasoning_tokens_all = []
    reasoning_tokens_correct = []
    answer_tokens_all = []

    for row in rows:
        rid = row.get("id")
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"Invalid row id: {rid!r}")
        ids.append(rid)

        status = row.get("status")
        if status not in VALID_STATUSES:
            raise ValueError(f"Unknown stop status {status!r} for id={rid}")
        status_counts[status] += 1

        is_correct = row.get("correct")
        if status == "natural":
            if type(is_correct) is not bool:
                raise ValueError(f"Natural completion id={rid} must carry boolean correct")
            if is_correct:
                correct += 1
        else:
            if is_correct is not None:
                raise ValueError(
                    f"Non-natural outcome ({status}) for id={rid} must have correct=None, not {is_correct!r}"
                )

        rt = _check_nonneg_int(row.get("reasoning_tokens", 0), "reasoning_tokens")
        at = _check_nonneg_int(row.get("answer_tokens", 0), "answer_tokens")
        reasoning_tokens_all.append(rt)
        answer_tokens_all.append(at)
        if status == "natural" and is_correct:
            reasoning_tokens_correct.append(rt)

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate example IDs in arm rows")

    attempts = len(rows)
    graded = status_counts["natural"]
    return {
        "attempts": attempts,
        "graded": graded,
        "correct": correct,
        "accuracy_over_attempts": round(correct / attempts, 6),
        "accuracy_over_graded": round(correct / graded, 6) if graded else None,
        "status_counts": status_counts,
        "loop_stops": status_counts["loop_stop"],
        "timeouts": status_counts["timeout"],
        "context_exhausted": status_counts["context"],
        "reasoning_tokens_total": sum(reasoning_tokens_all),
        "reasoning_tokens_mean": round(mean(reasoning_tokens_all), 3),
        "reasoning_tokens_median": round(float(median(reasoning_tokens_all)), 3),
        "correct_reasoning_tokens_median": (
            round(float(median(reasoning_tokens_correct)), 3) if reasoning_tokens_correct else None
        ),
        "answer_tokens_total": sum(answer_tokens_all),
    }


def compare_reasoning_efficiency(
    stock_rows: Sequence[Mapping[str, Any]],
    tuned_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare two matched arms on identical ordered example IDs."""
    stock_ids = [r.get("id") for r in stock_rows]
    tuned_ids = [r.get("id") for r in tuned_rows]
    if stock_ids != tuned_ids:
        raise ValueError("Stock and tuned arms must share identical ordered example IDs")

    stock_sum = summarize_arm(stock_rows)
    tuned_sum = summarize_arm(tuned_rows)

    improved = 0
    regressed = 0
    common_correct_deltas = []
    common_stock_tokens = 0
    common_tuned_tokens = 0

    for s, t in zip(stock_rows, tuned_rows):
        s_ok = s["status"] == "natural" and s["correct"] is True
        t_ok = t["status"] == "natural" and t["correct"] is True
        if t_ok and not s_ok:
            improved += 1
        elif s_ok and not t_ok:
            regressed += 1
        elif s_ok and t_ok:
            srt = s.get("reasoning_tokens", 0)
            trt = t.get("reasoning_tokens", 0)
            common_correct_deltas.append(trt - srt)
            common_stock_tokens += srt
            common_tuned_tokens += trt

    common_n = len(common_correct_deltas)
    paired_median_delta = float(median(common_correct_deltas)) if common_n else None
    paired_savings_pct = (
        round(100.0 * (common_stock_tokens - common_tuned_tokens) / common_stock_tokens, 3)
        if common_n and common_stock_tokens > 0
        else None
    )

    full_coverage = (
        stock_sum["graded"] == stock_sum["attempts"]
        and tuned_sum["graded"] == tuned_sum["attempts"]
    )
    accuracy_preserved = tuned_sum["correct"] >= stock_sum["correct"]
    strict_non_regression = full_coverage and accuracy_preserved and regressed == 0 and common_n > 0
    token_reduced = (
        tuned_sum["reasoning_tokens_total"] < stock_sum["reasoning_tokens_total"]
        and paired_median_delta is not None
        and paired_median_delta < 0
    )

    return {
        "stock": stock_sum,
        "tuned": tuned_sum,
        "accuracy_delta": round(
            tuned_sum["accuracy_over_attempts"] - stock_sum["accuracy_over_attempts"], 6
        ),
        "common_correct": common_n,
        "improved_cases": improved,
        "regressed_cases": regressed,
        "paired_median_token_delta": paired_median_delta,
        "paired_common_token_savings_pct": paired_savings_pct,
        "full_coverage": full_coverage,
        "strict_efficiency_pilot_pass": bool(strict_non_regression and token_reduced),
        "net_efficiency_pilot_pass": bool(accuracy_preserved and token_reduced),
        "promotion": False,
    }
