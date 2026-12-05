"""Schema-checked Halo -> SG Model Research Board receipt bridge.

Validates matched stock vs candidate evaluator outputs on pinned panel digests
and ordered example IDs, preserving separate loop-stop / timeout counts, and
emits a receipt accepted by SG `publish.py --receipt`.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

from .reasoning_efficiency import VALID_STATUSES, summarize_arm

SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


def _clean_board_text(text: str, field: str, max_len: int = 600) -> str:
    if not isinstance(text, str) or not text:
        raise ValueError(f"{field} must be a non-empty string")
    if "<" in text:
        raise ValueError(f"{field} cannot contain '<' (board HTML safety policy)")
    if len(text) > max_len:
        raise ValueError(f"{field} exceeds {max_len} chars ({len(text)})")
    return text


def build_paired_receipt(
    spec: Mapping[str, Any],
    stock_report: Mapping[str, Any],
    tuned_report: Mapping[str, Any],
    *,
    extra_note: str = "",
) -> dict[str, Any]:
    """Build a schema-valid `{"paired": [...]}` receipt from matched evaluator reports."""
    want = spec.get("examples")
    if not want or not isinstance(want, list) or len(want) > 10000 or len(want) != len(set(want)):
        raise ValueError("spec.examples must be a non-empty unique list of example IDs")

    panel_sha = spec.get("panel_sha256", "")
    if not isinstance(panel_sha, str) or not SHA256_RE.fullmatch(panel_sha):
        raise ValueError("spec.panel_sha256 must be a 64-char lowercase hex SHA-256")

    protocol = spec.get("protocol")
    if not isinstance(protocol, str) or not protocol:
        raise ValueError("spec.protocol is required")

    summaries = []
    for label, rep in (("stock", stock_report), ("tuned", tuned_report)):
        if rep.get("panel_sha256") != panel_sha or rep.get("protocol") != protocol:
            raise ValueError(f"{label} report digest/protocol mismatch")
        rows = rep.get("rows")
        if not isinstance(rows, list) or [r.get("id") for r in rows] != want:
            raise ValueError(f"{label} report example IDs do not match pinned spec order")
        for r in rows:
            if r.get("status") not in VALID_STATUSES:
                raise ValueError(f"Unrecognized status in {label}: {r.get('status')!r}")
        summaries.append(summarize_arm(rows))

    s_sum, t_sum = summaries

    def fmt_arm(x: Mapping[str, Any]) -> str:
        parts = [f"{x['correct']}/{x['attempts']} correct ({x['graded']}/{x['attempts']} natural)"]
        if x["loop_stops"]:
            parts.append(f"{x['loop_stops']} loop_stop")
        if x["timeouts"]:
            parts.append(f"{x['timeouts']} timeout")
        if x["context_exhausted"]:
            parts.append(f"{x['context_exhausted']} context")
        return " · ".join(parts)

    full = s_sum["graded"] == s_sum["attempts"] and t_sum["graded"] == t_sum["attempts"]
    base_note = "Complete natural coverage on both arms." if full else "Partial natural coverage; incomplete cases reported separately."
    note = f"{base_note} {extra_note}".strip() if extra_note else base_note

    row = {
        "id": _clean_board_text(str(spec["run_id"]), "run_id", max_len=90),
        "model": _clean_board_text(str(spec["model"]), "model"),
        "precision": _clean_board_text(str(spec["precision"]), "precision"),
        "panel": _clean_board_text(str(spec["panel_label"]), "panel_label"),
        "stock": _clean_board_text(fmt_arm(s_sum), "stock"),
        "changed": _clean_board_text(fmt_arm(t_sum), "changed"),
        "note": _clean_board_text(note, "note"),
    }
    return {"paired": [row]}
