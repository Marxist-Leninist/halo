"""Quantization intelligence-decline curve analyzer & SG board receipt exporter."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def analyze_quant_curve(
    points: Sequence[Mapping[str, Any]],
    *,
    baseline_id: str | None = None,
) -> dict[str, Any]:
    """Analyze loss/accuracy decline across bit-widths and equal-BPW mixed schemes.

    Each point requires: id, series, scheme, bpw (0..100), score (0..100),
    loss_bpb (float > 0), and optional is_mixed (bool), simulated (bool).
    """
    if not points:
        raise ValueError("Quantization curve requires at least one point")

    seen = set()
    rows = []
    for p in points:
        pid = p.get("id")
        if not isinstance(pid, str) or not pid or len(pid) > 90 or pid in seen:
            raise ValueError(f"Invalid or duplicate point id: {pid!r}")
        seen.add(pid)
        bpw = float(p["bpw"])
        score = float(p["score"])
        bpb = float(p["loss_bpb"])
        if not (0.0 <= bpw <= 100.0 and 0.0 <= score <= 100.0 and bpb > 0.0):
            raise ValueError(f"Out-of-range metrics on {pid}")
        rows.append(
            {
                "id": pid,
                "series": str(p["series"]),
                "scheme": str(p["scheme"]),
                "bpw": round(bpw, 4),
                "score": round(score, 4),
                "loss_bpb": round(bpb, 6),
                "is_mixed": bool(p.get("is_mixed", False)),
                "simulated": bool(p.get("simulated", True)),
            }
        )

    base = None
    if baseline_id is not None:
        base = next((r for r in rows if r["id"] == baseline_id), None)
        if base is None:
            raise ValueError(f"Baseline id {baseline_id!r} not found")
    else:
        base = max(rows, key=lambda r: r["bpw"])

    enriched = []
    for r in rows:
        enriched.append(
            {
                **r,
                "bpb_delta_vs_baseline": round(r["loss_bpb"] - base["loss_bpb"], 6),
                "score_delta_vs_baseline": round(r["score"] - base["score"], 4),
                "beats_baseline_on_both": (
                    r["id"] != base["id"]
                    and r["loss_bpb"] < base["loss_bpb"]
                    and r["score"] >= base["score"]
                ),
            }
        )

    # Check equal-BPW mixed vs uniform comparisons (within 0.05 bpw tolerance)
    equal_bpw_comparisons = []
    uniform_rows = [r for r in enriched if not r["is_mixed"]]
    mixed_rows = [r for r in enriched if r["is_mixed"]]
    for m in mixed_rows:
        matched_u = [u for u in uniform_rows if abs(u["bpw"] - m["bpw"]) <= 0.05]
        for u in matched_u:
            equal_bpw_comparisons.append(
                {
                    "mixed_id": m["id"],
                    "uniform_id": u["id"],
                    "bpw": m["bpw"],
                    "mixed_minus_uniform_bpb": round(m["loss_bpb"] - u["loss_bpb"], 6),
                    "mixed_minus_uniform_score": round(m["score"] - u["score"], 4),
                    "mixed_beats_uniform_bpb": m["loss_bpb"] < u["loss_bpb"],
                }
            )

    # Emit SG publish.py --receipt compatible `quant` payload
    board_receipt = {
        "quant": [
            {
                "id": r["id"],
                "series": r["series"],
                "scheme": f"{r['scheme']} · {r['loss_bpb']:.4f} bits/byte",
                "bpw": r["bpw"],
                "score": r["score"],
            }
            for r in rows
        ]
    }
    for item in board_receipt["quant"]:
        for k in ("id", "series", "scheme"):
            if "<" in item[k] or len(item[k]) > 600:
                raise ValueError(f"Board text constraint violated in {k}: {item[k]!r}")

    return {
        "baseline_id": base["id"],
        "any_quant_beats_baseline": any(r["beats_baseline_on_both"] for r in enriched),
        "points": sorted(enriched, key=lambda r: (-r["bpw"], r["loss_bpb"])),
        "equal_bpw_comparisons": equal_bpw_comparisons,
        "board_receipt": board_receipt,
    }
