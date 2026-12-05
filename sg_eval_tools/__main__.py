"""CLI entrypoint for `python -m sg_eval_tools`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .halo_sg_bridge import build_paired_receipt
from .loop_detector import detect_text_loop, detect_token_loop
from .quant_curve import analyze_quant_curve
from .reasoning_efficiency import compare_reasoning_efficiency


def _load_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sg_eval_tools")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_loop = sub.add_parser("loop-check", help="Check generated text or token IDs for degenerate repetition")
    p_loop.add_argument("--text-file", type=str, default=None)
    p_loop.add_argument("--tokens-json", type=str, default=None)

    p_eff = sub.add_parser("compare-efficiency", help="Correctness-first paired reasoning token efficiency")
    p_eff.add_argument("stock_json")
    p_eff.add_argument("tuned_json")
    p_eff.add_argument("--out", type=str, default=None)

    p_q = sub.add_parser("quant-curve", help="Analyze bit-width decline curve and emit SG board receipt")
    p_q.add_argument("points_json")
    p_q.add_argument("--baseline-id", type=str, default=None)
    p_q.add_argument("--out", type=str, default=None)

    p_br = sub.add_parser("board-receipt", help="Emit schema-checked SG board paired receipt from matched reports")
    p_br.add_argument("spec_json")
    p_br.add_argument("stock_json")
    p_br.add_argument("tuned_json")
    p_br.add_argument("--extra-note", type=str, default="")
    p_br.add_argument("--out", type=str, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "loop-check":
        res = {}
        if args.tokens_json:
            res["tokens"] = detect_token_loop(_load_json(args.tokens_json)).to_dict()
        if args.text_file:
            res["text"] = detect_text_loop(Path(args.text_file).read_text(encoding="utf-8")).to_dict()
        if not res:
            ap.error("Provide --text-file and/or --tokens-json")
    elif args.cmd == "compare-efficiency":
        s_data = _load_json(args.stock_json)
        t_data = _load_json(args.tuned_json)
        s_rows = s_data["rows"] if isinstance(s_data, dict) and "rows" in s_data else s_data
        t_rows = t_data["rows"] if isinstance(t_data, dict) and "rows" in t_data else t_data
        res = compare_reasoning_efficiency(s_rows, t_rows)
    elif args.cmd == "quant-curve":
        pts = _load_json(args.points_json)
        res = analyze_quant_curve(pts, baseline_id=args.baseline_id)
    elif args.cmd == "board-receipt":
        res = build_paired_receipt(
            _load_json(args.spec_json),
            _load_json(args.stock_json),
            _load_json(args.tuned_json),
            extra_note=args.extra_note,
        )
    else:
        raise ValueError(args.cmd)

    out_text = json.dumps(res, ensure_ascii=False, indent=2) + "\n"
    if getattr(args, "out", None):
        Path(args.out).write_text(out_text, encoding="utf-8")
    sys.stdout.write(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
