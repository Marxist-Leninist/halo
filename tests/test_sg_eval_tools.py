"""Unit tests for sg_eval_tools on Marxist-Leninist/halo dev/sg-eval-tools."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sg_eval_tools import (
    StreamingLoopMonitor,
    analyze_quant_curve,
    build_paired_receipt,
    compare_reasoning_efficiency,
    detect_text_loop,
    detect_token_loop,
    summarize_arm,
)


class TestLoopDetector(unittest.TestCase):
    def test_valid_long_derivation_not_flagged(self):
        # Legitimate long step-by-step math reasoning with distinct numbers/steps
        lines = [f"Step {i}: compute {i} * 17 + {i+3} = {i*17 + i + 3}, check remainder {(i*17+i+3)%11}." for i in range(1, 80)]
        text = "\n".join(lines)
        self.assertFalse(detect_text_loop(text).triggered)
        # Distinct token sequence of length 400
        toks = [(i * 37 + (i // 5)) % 5000 for i in range(400)]
        self.assertFalse(detect_token_loop(toks).triggered)

    def test_single_token_stuck_loop_caught(self):
        toks = [10, 20, 30] + [999] * 60
        det = detect_token_loop(toks)
        self.assertTrue(det.triggered)
        self.assertEqual(det.kind, "token_single_repeat")
        self.assertEqual(det.period, 1)
        self.assertEqual(det.repeats, 60)

    def test_periodic_token_cycle_caught(self):
        phrase = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212]
        toks = [1, 2, 3, 4, 5] + phrase * 9
        det = detect_token_loop(toks)
        self.assertTrue(det.triggered)
        self.assertEqual(det.kind, "token_cycle")
        self.assertEqual(det.period, len(phrase))
        self.assertEqual(det.repeats, 9)

    def test_text_line_and_block_and_ngram_loops_caught(self):
        line_loop = "Thinking:\n" + ("Wait, let me re-verify the equation from the start again.\n" * 5)
        det1 = detect_text_loop(line_loop)
        self.assertTrue(det1.triggered)
        self.assertEqual(det1.kind, "text_line_repeat")

        block_loop = "Start:\n" + ("Let x be the first unknown quantity in our system.\nTherefore y equals twice x minus seven.\n" * 5)
        det2 = detect_text_loop(block_loop)
        self.assertTrue(det2.triggered)
        self.assertEqual(det2.kind, "text_block_repeat")

        # Near-duplicate paragraph with jittered counters -> caught by rolling n-gram diversity collapse
        rant = " ".join(
            f"Check {i}: wait let me check whether the sum of the two integers is really divisible by three or not"
            for i in range(15)
        )
        det3 = detect_text_loop(rant)
        self.assertTrue(det3.triggered)
        self.assertEqual(det3.kind, "text_ngram_collapse")

    def test_streaming_monitor_triggers_on_cycle(self):
        mon = StreamingLoopMonitor(check_every=4, min_tokens_before_check=48)
        seq = [1, 2, 3]
        unit = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
        triggered = False
        for _ in range(10):
            for tok in unit:
                seq.append(tok)
                if mon.check_tokens(seq).triggered:
                    triggered = True
                    break
            if triggered:
                break
        self.assertTrue(triggered)
        self.assertEqual(mon.last_detection.kind, "token_cycle")


class TestReasoningEfficiency(unittest.TestCase):
    def test_loop_stop_must_not_carry_bool_correct(self):
        bad = [{"id": "q1", "status": "loop_stop", "correct": False, "reasoning_tokens": 500, "answer_tokens": 0}]
        with self.assertRaises(ValueError):
            summarize_arm(bad)

    def test_correctness_first_token_savings_passes(self):
        stock = [
            {"id": "q1", "status": "natural", "correct": True, "reasoning_tokens": 300, "answer_tokens": 5},
            {"id": "q2", "status": "natural", "correct": True, "reasoning_tokens": 400, "answer_tokens": 5},
            {"id": "q3", "status": "natural", "correct": False, "reasoning_tokens": 350, "answer_tokens": 5},
        ]
        tuned = [
            {"id": "q1", "status": "natural", "correct": True, "reasoning_tokens": 120, "answer_tokens": 5},
            {"id": "q2", "status": "natural", "correct": True, "reasoning_tokens": 160, "answer_tokens": 5},
            {"id": "q3", "status": "natural", "correct": True, "reasoning_tokens": 180, "answer_tokens": 5},
        ]
        rep = compare_reasoning_efficiency(stock, tuned)
        self.assertEqual(rep["common_correct"], 2)
        self.assertEqual(rep["improved_cases"], 1)
        self.assertEqual(rep["regressed_cases"], 0)
        self.assertEqual(rep["paired_median_token_delta"], -210.0)
        self.assertEqual(rep["paired_common_token_savings_pct"], 60.0)
        self.assertTrue(rep["strict_efficiency_pilot_pass"])
        self.assertFalse(rep["promotion"])

    def test_regression_blocks_strict_pass_even_with_fewer_tokens(self):
        stock = [
            {"id": "q1", "status": "natural", "correct": True, "reasoning_tokens": 300, "answer_tokens": 5},
            {"id": "q2", "status": "natural", "correct": True, "reasoning_tokens": 400, "answer_tokens": 5},
        ]
        tuned = [
            {"id": "q1", "status": "natural", "correct": True, "reasoning_tokens": 80, "answer_tokens": 5},
            {"id": "q2", "status": "loop_stop", "correct": None, "reasoning_tokens": 120, "answer_tokens": 0},
        ]
        rep = compare_reasoning_efficiency(stock, tuned)
        self.assertEqual(rep["regressed_cases"], 1)
        self.assertEqual(rep["tuned"]["loop_stops"], 1)
        self.assertFalse(rep["strict_efficiency_pilot_pass"])
        self.assertFalse(rep["net_efficiency_pilot_pass"])


class TestQuantCurveAndBridge(unittest.TestCase):
    def test_quant_curve_equal_bpw_and_receipt(self):
        pts = [
            {"id": "q05-fp16", "series": "Qwen 0.5B", "scheme": "FP16", "bpw": 16.0, "score": 50.0, "loss_bpb": 1.1030, "is_mixed": False},
            {"id": "q05-u4", "series": "Qwen 0.5B", "scheme": "Uniform 4-bit", "bpw": 7.49, "score": 50.0, "loss_bpb": 1.1437, "is_mixed": False},
            {"id": "q05-cust", "series": "Qwen 0.5B", "scheme": "Protected 3/5", "bpw": 7.49, "score": 37.5, "loss_bpb": 1.2178, "is_mixed": True},
        ]
        res = analyze_quant_curve(pts, baseline_id="q05-fp16")
        self.assertFalse(res["any_quant_beats_baseline"])
        self.assertEqual(len(res["equal_bpw_comparisons"]), 1)
        self.assertFalse(res["equal_bpw_comparisons"][0]["mixed_beats_uniform_bpb"])
        self.assertEqual(len(res["board_receipt"]["quant"]), 3)

    def test_halo_sg_bridge_and_cli(self):
        sha = "a" * 64
        spec = {
            "run_id": "test-run-1",
            "model": "Qwen/Qwen3-4B-Thinking-2507",
            "precision": "BF16",
            "panel_label": "Frozen P12 SG panel",
            "protocol": "p12-v1",
            "panel_sha256": sha,
            "examples": ["p1", "p2"],
        }
        stock = {
            "panel_sha256": sha,
            "protocol": "p12-v1",
            "rows": [
                {"id": "p1", "status": "natural", "correct": True, "reasoning_tokens": 500, "answer_tokens": 10},
                {"id": "p2", "status": "loop_stop", "correct": None, "reasoning_tokens": 900, "answer_tokens": 0},
            ],
        }
        tuned = {
            "panel_sha256": sha,
            "protocol": "p12-v1",
            "rows": [
                {"id": "p1", "status": "natural", "correct": True, "reasoning_tokens": 220, "answer_tokens": 10},
                {"id": "p2", "status": "natural", "correct": True, "reasoning_tokens": 310, "answer_tokens": 10},
            ],
        }
        rec = build_paired_receipt(spec, stock, tuned)
        self.assertEqual(len(rec["paired"]), 1)
        self.assertIn("1 loop_stop", rec["paired"][0]["stock"])
        self.assertIn("2/2 correct", rec["paired"][0]["changed"])

        # Reject angle brackets for board XSS policy
        bad_spec = dict(spec, panel_label="<script>bad")
        with self.assertRaises(ValueError):
            build_paired_receipt(bad_spec, stock, tuned)

        # CLI end-to-end smoke
        with tempfile.TemporaryDirectory() as td:
            sp, stp, tnp = Path(td) / "s.json", Path(td) / "st.json", Path(td) / "tn.json"
            sp.write_text(json.dumps(spec))
            stp.write_text(json.dumps(stock))
            tnp.write_text(json.dumps(tuned))
            proc = subprocess.run(
                [sys.executable, "-m", "sg_eval_tools", "board-receipt", str(sp), str(stp), str(tnp)],
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["paired"][0]["id"], "test-run-1")


if __name__ == "__main__":
    unittest.main()
