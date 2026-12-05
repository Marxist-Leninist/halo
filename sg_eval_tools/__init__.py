"""SG Eval toolkit for Halo dev workflows (loop detection, token-efficient reasoning, quant curves, board receipts)."""
from .halo_sg_bridge import build_paired_receipt
from .loop_detector import LoopDetection, StreamingLoopMonitor, detect_text_loop, detect_token_loop
from .quant_curve import analyze_quant_curve
from .reasoning_efficiency import VALID_STATUSES, compare_reasoning_efficiency, summarize_arm

__all__ = [
    "LoopDetection",
    "StreamingLoopMonitor",
    "VALID_STATUSES",
    "analyze_quant_curve",
    "build_paired_receipt",
    "compare_reasoning_efficiency",
    "detect_text_loop",
    "detect_token_loop",
    "summarize_arm",
]
