# SG Eval Tools (`dev/sg-eval-tools` branch)

Standalone, zero-dependency Python evaluation utilities added on a dedicated development branch of `Marxist-Leninist/halo` without modifying the official `competition` branch, `pyproject.toml`, or `uv.lock`.

## Components

- `sg_eval_tools/loop_detector.py`: Multi-signal degenerate repetition loop detector (exact single-token runs, periodic token cycles up to period 128, normalized line/block repeats, and rolling n-gram diversity collapse) plus `StreamingLoopMonitor` for live decoding hooks. Separates `loop_stop` outcomes from wrong answers and wall-clock timeouts without falsely flagging legitimate long derivations.
- `sg_eval_tools/reasoning_efficiency.py`: Correctness-first paired reasoning token-efficiency evaluator across matched ordered example IDs (`natural`, `loop_stop`, `timeout`, `context`, `unsupported`, `error`), reporting accuracy delta, regressions, common-solved median token delta, and savings percentage.
- `sg_eval_tools/quant_curve.py`: Quantization intelligence-decline analyzer (FP16 vs lower bit-widths and equal-BPW mixed-precision comparisons) emitting SG `publish.py --receipt` compatible `quant` payloads.
- `sg_eval_tools/halo_sg_bridge.py`: Pinned-digest Halo → SG Model Research Board paired receipt generator with strict HTML/length/status validation.

## Quick Verification

```bash
python3 -m unittest discover -s tests -p "test_sg_eval_tools.py" -v
```
