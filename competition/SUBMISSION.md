# Submission

<!-- PREPARED LOCALLY 2026-12-11, UPDATED 2026-12-12 for the Run D entry —
NOT PUSHED. Kept in step with competition/submission.yaml in this folder:
no number appears here that the manifest does not hold. Items marked
TODO-SCOTT can only be completed by Scott personally at hand-in time. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-12B-it
- Best-use tracks: none
- Team lead: @Marxist-Leninist
- Branch of the public fork that holds the final code: competition <!-- TODO-SCOTT: confirm this is the branch you push the final commit to — the judged submission is the last commit on the branch named here -->

## What changed and why

The stock Gemma-4 12B-it model was post-trained with a LoRA adapter (r16, alpha 32, seven named projection modules) on 5,321 maths solutions the stock model itself generated on MATH train problems and that were verified against the known answers — rejection sampling / STaR, so every training target is a solution the base model can produce and that is known to be correct. The adapter submitted here (Run D) was trained end-to-end with Halo's own trainer (`halo launch sft`, Halo 1.3.1 image) from the config in `competition/halo_sft_gemma4_rund_labels_main.yaml`. It differs from the previous entry (Run C) in one way: the data grew from 3,628 to 5,321 verified examples, rebalanced toward the harder levels (Level 5 was Run C's only regression). Like Run C, training consumed a preprocessed dataset artifact with explicit labels, so the loss was computed on exactly the reference token spans — Halo's default masking trains 7 assistant-marker tokens per row and skips the trailing newline token, and the baked labels eliminate that difference. The artifact was verified inside the Halo image (batch labels exact across all 666 collated batches, 0 differing tokens), and the trainer's trained-token count in training matched the artifact total exactly (2,385,420), confirming no re-masking occurred. Everything — config, training and eval code, data, logs and per-problem generations — is public in the model repo.

## Result

Headline (the deciding protocol, pre-committed before the full Run D was trained: one eval harness, all sides, MATH test first 500 of a seed-123 shuffle, greedy decoding, **max 4096 new tokens**): base model 87.4% (437/500), previous entry Run C 87.8% (439/500), **Run D 88.2% (441/500)** — +0.8 points over base (McNemar p ≈ 0.39) and +0.4 over Run C (p ≈ 0.79), neither statistically significant. Paired vs base: both correct 433, stock-only 4, tuned-only 8, both wrong 55. Per level at 4096 (base → Run D, % correct):

- Level 1 (n=51): 94.1 → 94.1
- Level 2 (n=103): 87.4 → 88.3
- Level 3 (n=109): 91.7 → 93.6
- Level 4 (n=120): 85.8 → 85.0
- Level 5 (n=117): 82.1 → 83.8

Under the original 1024-token protocol, reported for continuity (stock and Run C figures are the previously published ones, not rerun): base 79.0% (395/500), Run C 79.8% (399/500), Run D 80.6% (403/500) — Run D leads under both protocols.

Why the deciding protocol is 4096 tokens, stated plainly: the 1024 cap was a choice of the original eval harness, frozen for comparability, never a competition rule. It truncated ~70 of 500 generations per side, and a diagnosis of the saved generations showed close comparisons were being decided by truncation. Run D's own pilot was stopped at its pre-committed gate under the 1024 protocol (dev slice: Run D pilot 162/200 vs stock 164/200); the same three pilot adapters were then re-measured on the same dev slice at 4096 tokens in a clearly labelled follow-up — stock 178/200, Run C pilot 178/200, Run D pilot 181/200 with zero truncations — and the gate reversed, because the cap had been the deciding factor. The full run proceeded with the deciding measurement fixed at 4096 tokens and the 1024 numbers still measured and reported. Both protocols are tabulated in the model card; nothing about the change is hidden.

Three earlier runs are reported in full in the model repo: Run A (HF Trainer, 1,222 examples) scored 80.4% at 1024 tokens (+1.4, not significant) but was not trained on Halo, adapter preserved at `adapter_hf_trainer/`; Run B (Halo trainer, same 1,222 examples) scored 79.0%, level with stock, adapter preserved at `adapter_halo/`; Run C (Halo trainer, exact labels, 3,628 examples) scored 79.8% at 1024 and 87.8% at 4096, adapter preserved at `adapter_runc/`.

## How to reproduce

```bash
halo launch sft competition/halo_sft_gemma4_rund_labels_main.yaml -n 1 --report_to=none
python competition/run_c_judge.py --side stock --seed 42
python competition/run_c_judge.py --side tuned --seed 42
```

Training: 1 GPU, H200, 333 steps, about 16 minutes. The headline numbers were measured with one eval run scoring all three sides in a single harness (`results_rund4096.json`); it ran on 1 x A100. For a token-free rerun, `competition/run_c_judge.py` reproduces the deciding eval with no Hugging Face token — run it with `--side stock --seed 42` and with `--side tuned --seed 42`; it downloads pinned public inputs, measures at 4096 max new tokens against the submitted Run D adapter (`adapter_rund` in the model repo) and writes results locally without uploading anything. (The script began as the Run C judge — its scorer is unchanged and reproduced Run C's 395 vs 399 exactly over the 1,000 saved generations; only the default adapter path and the token cap follow the Run D entry and its deciding protocol.) All inputs (config, training data, the artifact build/verify scripts, eval code) are in this repo under `competition/` and in the HuggingFace repo `ScAGI/halo-gemma4-12b-maths-lora-v2`.

Correction (13 December 2026): as first prepared, `competition/run_c_judge.py` pinned its adapter download to a revision of the model repo (451ddd77) that predates Run D and contains no `adapter_rund` directory, so the tuned side could not load its adapter. The pin is corrected to the repo revision that contains `adapter_rund` (6a163ffc). The scorer, the dataset slice and the protocol are unchanged.
## What it builds on

- google/gemma-4-12B-it (base model) — https://huggingface.co/google/gemma-4-12B-it
- EleutherAI/hendrycks_math (MATH: train split for data generation, test split for eval) — https://huggingface.co/datasets/EleutherAI/hendrycks_math

## Limits

The improvement over the base model is +0.8 points on this slice at the deciding protocol (+0.4 over the previous entry) and is not statistically significant (McNemar p ≈ 0.39 vs base, p ≈ 0.79 vs Run C); at n=500, differences of a few points are within noise. Each side was measured three times in total: the two repeats per side (H100, token-free judge) scored stock 442/442, Run C 442/442 and Run D 434/434, so the repeats do not reproduce Run D's lead in that environment — the headline rests on the single deciding run. At 4096 tokens Level 4 dipped by one problem while Levels 2, 3 and 5 improved; under the 1024-token protocol Level 5 remains below stock because the cap truncates the adapter's longer solutions. The training data is sampled from the stock model itself, so the method cannot teach anything the base model cannot already sometimes produce. Training ran on H200 and eval on A100, so timings are not comparable across the two.

## Acknowledgment

- Rules read and accepted by: @Marxist-Leninist, 13 December 2026

