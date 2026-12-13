#!/usr/bin/env python3
"""Halo Competition — RUN D EVAL: stock vs the Run D adapter, ONE command.

Evaluates BOTH the stock base model and the Halo-trained LoRA adapter
(adapter_rund/ in the model repo — the submitted entry) on the SAME
pre-committed MATH test slice with the identical harness used by stage 1 /
stage 2 (scorer and eval code copied verbatim from run_stage1.py /
run_stage2.py — same functions, same settings), at the deciding protocol's
4096 max new tokens. Token-free: downloads pinned public inputs only and
writes results locally without uploading anything. (This script began as
the Run C judge; the scorer, slice pinning and settings are unchanged —
only the default adapter path and the token cap follow the Run D entry
and its deciding protocol. Both protocols' numbers are disclosed in the
model card and the submission.)
"""
import argparse, json, os, re, time, random
import torch
from datasets import load_dataset

BASE = "google/gemma-4-12B-it"
REPO = "ScAGI/halo-gemma4-12b-maths-lora-v2"
ADAPTER_PATH = os.environ.get("EVAL_ADAPTER", "adapter_rund")
TAG = os.environ.get("EVAL_TAG", "rund")
SEED = 42
EVAL_SEED = 123
N_EVAL = 500
EVAL_MAX_NEW = 4096
INSTRUCTION = "\n\nPlease reason step by step, and put your final answer in \\boxed{}."

t_start = time.time()
OUT = os.environ.get("HALO_RESULT_DIR", "results-run-c")

# ---------------- shared scorer (verbatim from stage 1/2) ----------------
def extract_boxed(text):
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        c = text[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None

def normalize_answer(s):
    if s is None:
        return None
    s = str(s).strip().strip("$").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "")
    s = s.replace("\\$", "").replace(",", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace(" ", "").rstrip(".")
    return s

def to_number(s):
    if s is None:
        return None
    t = s.replace("%", "")
    m = re.fullmatch(r"\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", t)
    if m:
        den = float(m.group(2))
        return float(m.group(1)) / den if den != 0 else None
    m = re.fullmatch(r"(-?[\d.]+)/(-?[\d.]+)", t)
    if m:
        den = float(m.group(2))
        return float(m.group(1)) / den if den != 0 else None
    try:
        return float(t)
    except Exception:
        return None

def answers_match(pred_boxed, gold_boxed):
    p, g = normalize_answer(pred_boxed), normalize_answer(gold_boxed)
    if p is None or g is None:
        return False
    if p == g:
        return True
    pn, gn = to_number(p), to_number(g)
    if pn is not None and gn is not None:
        return abs(pn - gn) <= 1e-6 * max(1.0, abs(gn))
    return False

def extract_prediction(text):
    b = extract_boxed(text)
    if b is not None:
        return b
    m = re.findall(r"[Tt]he answer is[:\s]*(.+)", text)
    if m:
        cand = m[-1].strip()
        b2 = extract_boxed(cand)
        return b2 if b2 is not None else cand[:60]
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1] if nums else None

# ---------------- data ----------------
MATH_CONFIGS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus"]

def load_math_test():
    from datasets import concatenate_datasets
    tes = []
    for cfg in MATH_CONFIGS:
        tes.append(load_dataset("EleutherAI/hendrycks_math", cfg, split="test", revision="21a5633873b6a120296cce3e2df9d5550074f4a3", token=False))
    te = concatenate_datasets(tes)
    src = "EleutherAI/hendrycks_math (7 subject configs concatenated in fixed order)"
    return te, src

def eval_slice(test_ds):
    idx = list(range(len(test_ds)))
    random.Random(EVAL_SEED).shuffle(idx)
    sel = idx[:N_EVAL]
    items = []
    for i in sel:
        row = test_ds[i]
        items.append({"test_index": i, "problem": row["problem"],
                      "gold": extract_boxed(row["solution"]),
                      "level": row.get("level", ""), "type": row.get("type", "")})
    return items

def stop_id_set(model, tok):
    stop_ids = set()
    try:
        gc_eos = model.generation_config.eos_token_id
        stop_ids.update(gc_eos if isinstance(gc_eos, (list, tuple)) else [gc_eos])
    except Exception:
        pass
    if tok.eos_token_id is not None:
        stop_ids.add(tok.eos_token_id)
    return stop_ids

def make_prompt(tok, problem):
    msgs = [{"role": "user", "content": problem + INSTRUCTION}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def run_eval(model, tok, items, tag):
    model.eval()
    tok.padding_side = "left"
    stop_ids = stop_id_set(model, tok)
    records, correct, truncated, scored = [], 0, 0, 0
    B = 16
    for s in range(0, len(items), B):
        chunk = items[s:s + B]
        prompts = [make_prompt(tok, it["problem"]) for it in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        out = model.generate(**enc, max_new_tokens=EVAL_MAX_NEW, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for j, it in enumerate(chunk):
            gen = out[j][enc["input_ids"].shape[1]:]
            gen_list = gen.tolist()
            stop_pos = next((k for k, t in enumerate(gen_list) if t in stop_ids), None)
            is_trunc = stop_pos is None and len(gen_list) >= EVAL_MAX_NEW
            eff = gen_list[:stop_pos] if stop_pos is not None else gen_list
            text = tok.decode(eff, skip_special_tokens=True)
            pred = extract_prediction(text)
            ok = it["gold"] is not None and answers_match(pred, it["gold"])
            if it["gold"] is not None:
                scored += 1
                correct += int(ok)
            truncated += int(is_trunc)
            records.append({"i": s + j, "test_index": it["test_index"], "question": it["problem"],
                            "gold": normalize_answer(it["gold"]), "pred": normalize_answer(pred),
                            "correct": ok, "truncated": is_trunc, "gen_tokens": len(eff),
                            "level": it["level"], "type": it["type"], "output": text})
        print(f"[eval:{tag}] {min(s+B, len(items))}/{len(items)} correct={correct} trunc={truncated}", flush=True)
    stats = {"accuracy": (correct / scored) if scored else 0.0, "correct": correct,
             "n": len(items), "scored": scored, "truncated": truncated}
    return stats, records

def by_level(recs):
    d = {}
    for r in recs:
        lv = d.setdefault(r["level"], {"n": 0, "correct": 0})
        lv["n"] += 1
        lv["correct"] += int(r["correct"])
    return d

def load_adapter(model):
    from huggingface_hub import snapshot_download
    adapter_root = os.path.join(snapshot_download(repo_id=REPO, allow_patterns=[f"{ADAPTER_PATH}/*"],
                                                  revision="6a163ffc970cba1dbd279878122a04a79bd83942",
                                                  token=False), ADAPTER_PATH)
    from peft import PeftModel
    return PeftModel.from_pretrained(model, adapter_root)


# ---------------- main ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--side", choices=("paired", "stock", "tuned"), default="paired")
    p.add_argument("--seed", type=int, default=42, help="Runner seed. The test slice remains pinned to 123.")
    args = p.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(OUT, exist_ok=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE, revision="43c9d014b231474fa7212dbb48a762566c2b255d", token=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE, revision="43c9d014b231474fa7212dbb48a762566c2b255d", token=False, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa", device_map="cuda")
    except Exception as e:
        print("AutoModelForCausalLM failed, trying ImageTextToText:", e, flush=True)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(BASE, revision="43c9d014b231474fa7212dbb48a762566c2b255d", token=False, dtype=torch.bfloat16,
                                                            attn_implementation="sdpa", device_map="cuda")
    test_ds, src = load_math_test()
    items = eval_slice(test_ds)

    if args.side != "paired":
        if args.side == "tuned":
            model = load_adapter(model)
        stats, records = run_eval(model, tok, items, args.side)
        one = {"side": args.side, "seed": args.seed, "eval_indices": [r["test_index"] for r in records],
               "stats": stats, "by_level": by_level(records)}
        with open(os.path.join(OUT, f"results_{args.side}_{args.seed}.json"), "w") as f:
            json.dump(one, f, indent=2)
        with open(os.path.join(OUT, f"generations_{args.side}_{args.seed}.jsonl"), "w") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")
        print(json.dumps(one), flush=True)
        return

    t0 = time.time()
    stock_stats, stock_recs = run_eval(model, tok, items, "stock")
    stock_seconds = round(time.time() - t0, 1)
    print("STOCK:", stock_stats, flush=True)
    # insurance: persist the stock side immediately (final results file is still
    # written once, at the end, from this same single run)
    with open(os.path.join(OUT, "stock_partial.json"), "w") as f:
        json.dump({"stock": stock_stats, "stock_by_level": by_level(stock_recs),
                   "stock_seconds": stock_seconds,
                   "stock_records": stock_recs}, f)

    model = load_adapter(model)

    t0 = time.time()
    tuned_stats, tuned_recs = run_eval(model, tok, items, "halo-tuned")
    tuned_seconds = round(time.time() - t0, 1)
    print("TUNED(halo):", tuned_stats, flush=True)

    paired = {"both_correct": 0, "stock_only": 0, "tuned_only": 0, "both_wrong": 0}
    for a, b in zip(stock_recs, tuned_recs):
        if a["correct"] and b["correct"]:
            paired["both_correct"] += 1
        elif a["correct"]:
            paired["stock_only"] += 1
        elif b["correct"]:
            paired["tuned_only"] += 1
        else:
            paired["both_wrong"] += 1
    mean_stock = round(sum(r["gen_tokens"] for r in stock_recs) / len(stock_recs), 1)
    mean_tuned = round(sum(r["gen_tokens"] for r in tuned_recs) / len(tuned_recs), 1)

    RESULTS = {"run": f"halo-eval run-c tag={TAG} (one command: stock + tuned)",
               "base_model": BASE, "adapter": ADAPTER_PATH,
               "eval_dataset": f"MATH test ({src}), first {N_EVAL} of seed-{EVAL_SEED} shuffle (pre-committed)",
               "eval_indices": [it["test_index"] for it in items],
               "eval_max_new_tokens": EVAL_MAX_NEW, "decoding": "greedy (do_sample=False)",
               "stock": stock_stats, "stock_by_level": by_level(stock_recs),
               "stock_seconds": stock_seconds,
               "tuned": tuned_stats, "tuned_by_level": by_level(tuned_recs),
               "tuned_seconds": tuned_seconds,
               "paired": paired,
               "mean_gen_tokens": {"stock": mean_stock, "tuned": mean_tuned},
               "delta_points": round(100 * (tuned_stats["accuracy"] - stock_stats["accuracy"]), 2),
               "total_seconds": round(time.time() - t_start, 1)}
    with open(os.path.join(OUT, f"results_{TAG}.json"), "w") as f:
        json.dump(RESULTS, f, indent=2)
    with open(os.path.join(OUT, f"generations_{TAG}.jsonl"), "w") as f:
        for r in stock_recs:
            f.write(json.dumps({"side": "stock", **r}) + "\n")
        for r in tuned_recs:
            f.write(json.dumps({"side": f"{TAG}-tuned", **r}) + "\n")
    print("WROTE local run-c eval outputs; delta_points:", RESULTS["delta_points"], flush=True)
    print(json.dumps(RESULTS, indent=2), flush=True)

if __name__ == "__main__":
    main()
