#!/usr/bin/env python3
"""Halo Competition v2 — STAGE 1: stock eval on MATH + STaR sampling.

Replaces the failed v1 approach (MetaMathQA SFT on saturated GSM8K):
- Eval target: MATH *test* split, pre-committed slice = first 500 of a
  seed-123 shuffle of all 5,000 test problems (fixed before any results).
- Training data: rejection sampling (STaR) from the STOCK model on MATH
  *training*-split problems only. Keep solutions whose \\boxed answer
  matches gold under the shared scorer; truncate right after the final
  boxed answer so endings are clean and in the model's own style.
Outputs are uploaded to the v2 repo as they complete (stock results first,
then the sampled dataset, refreshed periodically during sampling).
"""
import json, os, re, time, random, hashlib
import torch
from datasets import load_dataset
from huggingface_hub import HfApi

BASE = "google/gemma-4-12B-it"
REPO = "ScAGI/halo-gemma4-12b-maths-lora-v2"
EVAL_SEED = 123
N_EVAL = 500
EVAL_MAX_NEW = 1024
SAMPLE_SEED = 42
SAMPLE_K = 4
SAMPLE_TEMP = 0.8
SAMPLE_TOP_P = 0.95
SAMPLE_MAX_NEW = 640
PROBLEMS_PER_BATCH = 12
TARGET_EXAMPLES = 4200
MAX_PROBLEMS = 3000
MAX_KEEP_PER_PROBLEM = 2
INSTRUCTION = "\n\nPlease reason step by step, and put your final answer in \\boxed{}."

t_start = time.time()
api = HfApi(token=os.environ["HF_TOKEN"])

# ---------------- shared scorer ----------------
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

def boxed_end(text):
    """Index just past the closing brace of the LAST \\boxed{...}, or None."""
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
                return j + 1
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

def load_math():
    # EleutherAI/hendrycks_math ships per-subject configs only (no "all");
    # concatenate in this fixed order -> deterministic 7,500 train / 5,000 test.
    from datasets import concatenate_datasets
    trs, tes = [], []
    for cfg in MATH_CONFIGS:
        trs.append(load_dataset("EleutherAI/hendrycks_math", cfg, split="train"))
        tes.append(load_dataset("EleutherAI/hendrycks_math", cfg, split="test"))
    tr = concatenate_datasets(trs)
    te = concatenate_datasets(tes)
    src = "EleutherAI/hendrycks_math (7 subject configs concatenated in fixed order)"
    print("MATH source:", src, "| train", len(tr), "| test", len(te), flush=True)
    return tr, te, src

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

# ---------------- generation helpers ----------------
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

@torch.no_grad()
def sample_star(model, tok, train_ds):
    model.eval()
    tok.padding_side = "left"
    stop_ids = stop_id_set(model, tok)
    order = list(range(len(train_ds)))
    random.Random(SAMPLE_SEED).shuffle(order)
    examples, seen = [], set()
    problems_tried = problems_with_keep = gens = 0
    t0 = time.time()
    last_upload = 0
    for start in range(0, min(MAX_PROBLEMS, len(order)), PROBLEMS_PER_BATCH):
        if len(examples) >= TARGET_EXAMPLES:
            break
        chunk_idx = order[start:start + PROBLEMS_PER_BATCH]
        chunk = []
        for i in chunk_idx:
            row = train_ds[i]
            gold = extract_boxed(row["solution"])
            if gold is None:
                continue
            chunk.append({"train_index": i, "problem": row["problem"], "gold": gold,
                          "level": row.get("level", ""), "type": row.get("type", "")})
        if not chunk:
            continue
        prompts = []
        for it in chunk:
            prompts.extend([make_prompt(tok, it["problem"])] * SAMPLE_K)
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        out = model.generate(**enc, max_new_tokens=SAMPLE_MAX_NEW, do_sample=True,
                             temperature=SAMPLE_TEMP, top_p=SAMPLE_TOP_P,
                             pad_token_id=tok.pad_token_id)
        gens += len(prompts)
        for j, it in enumerate(chunk):
            kept_here = 0
            for k in range(SAMPLE_K):
                if kept_here >= MAX_KEEP_PER_PROBLEM or len(examples) >= TARGET_EXAMPLES:
                    break
                gen = out[j * SAMPLE_K + k][enc["input_ids"].shape[1]:]
                gen_list = gen.tolist()
                stop_pos = next((x for x, t in enumerate(gen_list) if t in stop_ids), None)
                eff = gen_list[:stop_pos] if stop_pos is not None else gen_list
                text = tok.decode(eff, skip_special_tokens=True)
                pred = extract_boxed(text)
                if pred is None or not answers_match(pred, it["gold"]):
                    continue
                end = boxed_end(text)
                if end is None:
                    continue
                resp = text[:end].strip()
                if len(resp) < 40 or len(resp) > 6000:
                    continue
                key = hashlib.md5((resp[:200]).encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                examples.append({"train_index": it["train_index"], "problem": it["problem"],
                                 "response": resp, "gold": normalize_answer(it["gold"]),
                                 "level": it["level"], "type": it["type"]})
                kept_here += 1
            problems_tried += 1
            if kept_here:
                problems_with_keep += 1
        print(f"[sample] problems={problems_tried} with_keep={problems_with_keep} "
              f"examples={len(examples)} gens={gens} elapsed={round(time.time()-t0)}s", flush=True)
        if len(examples) - last_upload >= 600:
            last_upload = len(examples)
            write_and_upload_star(examples, partial=True)
    stats = {"problems_tried": problems_tried, "problems_with_keep": problems_with_keep,
             "generations": gens, "examples": len(examples),
             "seconds": round(time.time() - t0, 1)}
    return examples, stats

def write_and_upload_star(examples, partial=False):
    path = "/tmp/star_train.jsonl"
    with open(path, "w") as f:
        for e in examples:
            f.write(json.dumps(e) + "\n")
    try:
        api.upload_file(path_or_fileobj=path, path_in_repo="star_train.jsonl", repo_id=REPO)
        print(f"[upload] star_train.jsonl ({len(examples)} examples, partial={partial})", flush=True)
    except Exception as e:
        print("[upload] star failed:", e, flush=True)

# ---------------- main ----------------
def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa", device_map="cuda")
    except Exception as e:
        print("AutoModelForCausalLM failed, trying ImageTextToText:", e, flush=True)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16,
                                                            attn_implementation="sdpa", device_map="cuda")
    train_ds, test_ds, src = load_math()
    items = eval_slice(test_ds)

    results = {"base_model": BASE, "stage": "stage1",
               "eval_dataset": f"MATH test ({src}), first {N_EVAL} of seed-{EVAL_SEED} shuffle (pre-committed)",
               "eval_indices": [it["test_index"] for it in items],
               "eval_max_new_tokens": EVAL_MAX_NEW, "decoding": "greedy (do_sample=False)"}
    t0 = time.time()
    stock_stats, stock_recs = run_eval(model, tok, items, "stock")
    results["stock"] = stock_stats
    results["stock_seconds"] = round(time.time() - t0, 1)
    print("STOCK:", stock_stats, flush=True)
    # per-level breakdown
    by_level = {}
    for r in stock_recs:
        lv = by_level.setdefault(r["level"], {"n": 0, "correct": 0})
        lv["n"] += 1
        lv["correct"] += int(r["correct"])
    results["stock_by_level"] = by_level
    print("STOCK BY LEVEL:", by_level, flush=True)

    with open("/tmp/stock_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("/tmp/stock_generations.jsonl", "w") as f:
        for r in stock_recs:
            f.write(json.dumps({"side": "stock", **r}) + "\n")
    api.upload_file(path_or_fileobj="/tmp/stock_results.json", path_in_repo="stock_results.json", repo_id=REPO)
    api.upload_file(path_or_fileobj="/tmp/stock_generations.jsonl", path_in_repo="stock_generations.jsonl", repo_id=REPO)
    print("[upload] stock results uploaded", flush=True)

    examples, sstats = sample_star(model, tok, train_ds)
    results["sampling"] = {"k": SAMPLE_K, "temperature": SAMPLE_TEMP, "top_p": SAMPLE_TOP_P,
                           "max_new_tokens": SAMPLE_MAX_NEW, "seed": SAMPLE_SEED, **sstats}
    print("SAMPLING:", sstats, flush=True)
    write_and_upload_star(examples, partial=False)
    with open("/tmp/stock_results.json", "w") as f:
        json.dump(results, f, indent=2)
    api.upload_file(path_or_fileobj="/tmp/stock_results.json", path_in_repo="stock_results.json", repo_id=REPO)
    results["total_seconds"] = round(time.time() - t_start, 1)
    print("STAGE1 DONE:", json.dumps(results["stock"]), "| sampling:", json.dumps(sstats), flush=True)

if __name__ == "__main__":
    main()
