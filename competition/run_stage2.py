#!/usr/bin/env python3
"""Halo Competition v2 — STAGE 2: LoRA SFT on STaR data + tuned eval.

Trains on the verified self-generated dataset produced by stage 1
(star_train.jsonl in this repo), then evaluates the tuned model on the
SAME pre-committed MATH test slice with identical settings as the stock
eval. Recipe knobs come from env vars so the single allowed iteration can
adjust without new code: HALO_LR (default 5e-5), HALO_EPOCHS (default 1),
HALO_MAX_EXAMPLES (default 0 = all), HALO_SUFFIX (default "" -> results
file names results.json / generations.jsonl; iteration uses "_r2").
"""
import json, os, re, time, random
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

BASE = "google/gemma-4-12B-it"
REPO = "ScAGI/halo-gemma4-12b-maths-lora-v2"
SEED = 42
EVAL_SEED = 123
N_EVAL = 500
EVAL_MAX_NEW = 1024
MAX_LEN = 1536
LR = float(os.environ.get("HALO_LR", "5e-5"))
EPOCHS = float(os.environ.get("HALO_EPOCHS", "1"))
MAX_EXAMPLES = int(os.environ.get("HALO_MAX_EXAMPLES", "0"))
SUFFIX = os.environ.get("HALO_SUFFIX", "")
INSTRUCTION = "\n\nPlease reason step by step, and put your final answer in \\boxed{}."

t_start = time.time()
api = HfApi(token=os.environ["HF_TOKEN"])

# ---------------- shared scorer (identical to stage 1) ----------------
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
        tes.append(load_dataset("EleutherAI/hendrycks_math", cfg, split="test"))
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

# ---------------- training data ----------------
def build_train(tok):
    # Exact inference format, as in v1: generation prompt (with the model's
    # thought-channel scaffold) + response + turn-close ids [106, 107].
    END_IDS = [106, 107]
    path = hf_hub_download(repo_id=REPO, filename="star_train.jsonl", token=os.environ["HF_TOKEN"])
    rows = [json.loads(l) for l in open(path)]
    random.Random(SEED).shuffle(rows)
    if MAX_EXAMPLES:
        rows = rows[:MAX_EXAMPLES]
    examples, skipped = [], 0
    for row in rows:
        prompt_txt = make_prompt(tok, row["problem"])
        prompt_ids = tok(prompt_txt, add_special_tokens=False)["input_ids"]
        resp_ids = tok(row["response"], add_special_tokens=False)["input_ids"]
        full_ids = prompt_ids + resp_ids + END_IDS
        if len(full_ids) > MAX_LEN:
            skipped += 1
            continue
        labels = [-100] * len(prompt_ids) + resp_ids + END_IDS
        examples.append({"input_ids": full_ids, "labels": labels})
    print(f"train examples: {len(examples)} (skipped {skipped} over {MAX_LEN} tok)", flush=True)
    return examples

class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id
    def __call__(self, feats):
        maxlen = max(len(f["input_ids"]) for f in feats)
        input_ids, labels, attn = [], [], []
        for f in feats:
            n = len(f["input_ids"]); pad = maxlen - n
            input_ids.append(f["input_ids"] + [self.pad_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attn.append([1] * n + [0] * pad)
        return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attn)}

# ---------------- main ----------------
def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", flush=True)
    print(f"recipe: lr={LR} epochs={EPOCHS} max_examples={MAX_EXAMPLES} suffix={SUFFIX!r}", flush=True)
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
    model.config.use_cache = False

    stock_path = hf_hub_download(repo_id=REPO, filename="stock_results.json", token=os.environ["HF_TOKEN"])
    stock_results = json.load(open(stock_path))
    stock_stats = stock_results["stock"]
    print("STOCK (from stage 1):", stock_stats, flush=True)

    from peft import LoraConfig, get_peft_model
    train_data = build_train(tok)
    if not train_data:
        raise RuntimeError("build_train produced 0 examples - aborting")
    steps_per_epoch = max(1, len(train_data) // 16)
    warmup = max(5, int(0.03 * steps_per_epoch * EPOCHS))
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    args = TrainingArguments(
        output_dir="/tmp/train_out", per_device_train_batch_size=8, gradient_accumulation_steps=2,
        num_train_epochs=EPOCHS, learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=warmup,
        logging_steps=20, save_strategy="no", report_to=[], seed=SEED, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch")
    trainer = Trainer(model=model, args=args, train_dataset=train_data, data_collator=Collator(tok.pad_token_id))
    t0 = time.time()
    trainer.train()
    train_seconds = round(time.time() - t0, 1)
    adapter_dir = "/tmp/adapter" + (SUFFIX or "")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    print("adapter saved; train_seconds:", train_seconds, flush=True)

    model.config.use_cache = True
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    test_ds, src = load_math_test()
    items = eval_slice(test_ds)
    t0 = time.time()
    tuned_stats, tuned_recs = run_eval(model, tok, items, "tuned")
    tuned_seconds = round(time.time() - t0, 1)
    print("TUNED:", tuned_stats, flush=True)
    by_level = {}
    for r in tuned_recs:
        lv = by_level.setdefault(r["level"], {"n": 0, "correct": 0})
        lv["n"] += 1
        lv["correct"] += int(r["correct"])

    RESULTS = {"base_model": BASE, "seed": SEED,
               "eval_dataset": stock_results.get("eval_dataset"),
               "eval_indices": stock_results.get("eval_indices"),
               "eval_max_new_tokens": EVAL_MAX_NEW, "decoding": "greedy (do_sample=False)",
               "train_dataset": "STaR rejection sampling from stock model on MATH train split (stage 1)",
               "sampling": stock_results.get("sampling"),
               "n_train_actual": len(train_data),
               "hyperparams": {"lora_r": 16, "lora_alpha": 32, "lr": LR, "epochs": EPOCHS,
                               "eff_batch": 16, "max_len": MAX_LEN, "optim": "adamw_torch", "bf16": True},
               "stock": stock_stats, "stock_by_level": stock_results.get("stock_by_level"),
               "tuned": tuned_stats, "tuned_by_level": by_level,
               "train_seconds": train_seconds, "eval_tuned_seconds": tuned_seconds,
               "delta_points": round(100 * (tuned_stats["accuracy"] - stock_stats["accuracy"]), 2),
               "total_seconds": round(time.time() - t_start, 1)}
    res_name = f"results{SUFFIX}.json"
    gen_name = f"generations{SUFFIX}.jsonl"
    with open(f"/tmp/{res_name}", "w") as f:
        json.dump(RESULTS, f, indent=2)
    stock_gen_path = hf_hub_download(repo_id=REPO, filename="stock_generations.jsonl", token=os.environ["HF_TOKEN"])
    with open(f"/tmp/{gen_name}", "w") as f:
        for line in open(stock_gen_path):
            f.write(line)
        for r in tuned_recs:
            f.write(json.dumps({"side": "tuned", **r}) + "\n")
    api.upload_folder(folder_path=adapter_dir, repo_id=REPO, path_in_repo="adapter" + SUFFIX)
    api.upload_file(path_or_fileobj=f"/tmp/{res_name}", path_in_repo=res_name, repo_id=REPO)
    api.upload_file(path_or_fileobj=f"/tmp/{gen_name}", path_in_repo=gen_name, repo_id=REPO)
    print("UPLOADED stage2 outputs; delta_points:", RESULTS["delta_points"], flush=True)
    print(json.dumps(RESULTS, indent=2), flush=True)

if __name__ == "__main__":
    main()
