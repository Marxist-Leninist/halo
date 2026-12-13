#!/usr/bin/env python3
"""Token-level fidelity check: run_stage2.py (script) vs Halo SFT chat path.

Runs on goddess-mcp (CPU). Reads the ScAGI HF token from the root-only file
inside this process only; never prints it.

For every row of star_train.jsonl (1,222) builds:
  A) script ids/labels  — exact run_stage2.build_train logic (stock template).
  B) Halo ids/labels    — conversation rendered with a candidate chat template,
     tokenized the way halo.data.chat_render.tokenize_rendered does, labels from
     a faithful port of halo.data.completion_spans.resolve_completion_spans
     (PADDED policy: include_marker=True, bound_by_next_start=True,
     eos_fallback_to_end=False) for single-turn rows.
Reports aggregate equality/difference stats as JSON on stdout (last line).
"""
import json, os, sys, random

TOKEN_PATH = "/opt/goddess/hf_repo_coord/secrets/hf_token_scagi"
BASE = "google/gemma-4-12B-it"
REPO = "ScAGI/halo-gemma4-12b-maths-lora-v2"
INSTRUCTION = "\n\nPlease reason step by step, and put your final answer in \\boxed{}."
END_IDS = [106, 107]
MAX_LEN = 1536
SEED = 42
WORK = "/tmp/halo3"

def main():
    with open(TOKEN_PATH) as f:
        token = f.read().strip()
    os.environ["HF_TOKEN"] = token

    from huggingface_hub import hf_hub_download, HfApi
    from transformers import AutoTokenizer
    import json as js

    api = HfApi(token=token)
    # --- base model small files ---
    tok = AutoTokenizer.from_pretrained(BASE, token=token)
    cfg = js.load(open(hf_hub_download(BASE, "config.json", token=token)))
    gencfg = js.load(open(hf_hub_download(BASE, "generation_config.json", token=token)))

    # --- dataset + published adapter config ---
    star_path = hf_hub_download(REPO, "star_train.jsonl", repo_type="model", token=token)
    rows = [js.loads(l) for l in open(star_path)]
    adp_cfg_path = hf_hub_download(REPO, "adapter/adapter_config.json", repo_type="model", token=token)
    adp_cfg = js.load(open(adp_cfg_path))
    info = api.model_info(REPO, files_metadata=True)
    adp_files = {s.rfilename: s.size for s in info.siblings if s.rfilename.startswith("adapter/")}

    out = {"n_rows_file": len(rows),
           "adapter_config_target_modules": adp_cfg.get("target_modules"),
           "adapter_config_r": adp_cfg.get("r"), "adapter_config_alpha": adp_cfg.get("lora_alpha"),
           "adapter_files": adp_files,
           "tokenizer_eos": tok.eos_token_id, "tokenizer_pad": tok.pad_token_id,
           "tokenizer_bos": tok.bos_token_id,
           "config_eos": cfg.get("eos_token_id"), "text_config_eos": (cfg.get("text_config") or {}).get("eos_token_id"),
           "gencfg_eos": gencfg.get("eos_token_id")}

    # Halo resolve_eos_token_ids: tokenizer eos | config eos (top, else text_config) | gencfg eos, minus pad
    eos = set()
    def add(v):
        if isinstance(v, int): eos.add(v)
        elif isinstance(v, (list, tuple)): eos.update(x for x in v if isinstance(x, int))
    add(tok.eos_token_id); add(cfg.get("eos_token_id"))
    if cfg.get("eos_token_id") is None: add((cfg.get("text_config") or {}).get("eos_token_id"))
    declared = set(eos)
    served = set()
    add2 = gencfg.get("eos_token_id")
    if isinstance(add2, int): served = {add2}
    elif isinstance(add2, (list, tuple)): served = {x for x in add2 if isinstance(x, int)}
    served -= declared
    served.discard(tok.pad_token_id)
    eos |= served
    out["halo_eos_set"] = sorted(eos)

    # empty-string probe (tokenize_rendered specials logic)
    empty_ids = tok("", add_special_tokens=True)["input_ids"]
    out["empty_ids"] = empty_ids
    adds_bos = bool(empty_ids) and empty_ids[0] == tok.bos_token_id
    out["adds_leading_bos"] = adds_bos

    def halo_tokenize(text):
        if adds_bos:
            if tok.bos_token and text.startswith(tok.bos_token):
                text = text[len(tok.bos_token):]
            return tok(text, add_special_tokens=True)["input_ids"]
        return tok(text, add_special_tokens=True)["input_ids"]

    # ---------------- script side (exact) ----------------
    def make_prompt(tok_, problem):
        msgs = [{"role": "user", "content": problem + INSTRUCTION}]
        return tok_.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    shuffled = list(rows)
    random.Random(SEED).shuffle(shuffled)
    script = []
    for row in shuffled:
        prompt_txt = make_prompt(tok, row["problem"])
        prompt_ids = tok(prompt_txt, add_special_tokens=False)["input_ids"]
        resp_ids = tok(row["response"], add_special_tokens=False)["input_ids"]
        full = prompt_ids + resp_ids + END_IDS
        if len(full) > MAX_LEN:
            continue
        labels = [-100] * len(prompt_ids) + resp_ids + END_IDS
        script.append((full, labels))
    out["script_examples"] = len(script)

    # ---------------- halo side ----------------
    halo_jinja = open(os.path.join(WORK, "gemma4-chat.jinja")).read()
    stock_template = tok.chat_template

    def halo_labels(ids, marker_ids):
        # find marker occurrences
        m = len(marker_ids)
        starts = [i for i in range(len(ids) - m + 1) if ids[i:i + m] == marker_ids]
        if not starts:
            return None
        s = starts[0]
        # upper bound: next marker start or next <|turn>-opened turn not matching marker; single-turn rows -> len
        upper = starts[1] if len(starts) > 1 else len(ids)
        turn_opener = marker_ids[0]
        for k in range(s + m, upper):
            if ids[k] == turn_opener and ids[k:k + m] != marker_ids:
                upper = k
                break
        end = next((k for k in range(s, upper) if ids[k] in eos), -1)
        if end == -1:
            return [-100] * len(ids)
        labels = [-100] * len(ids)
        for k in range(s, end + 1):
            labels[k] = ids[k]
        return labels

    def run_variant(name, template, marker_text):
        tok.chat_template = template
        marker_ids = tok(marker_text, add_special_tokens=False)["input_ids"]
        n_id_eq = 0; label_diff_tokens = 0; rows_compared = 0
        diff_hist = {}
        first_bad = None
        marker_in_render = 0
        for idx, row in enumerate(shuffled):
            if idx >= len(script):
                break
            conv = [{"role": "user", "content": row["problem"] + INSTRUCTION},
                    {"role": "assistant", "content": row["response"]}]
            text = tok.apply_chat_template(conv, tokenize=False)
            if marker_text in text:
                marker_in_render += 1
            ids = halo_tokenize(text)
            labels = halo_labels(ids, marker_ids)
            s_ids, s_labels = script[idx]
            rows_compared += 1
            if ids == s_ids:
                n_id_eq += 1
            elif first_bad is None:
                first_bad = {"row": idx, "script_len": len(s_ids), "halo_len": len(ids),
                             "script_tail": s_ids[-8:], "halo_tail": ids[-8:],
                             "script_head": s_ids[:12], "halo_head": ids[:12]}
            if labels is not None:
                d = sum(1 for a, b in zip(labels, s_labels) if (a == -100) != (b == -100))
                d += abs(len(labels) - len(s_labels))
                label_diff_tokens += d
                diff_hist[d] = diff_hist.get(d, 0) + 1
        out[name] = {"rows": rows_compared, "ids_identical": n_id_eq,
                     "marker_in_render_rows": marker_in_render,
                     "label_mask_diff_tokens_total": label_diff_tokens,
                     "label_mask_diff_hist": diff_hist, "first_bad": first_bad,
                     "marker_ids": marker_ids, "marker_len": len(marker_ids)}

    M_FULL = "<|turn>model\n<|channel>thought\n<channel|>"
    M_SHORT = "<|turn>model\n"
    run_variant("halo_jinja_full_marker", halo_jinja, M_FULL)
    run_variant("stock_full_marker", stock_template, M_FULL)
    run_variant("stock_short_marker", stock_template, M_SHORT)

    # generation-prompt text comparison stock vs halo jinja (first row)
    tok.chat_template = stock_template
    gp_stock = make_prompt(tok, shuffled[0]["problem"])
    tok.chat_template = halo_jinja
    gp_halo = make_prompt(tok, shuffled[0]["problem"])
    out["gen_prompt_stock_eq_halo"] = gp_stock == gp_halo
    if gp_stock != gp_halo:
        out["gen_prompt_stock_tail"] = gp_stock[-120:]
        out["gen_prompt_halo_tail"] = gp_halo[-120:]
    tok.chat_template = stock_template
    print("COMPARE_JSON:" + json.dumps(out))

if __name__ == "__main__":
    main()
