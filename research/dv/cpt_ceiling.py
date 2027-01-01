"""Ceiling B: LoRA continued pretraining of a pretrained LLM on S4 text, scored in bits per byte.

Run through train_mix.py (a spec with "kind": "cpt"), so the GPU workers need no change.

SPEC:
  {"name": str, "kind": "cpt", "lang": str, "seed": int,
   "base": "/root/models/hf/Llama-SEA-LION-v3-8B-IT", "load_4bit": true,
   "budget": 1e7,                 # optimiser tokens (base-tokenizer tokens incl. repeats); 0 = eval only
   "max_steps": optional int,     # smoke tests
   "components": [{"comp": "real", "repeats": 2.5},             # fractional = floor copies + shuffled prefix
                  {"comp": "syn", "idx": "sel/syn_noleak_ban.npy", "frac": 0.25},
                  {"comp": "neigh", "frac": 0.25}],               # frac = share of the budget left after real
   "save": bool}

Eval (eval_dev, eval_test of S4/parts): each doc as BOS + doc tokens; bpb_all counts every token's NLL,
bpb_skip1 drops the first doc token (the from-scratch eval never predicts a doc's first token), both
over all utf-8 bytes of the doc. The base model is scored too ("base_eval") unless budget is 0, in which
case only the base is scored.
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

S4 = Path(os.environ.get("S4_ROOT", "/root/s4"))
SEQ = 1024
# 16 blocks x 1024 = 16K tokens per optimiser step; spec "micro" (default 2) sets the micro-batch
LR, WARMUP = 1e-4, 0.03
_cv = S4 / "dv" / "CODE_VERSION"
CODE_VERSION = _cv.read_text().strip() if _cv.exists() else "unknown"


def texts(lang, comp):
    from datasets import load_from_disk
    return load_from_disk(str(S4 / "parts" / lang / comp))["text"]


def load(spec):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec["base"])
    kw = {"dtype": torch.float16, "device_map": {"": 0}}
    if spec.get("load_4bit"):
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(spec["base"], **kw)
    return tok, model


def bos_id(tok):
    return tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id


@torch.no_grad()
def evaluate(model, tok, lang, comp, max_tok=2048):
    docs = texts(lang, comp)
    b = bos_id(tok)
    enc = [[b] + tok(t, add_special_tokens=False)["input_ids"][:SEQ - 1] for t in docs]
    nbytes = np.array([len(t.encode("utf-8")) for t in docs])
    nll_all = np.zeros(len(docs))
    nll_first = np.zeros(len(docs))
    order = np.argsort([-len(e) for e in enc])
    model.eval()
    # batches capped at max_tok padded tokens: fp32 logits over a 128K vocab are 0.5 MB per token
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * len(enc[cur[0]]) > max_tok:
            batches.append(cur)
            cur = []
        cur.append(i)
    batches.append(cur)
    for idx in batches:
        idx = np.array(idx)
        L = max(len(enc[i]) for i in idx)
        x = torch.full((len(idx), L), b, dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(enc[i])] = torch.tensor(enc[i])
            m[r, :len(enc[i])] = 1
        x, m = x.cuda(), m.cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=x, attention_mask=m).logits
        lp = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                               x[:, 1:].reshape(-1), reduction="none").view(len(idx), -1)
        mm = m[:, 1:].float()
        nll_all[idx] = (lp * mm).sum(1).cpu().numpy()
        nll_first[idx] = lp[:, 0].cpu().numpy()
    ntok = sum(len(e) - 1 for e in enc)
    return {"bpb_all": round(float(nll_all.sum() / math.log(2) / nbytes.sum()), 5),
            "bpb_skip1": round(float((nll_all - nll_first).sum() / math.log(2) / nbytes.sum()), 5),
            "ppl_all": round(math.exp(nll_all.sum() / ntok), 3), "tokens": int(ntok),
            "doc_nll": [round(float(v), 4) for v in nll_all]}


def build_blocks(spec, tok):
    """Tokenise the selected docs (base tokenizer), repeat/sample to the budget, pack BOS-headed blocks."""
    rng = np.random.default_rng(spec["seed"])
    lang, budget = spec["lang"], float(spec["budget"])
    b, eos = bos_id(tok), tok.eos_token_id
    pieces, meta, used = [], [], 0
    for c in spec["components"]:
        docs = texts(lang, c["comp"])
        order = np.load(S4 / "dv" / c["idx"]) if "idx" in c else rng.permutation(len(docs))
        if c["comp"] == "real":
            enc = [tok(docs[int(i)], add_special_tokens=False)["input_ids"] + [eos] for i in order]
            lens = np.array([len(e) for e in enc])
            r = float(c.get("repeats", 1))
            want = r * lens.sum()
            sel = []
            for _ in range(int(r)):
                sel += enc
            k = int(np.searchsorted(np.cumsum(lens), (r - int(r)) * lens.sum(), side="right"))
            sel += enc[:k]
        else:
            want = c["frac"] * spec["_rest"]
            sel, got = [], 0
            for i in order:
                e = tok(docs[int(i)], add_special_tokens=False)["input_ids"] + [eos]
                sel.append(e)
                got += len(e)
                if got >= want:
                    break
        n = sum(len(e) for e in sel)
        used += n
        meta.append({**c, "docs": len(sel), "tokens": int(n)})
        pieces += sel
        if c["comp"] == "real":
            spec["_rest"] = max(0.0, budget - used)
    perm = rng.permutation(len(pieces))
    flat = np.fromiter((t for j in perm for t in pieces[j]), dtype=np.int64)
    body = SEQ - 1
    nblk = len(flat) // body
    blocks = np.concatenate([np.full((nblk, 1), b), flat[:nblk * body].reshape(nblk, body)], 1)
    return blocks, meta


def run(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    out = S4 / "dv" / "results" / f"{spec['name']}.json"
    if out.exists():
        print("exists", out)
        return
    torch.manual_seed(spec["seed"])
    tok, model = load(spec)
    res = {"code": CODE_VERSION, "spec": spec, "kind": "cpt"}
    t0 = time.time()
    res["base_eval"] = {c: evaluate(model, tok, spec["lang"], c) for c in ("eval_dev", "eval_test")}
    print(f"[{spec['name']}] base dev bpb {res['base_eval']['eval_dev']['bpb_all']} "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    if float(spec.get("budget", 0)) > 0:
        from peft import LoraConfig, get_peft_model
        spec["_rest"] = float(spec["budget"])
        blocks, meta = build_blocks(spec, tok)
        spec.pop("_rest", None)
        # not prepare_model_for_kbit_training: it upcasts embeddings + lm_head to fp32 (~4 GB on 8B)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        for p in model.parameters():          # fp32 adapters under fp16 autocast
            if p.requires_grad:
                p.data = p.data.float()
        params = [p for p in model.parameters() if p.requires_grad]
        MICRO, ACCUM = int(spec.get("micro", 2)), 16 // int(spec.get("micro", 2))
        steps = len(blocks) // (MICRO * ACCUM)
        if spec.get("max_steps"):
            steps = min(steps, int(spec["max_steps"]))
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        warm = max(10, int(WARMUP * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda t: (t + 1) / warm if t < warm else
            0.5 * (1 + math.cos(math.pi * min(1.0, (t - warm) / max(1, steps - warm)))))
        scaler = torch.amp.GradScaler("cuda")
        order = np.random.default_rng(spec["seed"] + 1000).permutation(len(blocks))
        model.train()
        log, t1 = [], time.time()
        for step in range(steps):
            for a in range(ACCUM):
                j = order[(step * ACCUM + a) * MICRO:(step * ACCUM + a + 1) * MICRO]
                x = torch.from_numpy(blocks[np.sort(j)]).cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=x, labels=x).loss / ACCUM
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            if step % 20 == 0 or step == steps - 1:
                el = time.time() - t1
                log.append([step, round(loss.item() * ACCUM, 4), round(el, 1)])
                print(f"[{spec['name']}] step {step}/{steps} loss {loss.item() * ACCUM:.4f} "
                      f"{(step + 1) * MICRO * ACCUM * SEQ / max(el, 1e-6):.0f} tok/s", flush=True)
        res.update(data=meta, blocks=int(len(blocks)), steps=steps, micro=MICRO, train_seconds=round(time.time() - t1, 1),
                   tok_per_s=round(steps * MICRO * ACCUM * SEQ / max(time.time() - t1, 1e-6), 1), loss_log=log)
        res["eval"] = {c: evaluate(model, tok, spec["lang"], c) for c in ("eval_dev", "eval_test")}
        print(f"[{spec['name']}] tuned dev bpb {res['eval']['eval_dev']['bpb_all']}", flush=True)
        if spec.get("save"):
            md = S4 / "dv" / "models" / spec["name"]
            model.save_pretrained(str(md))
            res["model_dir"] = str(md)
    res["host_gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.rename(out)
