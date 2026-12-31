"""Train one data mix from scratch and score it. Also: per-document scoring with a saved model.

  train_mix.py train SPEC.json          (one GPU; CUDA_VISIBLE_DEVICES picks it)
  train_mix.py score MODEL_DIR LANG COMP OUT.npy   (mean token loss per doc of COMP)

SPEC:
  {"name": str, "lang": str, "size": "proxy"|"base"|"large", "seed": int, "save": bool,
   "components": [
      {"comp": "real", "repeats": 4},                          # all docs
      {"comp": "syn",  "tokens": 25e6},                        # prefix of stored order (uniform sample)
      {"comp": "syn",  "idx": "sel/foo.npy", "tokens": 25e6},  # docs from a priority list, up to budget
      {"comp": "neigh", "tokens": 1e8, "repeats": 1}]}
A spec with "kind": "cpt" is handed to cpt_ceiling.py instead (LoRA CPT of a pretrained LLM).
Doc order of the whole mix is shuffled with the seed, packed into SEQ-token blocks.
Results: S4/dv/results/<name>.json with ppl and bits-per-byte on eval_dev and eval_test
plus per-doc NLL arrays (for bootstrap / paired comparisons).
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

S4 = Path(os.environ.get("S4_ROOT", "/root/s4"))
TP = S4 / "tok_parts"
SEQ = 512
SIZES = {
    "proxy": dict(n_embd=384, n_layer=6, n_head=6, lr=6e-4, micro=32, accum=1),
    "base": dict(n_embd=768, n_layer=12, n_head=12, lr=6e-4, micro=8, accum=4),
    "large": dict(n_embd=1024, n_layer=24, n_head=16, lr=3e-4, micro=4, accum=8),   # ~320M, ceiling A
}
WARMUP, WD, BETAS = 0.02, 0.1, (0.9, 0.95)
MIN_WARMUP = 100
# v1: proxy lr 1e-3, warmup 2% (seed instability: ace 495/502/854). v2: lr 6e-4, warmup max(100, 2%).
RECIPE = "v2"
# Commit this code was deployed from (written by deploy.sh); stored in every result.
_cv = S4 / "dv" / "CODE_VERSION"
CODE_VERSION = _cv.read_text().strip() if _cv.exists() else "unknown"


def load_comp(lang, comp):
    ids = np.load(TP / lang / f"{comp}.ids.npy", mmap_mode="r")
    off = np.load(TP / lang / f"{comp}.off.npy")
    return ids, off


def vocab_size(lang):
    from transformers import AutoTokenizer
    tok = {"ban": "tok/ban_16k", "cbn": "tok/cbn_only_16k"}.get(lang, f"tok/{lang}_16k")
    return len(AutoTokenizer.from_pretrained(str(S4 / tok)))


def select(lang, c):
    ids, off = load_comp(lang, c["comp"])
    n = len(off) - 1
    lens = np.diff(off)
    order = np.load(S4 / "dv" / c["idx"]) if "idx" in c else np.arange(n)
    if "tokens" in c:
        cum = np.cumsum(lens[order])
        k = int(np.searchsorted(cum, c["tokens"], side="right"))
        order = order[:k]
    return ids, off, order


def build_blocks(spec):
    rng = np.random.default_rng(spec["seed"])
    pieces, meta = [], []
    for c in spec["components"]:
        ids, off, order = select(spec["lang"], c)
        reps = int(c.get("repeats", 1))
        toks = int(np.diff(off)[order].sum())
        meta.append({**c, "docs": int(len(order)), "tokens": toks, "tokens_x_repeats": toks * reps})
        for _ in range(reps):
            pieces += [(ids, off, int(i)) for i in order]
    perm = rng.permutation(len(pieces))
    total = sum(int(p[1][p[2] + 1] - p[1][p[2]]) for p in pieces)
    buf = np.empty(total, dtype=np.uint16)
    pos = 0
    for j in perm:
        ids, off, i = pieces[j]
        a, b = off[i], off[i + 1]
        buf[pos:pos + b - a] = ids[a:b]
        pos += b - a
    nblk = total // SEQ
    return buf[: nblk * SEQ].reshape(nblk, SEQ), meta, total


def make_model(lang, size):
    from transformers import GPT2Config, GPT2LMHeadModel
    s = SIZES[size]
    cfg = GPT2Config(vocab_size=vocab_size(lang), n_positions=SEQ, n_embd=s["n_embd"],
                     n_layer=s["n_layer"], n_head=s["n_head"], resid_pdrop=0.0,
                     embd_pdrop=0.0, attn_pdrop=0.0, bos_token_id=0, eos_token_id=0)
    return GPT2LMHeadModel(cfg)


@torch.no_grad()
def doc_nll(model, lang, comp, bs=64, maxlen=SEQ, fast=False):
    """Per-doc (sum NLL, n predicted tokens), doc truncated to maxlen, EOS excluded.
    fast: cross-entropy on fp16 logits (feature scoring only; eval uses fp32)."""
    ids, off = load_comp(lang, comp)
    n = len(off) - 1
    lens = np.minimum(np.diff(off) - 1, maxlen)
    order = np.argsort(-lens)
    nll = np.zeros(n)
    cnt = np.zeros(n, dtype=np.int64)
    model.eval()
    for s in range(0, n, bs):
        idx = order[s:s + bs]
        L = int(lens[idx].max())
        if L < 2:
            continue
        x = np.zeros((len(idx), L), dtype=np.int64)
        m = np.zeros((len(idx), L), dtype=bool)
        for r, i in enumerate(idx):
            a = off[i]
            k = int(lens[i])
            x[r, :k] = ids[a:a + k]
            m[r, :k] = True
        xt = torch.from_numpy(x).cuda()
        mt = torch.from_numpy(m).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(xt, attention_mask=mt.long()).logits
        lg = logits[:, :-1] if fast else logits[:, :-1].float()
        lp = torch.nn.functional.cross_entropy(lg.reshape(-1, logits.size(-1)),
                                               xt[:, 1:].reshape(-1), reduction="none").view(len(idx), -1)
        mm = (mt[:, 1:] & mt[:, :-1]).float()
        nll[idx] = (lp * mm).sum(1).cpu().numpy()
        cnt[idx] = mm.sum(1).long().cpu().numpy()
        if fast and (s // bs) % 2000 == 0:
            print(f"  scored {s:,}/{n:,}", flush=True)
    return nll, cnt


def eval_set(model, lang, comp):
    nll, cnt = doc_nll(model, lang, comp)
    nbytes = np.load(TP / lang / f"{comp}.bytes.npy")
    ok = cnt > 0
    ppl = math.exp(nll[ok].sum() / cnt[ok].sum())
    # bits per byte over whole docs is not exact under truncation; docs here are short
    bpb = nll[ok].sum() / math.log(2) / nbytes[ok].sum()
    return {"ppl": round(ppl, 3), "bpb": round(float(bpb), 5), "tokens": int(cnt.sum()),
            "doc_nll": [round(float(v), 4) for v in nll], "doc_cnt": cnt.tolist()}


def train(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    if spec.get("kind") == "cpt":                # ceiling B: LoRA CPT of a pretrained LLM
        sys.path.insert(0, str(Path(__file__).parent))
        import cpt_ceiling
        return cpt_ceiling.run(spec_path)
    out = S4 / "dv" / "results" / f"{spec['name']}.json"
    if out.exists():
        print("exists", out)
        return
    torch.manual_seed(spec["seed"])
    s = SIZES[spec["size"]]
    blocks, meta, total = build_blocks(spec)
    model = make_model(spec["lang"], spec["size"]).cuda()
    nparams = sum(p.numel() for p in model.parameters())
    bs = s["micro"] * s["accum"]
    steps = len(blocks) // bs
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                             {"params": nodecay, "weight_decay": 0.0}], lr=s["lr"], betas=BETAS)
    warm = max(MIN_WARMUP, int(WARMUP * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else
        0.5 * (1 + math.cos(math.pi * min(1.0, (t - warm) / max(1, steps - warm)))))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(spec["seed"] + 1000)
    order = rng.permutation(len(blocks))
    model.train()
    t0 = time.time()
    log = []
    for step in range(steps):
        for a in range(s["accum"]):
            j = order[(step * s["accum"] + a) * s["micro"]:(step * s["accum"] + a + 1) * s["micro"]]
            x = torch.from_numpy(blocks[np.sort(j)].astype(np.int64)).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(x, labels=x).loss / s["accum"]
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % 200 == 0 or step == steps - 1:
            log.append([step, round(loss.item() * s["accum"], 4)])
            print(f"[{spec['name']}] step {step}/{steps} loss {loss.item() * s['accum']:.4f} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    secs = time.time() - t0
    res = {"recipe": RECIPE, "code": CODE_VERSION, "spec": spec, "data": meta, "total_tokens": total, "steps": steps,
           "params": nparams, "train_seconds": round(secs, 1), "loss_log": log,
           "host_gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
    for comp in ("eval_dev", "eval_test"):
        res[comp] = eval_set(model, spec["lang"], comp)
    if spec.get("save"):
        md = S4 / "dv" / "models" / spec["name"]
        model.save_pretrained(str(md))
        res["model_dir"] = str(md)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.rename(out)
    print(f"[{spec['name']}] DONE dev ppl {res['eval_dev']['ppl']} test ppl {res['eval_test']['ppl']} "
          f"{secs / 60:.1f} min", flush=True)


def score(model_dir, lang, comp, out_npy):
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained(model_dir).cuda().half()
    nll, cnt = doc_nll(model, lang, comp, bs=64, maxlen=256, fast=True)
    mean = np.where(cnt > 0, nll / np.maximum(cnt, 1), np.nan)
    np.save(out_npy, mean.astype(np.float32))
    print("scored", comp, len(mean), float(np.nanmean(mean)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2])
    elif sys.argv[1] == "score":
        score(*sys.argv[2:6])
