#!/usr/bin/env python
"""Run a generation pilot through transformers + PEFT instead of llama.cpp.

Why not the usual taco/llama.cpp path: llama.cpp on taco is pinned at a commit
that predates Gemma4, and the Gemma-SEA-LION-v4.5 GGUF in use was downloaded
pre-built rather than converted here -- so there is no way to serve a LoRA-tuned
Gemma4 through it without first proving a fresh conversion works. A pilot is
~1,200 documents, which is small enough to generate directly from the adapter
and skips the conversion risk entirely.

Prompts come from the SAME frozen bundle, by the same indices, as the run being
compared against. That is the whole point -- a generator comparison where the
prompts differ measures the prompts. `--match-run` reads the indices straight
out of an existing pilot's shards rather than trusting them to line up.

Output matches taco_generate.py's shard format so research/score_pilot.py can
read both without knowing which produced which.

    .venv-gemma4/bin/python research/pilot_generate_hf.py \
        --base aisingapore/Gemma-SEA-LION-v4.5-E2B-IT \
        --adapter models/GemmaSL45-E2B-cbn-lora \
        --bundle research/bundles/cirebonese_p4_r2.jsonl.gz \
        --match-run dataset/synthetic_raw/pilot_cbn_sealion_tuned \
        --outdir dataset/synthetic_raw/pilot_cbn_gemma45_tuned
"""
from __future__ import annotations
import argparse
import glob
import gzip
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_bundle(path):
    with gzip.open(path, "rt") as fh:
        meta = json.loads(fh.readline())
        items = [json.loads(l) for l in fh if l.strip()]
    return meta, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None,
                    help="omit to pilot the UNTUNED base, which is the control")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--match-run", default=None,
                    help="existing pilot dir; reuse exactly its src_i values")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="MATCH THE RUN BEING COMPARED AGAINST. The llama.cpp "
                         "pilots pass --repeat-penalty 1.1 because the "
                         "Cirebonese-tuned models loop without it; generating "
                         "the other arm at 1.0 hands it a higher repetition "
                         "rate and the production filter then rejects more of "
                         "it, which reads as a worse generator. Note the two "
                         "are not identical: llama.cpp penalises over a sliding "
                         "window of recent tokens, HF over the whole sequence. "
                         "Closer than 1.0 vs 1.1, but not the same knob.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--load-4bit", action="store_true",
                    help="NF4. REQUIRED for an 8B on a 16GB card, and once ANY "
                         "arm of a comparison needs it, every arm must use it: "
                         "F79 was decided against a generator that had a "
                         "precision advantage, and only survived because the "
                         "advantaged model lost anyway.")
    ap.add_argument("--shard-size", type=int, default=5000)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta, items = load_bundle(a.bundle)
    by_i = {it["i"]: it for it in items}

    if a.match_run:
        want = []
        for f in sorted(glob.glob(os.path.join(a.match_run, "shard_*.jsonl"))):
            for line in open(f):
                want.append(json.loads(line)["src_i"])
        missing = [i for i in want if i not in by_i]
        if missing:
            raise SystemExit(
                f"{len(missing)} src_i from {a.match_run} are absent from "
                f"{a.bundle} -- these two runs used different bundles, so the "
                f"comparison would not be matched. First few: {missing[:5]}")
        sel = [by_i[i] for i in want]
        print(f"matched {len(sel)} prompts to {a.match_run}")
    else:
        sel = items[:a.limit] if a.limit else items
        print(f"{len(sel)} prompts from {a.bundle}")

    tok = AutoTokenizer.from_pretrained(a.base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kw = dict(dtype=torch.bfloat16, device_map={"": 0})
    if a.load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    cfgtxt = ""
    try:
        from transformers import AutoConfig
        cfgtxt = " ".join(AutoConfig.from_pretrained(a.base).architectures or [])
    except Exception:
        pass
    if any(g in cfgtxt for g in ("Gemma2", "Gemma3", "Gemma4")):
        kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(a.base, **kw)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
        print(f"adapter: {a.adapter}")
    else:
        print("adapter: NONE (untuned control)")
    model.eval()

    os.makedirs(a.outdir, exist_ok=True)
    torch.manual_seed(a.seed)
    t0 = time.time()
    done, shard, chars, errs = 0, 0, 0, 0
    fh = open(os.path.join(a.outdir, f"shard_{shard:05d}.jsonl"), "w")

    for s in range(0, len(sel), a.batch):
        chunk = sel[s:s + a.batch]
        prompts = []
        for it in chunk:
            msgs = [{"role": "system", "content": meta["system"]},
                    {"role": "user", "content": it["user"]}]
            # NOTE: the llama.cpp path passes chat_template_kwargs
            # {"enable_thinking": False} because Gemma-SEA-LION otherwise
            # spends the budget on English chain-of-thought. That flag is a
            # NO-OP here -- verified: this repo's chat_template.jinja renders
            # byte-identical output with and without it, because the GGUF
            # embeds a different template than the HF repo ships. It is not
            # passed, rather than passed and silently ignored, so nobody later
            # reads this as thinking having been disabled.
            # What makes the HF path safe is that its template ends at
            # "<|turn>model\n" with no thinking block, and a direct generation
            # check returned prose with no chain-of-thought.
            prompts.append(tok.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False))
        enc = tok(prompts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        try:
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=a.max_new, do_sample=True,
                    temperature=a.temperature,
                    repetition_penalty=a.repetition_penalty,
                    pad_token_id=tok.pad_token_id)
        except Exception as e:
            errs += len(chunk)
            print(f"batch {s} FAILED {type(e).__name__}: {str(e)[:100]}")
            continue
        for it, row in zip(chunk, out):
            text = tok.decode(row[enc["input_ids"].shape[-1]:],
                              skip_special_tokens=True).strip()
            fh.write(json.dumps({"i": done, "src_i": it["i"], "pass": 0,
                                 "latent": it.get("latent"), "text": text},
                                ensure_ascii=False) + "\n")
            chars += len(text)
            done += 1
            if done % a.shard_size == 0:
                fh.close(); shard += 1
                fh = open(os.path.join(a.outdir, f"shard_{shard:05d}.jsonl"), "w")
        el = time.time() - t0
        print(f"{done}/{len(sel)}  {el/60:.1f}min  "
              f"eta {(el/max(done,1))*(len(sel)-done)/60:.1f}min", flush=True)
    fh.close()

    with open(os.path.join(a.outdir, "_status.json"), "w") as f:
        json.dump({"docs": done, "chars": chars, "errors": errs,
                   "shards": shard + 1, "lang": meta["lang"],
                   "parallel_k": meta["parallel_k"],
                   "base": a.base, "adapter": a.adapter,
                   "sampler": {"temperature": a.temperature,
                               "repetition_penalty": a.repetition_penalty,
                               "max_new_tokens": a.max_new, "do_sample": True},
                   "load_4bit": a.load_4bit,
                   "matched_to": a.match_run}, f, indent=1)
    print(f"DONE {done} docs, {errs} errors, {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
