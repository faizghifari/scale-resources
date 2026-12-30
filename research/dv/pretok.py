"""Tokenize every component once: S4/tok_parts/<lang>/<comp>.{ids.npy,off.npy}.

ids: uint16 token ids of all docs concatenated, each doc followed by EOS.
off: int64 offsets, doc i = ids[off[i]:off[i+1]] (EOS included).
Order = the dataset order from s4_build (syn: hash order, a prefix is a uniform sample).
Also writes <comp>.bytes.npy (utf-8 bytes per doc) for bits-per-byte.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

S4 = Path(os.environ.get("S4_ROOT", "/root/s4"))
TOK = {"ban": "tok/ban_16k", "cbn": "tok/cbn_only_16k", "min": "tok/min_16k",
       "ace": "tok/ace_16k", "bug": "tok/bug_16k"}
COMPS = ["real", "syn", "neigh", "eval_dev", "eval_test"]


def run(job):
    lang, comp = job
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    od = S4 / "tok_parts" / lang
    od.mkdir(parents=True, exist_ok=True)
    if (od / f"{comp}.off.npy").exists():
        return f"{lang}/{comp} reuse"
    tok = AutoTokenizer.from_pretrained(str(S4 / TOK[lang]))
    eos = tok.eos_token_id if tok.eos_token_id is not None else tok.convert_tokens_to_ids("</s>")
    assert eos is not None and len(tok) < 65535
    texts = load_from_disk(str(S4 / "parts" / lang / comp))["text"]
    chunks, offs, nbytes, pos = [], [0], [], 0
    for i in range(0, len(texts), 20000):
        batch = texts[i:i + 20000]
        for t, ids in zip(batch, tok(batch, add_special_tokens=False)["input_ids"]):
            a = np.asarray(ids + [eos], dtype=np.uint16)
            chunks.append(a)
            pos += len(a)
            offs.append(pos)
            nbytes.append(len(t.encode("utf-8")))
    np.save(od / f"{comp}.ids.npy", np.concatenate(chunks))
    np.save(od / f"{comp}.bytes.npy", np.asarray(nbytes, dtype=np.int64))
    np.save(od / f"{comp}.off.npy", np.asarray(offs, dtype=np.int64))
    return f"{lang}/{comp} docs {len(texts)} tokens {pos} vocab {len(tok)} eos {eos}"


if __name__ == "__main__":
    langs = sys.argv[1:] or list(TOK)
    jobs = [(l, c) for l in langs for c in COMPS]
    with Pool(16) as p:
        for r in p.imap_unordered(run, jobs):
            print(r, flush=True)
