"""Re-score saved from-scratch models under the CPT protocol: every token of a doc is predicted,
the first one from a start marker (EOS, the doc separator these models were trained with; the LLM
gets BOS). bpb_all is then comparable to cpt_ceiling.py's bpb_all: both predict every utf-8 byte.

  rescore.py MODEL_NAME [MODEL_NAME ...]     -> results/rescore_<name>.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import train_mix as tm  # noqa: E402


@torch.no_grad()
def bpb_all(model, lang, comp, bs=16):   # runs beside training jobs
    ids, off = tm.load_comp(lang, comp)
    eos = int(ids[off[1] - 1])                     # every stored doc ends with EOS
    n = len(off) - 1
    lens = np.minimum(np.diff(off) - 1, tm.SEQ - 1)   # doc tokens without the trailing EOS
    order = np.argsort(-lens)
    nll = np.zeros(n)
    for s in range(0, n, bs):
        idx = order[s:s + bs]
        L = int(lens[idx].max()) + 1
        x = np.zeros((len(idx), L), dtype=np.int64)
        m = np.zeros((len(idx), L), dtype=bool)
        for r, i in enumerate(idx):
            k = int(lens[i])
            x[r, 0] = eos
            x[r, 1:k + 1] = ids[off[i]:off[i] + k]
            m[r, :k + 1] = True
        xt, mt = torch.from_numpy(x).cuda(), torch.from_numpy(m).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(xt, attention_mask=mt.long()).logits
        lp = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                               xt[:, 1:].reshape(-1), reduction="none").view(len(idx), -1)
        nll[idx] = (lp * mt[:, 1:].float()).sum(1).cpu().numpy()
    nbytes = np.load(tm.TP / lang / f"{comp}.bytes.npy")
    return {"bpb_all": round(float(nll.sum() / math.log(2) / nbytes.sum()), 5),
            "ppl_all": round(math.exp(nll.sum() / (lens.sum())), 3)}


def main(names):
    from transformers import GPT2LMHeadModel
    for name in names:
        res = json.loads((tm.S4 / "dv" / "results" / f"{name}.json").read_text())
        model = GPT2LMHeadModel.from_pretrained(str(tm.S4 / "dv" / "models" / name)).cuda().eval()
        out = {"name": name, "code": tm.CODE_VERSION, "lang": res["spec"]["lang"],
               "size": res["spec"]["size"], "params": res["params"], "total_tokens": res["total_tokens"]}
        for comp in ("eval_dev", "eval_test"):
            out[comp] = {**bpb_all(model, out["lang"], comp), "bpb_skip1": res[comp]["bpb"]}
        (tm.S4 / "dv" / "results" / f"rescore_{name}.json").write_text(json.dumps(out))
        print(name, out["eval_dev"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
