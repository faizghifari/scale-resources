"""Build the mix_full_real4x data dir only (no training) -- task #41.

The whole cleaned Arm C corpus + real x4, for the token-supply ceiling test at
125.6M params. phase02o.main() would train this at 33.5M, which is the size the
size sweep already showed is too small to benefit; phase07 trains it at 125.6M.

Runs on CPU/IO only, so it is safe to run alongside a GPU training job.
"""
import sys

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/experiments")
from transformers import AutoTokenizer  # noqa: E402
import phase02o_mixing_curve as base  # noqa: E402

tok = AutoTokenizer.from_pretrained(base.TOKENIZER)
base.DATA_ROOT.mkdir(parents=True, exist_ok=True)
d = base.prepare("mix_full_real4x", None, True, 4, tok)
print("data_dir:", d, flush=True)
n, exact = base.count_tokens(tok, d)
print(f"tokens: {n:,} (exact={exact})", flush=True)
