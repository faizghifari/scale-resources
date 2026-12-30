"""Priority 12 (task #5, this run): generate-vs-translate small experiment, per
user's concern #3 ("how does gap-guided generation differ from just translation") and
report.md Section 6.3's own flagged-but-never-run comparison.

Feasibility check (done first, gates the design): does a usable LOCAL/FREE MT path
exist for Indonesian->Balinese/Cirebonese? Verified via FLORES-200's official language
table (facebookresearch/flores): Balinese IS covered (ban_Latn) by NLLB-200, a free,
locally-runnable model. Cirebonese is NOT in FLORES-200/NLLB-200 at all (consistent
with it having no dedicated ISO/BCP-47 machine-translation resource anywhere -- same
reason this project already treats it as a Javanese-grammar proxy for the
discriminator, see priority7). So this experiment runs for Balinese only; Cirebonese
has no usable dedicated-MT-model path, full stop -- not a gap in this experiment, a
real negative feasibility result worth recording.

Design: matched-source comparison, no new GPU generation needed (avoids competing with
the concurrently-running priority11 CPT training job for GPU -- NLLB-200-distilled-600M
runs on CPU here, small and fast enough not to need CUDA).
  - GENERATE condition: N=150 already-generated Arm B (random-exemplar-conditioned)
    Balinese docs, sampled from exp/cache/gen_ban_B_1m.jsonl (passed=True only).
  - TRANSLATE condition: for the SAME N=150 docs, take the stored `exemplar` field
    (the Indonesian source text those docs were conditioned on, truncated to 300 chars
    by e2_generate.py) and directly machine-translate it ind_Latn->ban_Latn with
    facebook/nllb-200-distilled-600M. Same source text, same downstream filters/metrics
    -- isolates "generation strategy" as the only varying factor.

Metrics (reuse exact existing code, no new metric definitions):
  - LID pass rate, S_lexicon mean (lid_utils/lexicon_utils, same as E2/E4)
  - distinct-2, self-BLEU (e4_intrinsic_eval)
  - discriminator_balinese.pkl human-likeness score (e5 embeddings, no_prefix
    convention -- the best-performing convention found in e14_discriminator_check.json)
  - coverage_delta (e4_intrinsic_eval.coverage_delta_for_lang, frozen E1 SAE +
    original parallel-diff-PCA debiasing projection -- same projection e4/e4_rerun
    used, for direct comparability; this experiment is not about the debiasing-method
    question already covered by priority8/9)

Writes: experiments/results/priority12_generate_vs_translate.json
"""
import json
import random
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import torch

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from common import CACHE_DIR, REPO_ROOT
from lid_utils import check_text
from lexicon_utils import s_lexicon_score
from e4_intrinsic_eval import distinct_n, self_bleu, coverage_delta_for_lang

RESULTS_DIR = REPO_ROOT / "autoresearch" / "experiments" / "results"
N_SAMPLE = 150
SEED = 42
S_LEXICON_PASS_THRESHOLD = 0.15
MIN_CHARS = 60
NLLB_MODEL = "facebook/nllb-200-distilled-600M"
SRC_LANG, TGT_LANG = "ind_Latn", "ban_Latn"


def load_generate_condition(n, seed):
    path = CACHE_DIR / "gen_ban_B_1m.jsonl"
    docs = [json.loads(l) for l in open(path)]
    passing = [d for d in docs if d.get("passed") and d.get("text") and d.get("exemplar")]
    rng = random.Random(seed)
    sample = rng.sample(passing, min(n, len(passing)))
    return sample


def translate_batch(texts, batch_size=16):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    print(f"loading {NLLB_MODEL} on CPU...", flush=True)
    tok = AutoTokenizer.from_pretrained(NLLB_MODEL, src_lang=SRC_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL)
    model.eval()
    tgt_id = tok.convert_tokens_to_ids(TGT_LANG)
    out_texts = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=tgt_id, max_length=256, num_beams=4)
        out_texts.extend(tok.batch_decode(gen, skip_special_tokens=True))
        print(f"  translated {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return out_texts


def score_condition(texts, lang="balinese"):
    scored = []
    for t in texts:
        ok_len = len(t) >= MIN_CHARS
        lid_ok, lid_reason, lid_label, lid_prob = check_text(t, lang) if ok_len else (False, "too_short", None, 0.0)
        slex = s_lexicon_score(t, lang) if ok_len else 0.0
        passed = bool(lid_ok and slex >= S_LEXICON_PASS_THRESHOLD)
        scored.append({"text": t, "lid_ok": lid_ok, "lid_reason": lid_reason, "s_lexicon": slex, "passed": passed})
    n = len(scored)
    n_lid_ok = sum(1 for s in scored if s["lid_ok"])
    n_pass = sum(1 for s in scored if s["passed"])
    passing_texts = [s["text"] for s in scored if s["passed"]]
    reason_counts = {}
    for s in scored:
        if not s["lid_ok"]:
            reason_counts[s["lid_reason"]] = reason_counts.get(s["lid_reason"], 0) + 1
    d2 = distinct_n(passing_texts, 2) if passing_texts else None
    sb = self_bleu(passing_texts) if len(passing_texts) >= 2 else None
    return {
        "n": n,
        "lid_pass_pct": round(100.0 * n_lid_ok / n, 1) if n else 0.0,
        "pass_rate_pct": round(100.0 * n_pass / n, 1) if n else 0.0,
        "s_lexicon_mean": round(float(np.mean([s["s_lexicon"] for s in scored])), 4) if scored else 0.0,
        "distinct2": round(d2, 4) if d2 is not None else None,
        "self_bleu": round(sb, 4) if sb is not None else None,
        "fail_reason_counts": reason_counts,
        "n_passing": n_pass,
    }, passing_texts


def discriminator_score(texts):
    if not texts:
        return None
    obj = joblib.load(str(REPO_ROOT / "models/discriminator_balinese.pkl"))
    clf = obj["model"]
    from sentence_transformers import SentenceTransformer
    device = "cpu"  # avoid contending with the concurrent CPT training job on GPU
    model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)
    emb = model.encode(list(texts), batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)
    probs = clf.predict_proba(emb)[:, 1]  # P(class=1); e14_discriminator_check.json: inferred_hq_class=1, no_prefix best
    return round(float(np.mean(probs)), 4)


def main():
    print("=== Feasibility check result (see module docstring for verification method) ===", flush=True)
    print("Balinese: NLLB-200 (ban_Latn) IS covered by FLORES-200 -- usable local/free MT path exists.", flush=True)
    print("Cirebonese: NOT in FLORES-200/NLLB-200 -- no dedicated local/free MT path exists. Skipped.", flush=True)

    gen_docs = load_generate_condition(N_SAMPLE, SEED)
    print(f"loaded {len(gen_docs)} matched GENERATE-condition docs from gen_ban_B_1m.jsonl", flush=True)
    exemplars = [d["exemplar"] for d in gen_docs]
    generate_texts = [d["text"] for d in gen_docs]

    translate_texts = translate_batch(exemplars)

    print("scoring GENERATE condition...", flush=True)
    gen_metrics, gen_passing = score_condition(generate_texts)
    print(json.dumps(gen_metrics, indent=2, ensure_ascii=False), flush=True)

    print("scoring TRANSLATE condition...", flush=True)
    trans_metrics, trans_passing = score_condition(translate_texts)
    print(json.dumps(trans_metrics, indent=2, ensure_ascii=False), flush=True)

    print("scoring discriminator human-likeness (models/discriminator_balinese.pkl, CPU)...", flush=True)
    gen_disc = discriminator_score(gen_passing)
    trans_disc = discriminator_score(trans_passing)
    print(f"generate mean P(human-like)={gen_disc}  translate mean P(human-like)={trans_disc}", flush=True)

    print("computing coverage deltas (re-embed + reuse frozen E1 SAE/original debiasing projection)...", flush=True)
    gen_delta, gen_n_gap, gen_extra = coverage_delta_for_lang("ban", gen_passing)
    trans_delta, trans_n_gap, trans_extra = coverage_delta_for_lang("ban", trans_passing)
    print(f"generate coverage_delta={gen_delta} (of {gen_n_gap})  translate coverage_delta={trans_delta} (of {trans_n_gap})", flush=True)

    gen_metrics["discriminator_human_likeness"] = gen_disc
    gen_metrics["coverage_delta"] = round(gen_delta, 4) if gen_delta is not None else None
    gen_metrics["n_gap_latents_checked"] = gen_n_gap
    if gen_extra:
        gen_metrics.update(gen_extra)

    trans_metrics["discriminator_human_likeness"] = trans_disc
    trans_metrics["coverage_delta"] = round(trans_delta, 4) if trans_delta is not None else None
    trans_metrics["n_gap_latents_checked"] = trans_n_gap
    if trans_extra:
        trans_metrics.update(trans_extra)

    out = {
        "exp": "priority12_generate_vs_translate",
        "created": datetime.now(timezone.utc).isoformat(),
        "feasibility_check": {
            "balinese_mt_path": "facebook/nllb-200-distilled-600M, ban_Latn -- IN FLORES-200/NLLB-200, usable local/free MT path confirmed",
            "cirebonese_mt_path": "NOT in FLORES-200/NLLB-200 -- no dedicated local/free MT path exists (consistent with it having no ISO/BCP-47 MT resource; same reason priority7's discriminator uses Javanese as a grammar proxy)",
            "verification_method": "facebookresearch/flores flores200/README.md language table, checked directly this run",
        },
        "config": {
            "lang": "balinese", "n_sample": N_SAMPLE, "seed": SEED,
            "generate_source": "exp/cache/gen_ban_B_1m.jsonl (Arm B, random-exemplar-conditioned, already generated this run's priority6 scale-up)",
            "translate_model": NLLB_MODEL, "translate_direction": f"{SRC_LANG}->{TGT_LANG}",
            "matched_design": "translate condition translates the EXACT SAME Indonesian exemplar text (stored 'exemplar' field, up to 300 chars) each generate-condition doc was conditioned on -- isolates generation-strategy as the only varying factor",
        },
        "generate_condition": gen_metrics,
        "translate_condition": trans_metrics,
        "notes": (
            f"GENERATE (Arm B exemplar-conditioned): pass_rate={gen_metrics['pass_rate_pct']}%, "
            f"S_lexicon_mean={gen_metrics['s_lexicon_mean']}, distinct2={gen_metrics['distinct2']}, "
            f"self_bleu={gen_metrics['self_bleu']}, discriminator_human_likeness={gen_disc}, "
            f"coverage_delta={gen_metrics['coverage_delta']}. "
            f"TRANSLATE (NLLB-200 direct MT of the same source text): pass_rate={trans_metrics['pass_rate_pct']}%, "
            f"S_lexicon_mean={trans_metrics['s_lexicon_mean']}, distinct2={trans_metrics['distinct2']}, "
            f"self_bleu={trans_metrics['self_bleu']}, discriminator_human_likeness={trans_disc}, "
            f"coverage_delta={trans_metrics['coverage_delta']}. "
            "Interpretation left to the report-writing step, not asserted here -- this script "
            "only produces the matched-comparison numbers."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "priority12_generate_vs_translate.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {RESULTS_DIR / 'priority12_generate_vs_translate.json'}", flush=True)


if __name__ == "__main__":
    main()
