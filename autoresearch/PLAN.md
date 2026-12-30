# Pre-Committed Research Plan

**Working title:** Finding What's Missing: Sparse-Autoencoder Coverage Gaps in Shared
Multilingual Embeddings as Guidance for Low-Resource Synthetic Data Generation

**Languages:** Balinese (ban) and Cirebonese (cbn) as low-resource targets;
Indonesian (ind) as the high-resource neighbor (Javanese/Sundanese optional secondary
neighbors if data pull is cheap). Continues prior workspace research on lexicon-guided
synthetic generation for the same two languages.

## Hypothesis

**H1 (core):** In a shared multilingual embedding space, high-resource neighbor corpora
occupy semantic/content regions that the low-resource corpora do not. These *coverage
gaps* are identifiable with a sparse autoencoder trained on pooled embeddings, after
controlling for language-identity structure.

**H2 (application):** Synthetic low-resource data generated with gap-region guidance
(neighbor exemplars from uncovered regions + bilingual lexicon in context, as in prior
workspace research) yields better downstream value per token than (a) unguided/random
exemplar selection and (b) the prior topic-based lexicon pipeline, at matched budget.

## Known confound (address before anything else)

Multilingual sentence embeddings encode language identity strongly. The naive "gap" is
simply "everything that isn't Balinese." The plan REQUIRES a language-debiasing step:
estimate the language subspace using the existing parallel data
(`dataset/paralel_3_lang`, `dataset/paralel_2_lang`) — e.g., mean-difference vectors
and/or top LDA/PCA directions separating languages on parallel pairs — and project it
out before SAE training. Sanity check: after debiasing, parallel translations should be
near-neighbors across languages (report retrieval accuracy on held-out parallel pairs).

## Assets to reuse

- Corpora: `dataset/bali_hq/all_bali_hq_dedup`, `dataset/cbn_hq/all_cbn_hq_dedup`,
  `dataset/id_hq` (neighbor), `dataset/paralel_3_lang` (parallel, for debiasing),
  prior synthetic sets `dataset/synthetic_gen*`.
- Lexicons: `dict/bali_idn.json`, `dict/idn_bali.json`, `dict/cbn_idn.json`, `dict/idn_cbn.json`.
- Metrics: `scripts/compute_s_lexicon.py` (S_lexicon), `models/glotlid` + `lid.176.bin` (LID),
  `eval_ppl.py`, `eval_mcqa.py` + `dataset/bali_mmlu`.
- Training: `cpt_unsloth.py`, `sft_unsloth.py`, prior small-LM configs in `models/`.
- Generation: OpenRouter/OpenAI via `.env`; prior prompt patterns in
  `generate_synthetic_answers.py` / `create_synthetic_dataset.py`.

## Experiments

**E0 — Setup + embedding audit.** Pick encoder (candidates: LaBSE,
`cis-lmu/glot500-base` mean-pooled, `intfloat/multilingual-e5-base`; choose by
parallel-retrieval accuracy on ban/cbn↔ind held-out pairs). Embed ~50-100k neighbor
docs + all low-resource docs (chunk to sentence/paragraph level). Deliverables:
retrieval accuracy per encoder; UMAP of raw vs debiased space.

**E1 — SAE + gap discovery (tests H1).** Train a top-k or L1 SAE (expansion 4-16x,
this fits easily on the 16GB GPU) on debiased embeddings of neighbor+target data.
Define per-latent coverage ratio r_f = (target activation mass) / (neighbor activation
mass), with null distribution from a label-permutation test. Gap latents: r_f below
threshold with p < 0.01. Characterize gaps: retrieve top-activating neighbor docs per
gap latent, auto-label them (cheap LLM call), and report topical structure. Baseline
comparison: k-means clusters on debiased embeddings (does SAE find anything clustering
doesn't?).

**E2 — Gap-guided generation (tests H2, arm A).** For each gap latent/region, sample
top-activating Indonesian exemplars; prompt LLM to produce Balinese (then Cirebonese)
documents on that content, with lexicon entries in context (reuse prior pipeline
style). Budget cap: ≤2,000 docs per arm per language, cheap model via OpenRouter.
Filter with LID + S_lexicon threshold (reuse `run_filter_and_counts.sh` logic).

**E3 — Control arms.** (B) same pipeline, exemplars sampled uniformly at random from
neighbor corpus; (C) prior topic-based synthetic data (already exists, subsample to
matched token count); (D) no-synth baseline (HQ data only).

**E4 — Intrinsic eval.** For each arm: LID pass rate, S_lexicon distribution,
distinct-n / self-BLEU diversity, and **coverage delta**: fraction of gap latents whose
target-language activation mass rises above threshold after adding the synth data
(re-embed synth, project, measure). Arm A should close more gaps than B/C at matched
tokens — this is the direct test of the mechanism.

**E5 — Downstream eval (the money experiment).** CPT the existing small LM recipe
(reuse `cpt_unsloth.py`, match prior workspace configs) on HQ + each arm at matched
token budget; evaluate held-out PPL (`eval_ppl.py`) and bali_mmlu MCQA. One seed first;
if arm differences look meaningful, 2 more seeds for the headline comparison.
Balinese first; Cirebonese if time/budget permits (report as secondary).

## Gates & pivot branches (pre-committed)

- **G1 (after E1):** Do statistically significant gap latents exist that are *content*
  gaps (auto-labels are topical, not orthographic/language artifacts)?
  - PASS → proceed E2.
  - FAIL (gaps are artifacts) → **Pivot P1a:** operate at cluster level (k-means on
    debiased space, coverage per cluster) — same downstream pipeline, reframe paper as
    "embedding coverage gaps" with SAE vs clustering as an ablation.
  - FAIL (no gaps at all) → **Pivot P1b:** negative-result core + reframe: SAE features
    as *diversity steering* (sample exemplars to maximize latent entropy) vs random.
- **G2 (after E2 filtering):** Does gap-guided generation yield ≥60% LID+S_lexicon pass
  rate?
  - FAIL → **Pivot P2:** two-stage generation — generate Indonesian in the gap region,
    then translate with lexicon-augmented prompting (prior workspace machinery).
- **G3 (after E5):** Does arm A beat arm B on PPL or MCQA at matched tokens?
  - PASS → headline result.
  - FAIL but E4 shows A closes gaps → honest negative: "coverage gaps are identifiable
    and fillable, but gap-filling does not improve downstream at this scale" +
    analysis of why (scale, eval mismatch). This is still a publishable finding;
    the paper skeleton already carries both endings.

## Budget / constraints

- GPU: single RTX 4060 Ti 16GB. Encoders and SAE are small; CPT uses the existing
  unsloth small-LM recipe which is known to fit. Serialize GPU jobs.
- API: cap total generation+labeling spend at roughly 4,000–8,000 short docs via cheap
  OpenRouter models. Prefer batch-style prompts. Log doc counts in results JSONs.
- Wall clock: work in cycles (see prompts/master.md). Paper green at every cycle end.

## Success criteria for "quite satisfied" (stop condition)

1. verify_phm passes; zero [PH:] left; every claim backed by a results JSON.
2. G1 and G3 answered definitively (either direction) with stated significance.
3. Report reads as a complete short paper: method, results, ablation (SAE vs k-means),
   limitations, and honest treatment of negative branches taken.
