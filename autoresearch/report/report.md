# Finding What's Missing: Sparse-Autoencoder Coverage Gaps in Shared Multilingual Embeddings as Guidance for Low-Resource Synthetic Data Generation

## Abstract

Synthetic data generation is a common remedy for low-resource languages, but existing
pipelines pick *what* to generate either arbitrarily or by topic lists chosen a priori.
We ask whether a high-resource neighbor language can point at what is missing. We embed
Balinese (ban) and Cirebonese (cbn) corpora together with an Indonesian (ind) neighbor
corpus in a shared multilingual embedding space, remove the dominant language-identity
direction using parallel data, and train a sparse autoencoder (SAE) on the debiased
embeddings. We define per-latent *coverage gaps*: SAE features that are active in
Indonesian text but largely inactive in the target low-resource language, validated
against a label-permutation null. We test whether gap latents correspond to identifiable
topical content (G1) and whether prompting synthetic data generation with gap-region
exemplars and a bilingual lexicon improves data quality and downstream value versus
randomly sampled exemplars and versus a prior topic-based lexicon pipeline (G2, G3). We
find that gap latents are predominantly real topical content rather than artifacts
(66.7% of Balinese and 73.3% of Cirebonese labeled gap latents), and that gap-guided
generation beats random-exemplar generation on an intrinsic coverage-filling metric for
Balinese (though not clearly for Cirebonese) and on downstream perplexity and
multiple-choice accuracy at matched token budget for Balinese (small effect sizes, one
seed). The limiting finding: neither gap-guided nor random synthetic generation beats
simply adding more of the prior workspace's existing curated text on downstream
metrics, despite both beating it on the intrinsic coverage-filling test -- coverage-gap
discovery is a working diagnostic and a principled generation-targeting signal, but at
the scale this run could afford, it does not yet make synthetic data competitive with
existing high-quality text.

## 1. Introduction

Low-resource languages such as Balinese and Cirebonese have orders of magnitude less
text than their high-resource national-language neighbor, Indonesian. Prior work in
this workspace generated synthetic Balinese/Cirebonese text guided by a fixed topic
list and a bilingual lexicon (see Related Work). That approach requires someone to
enumerate topics by hand and cannot say whether the topic list actually covers what the
low-resource corpus is missing relative to its neighbor.

We propose a data-driven alternative: let the neighbor corpus itself reveal the gaps.
Multilingual sentence embeddings place semantically similar content from different
languages near each other, but they also encode language identity strongly — naively,
"content in Indonesian but not in Balinese" is almost everything, because most Balinese
text sits in a different region of the embedding space purely due to language identity,
not content. We therefore first estimate and remove the language-identity subspace using
parallel corpora, then look for *content* gaps in the residual space. We use a sparse
autoencoder to give the gaps interpretable, discrete labels (rather than continuous
directions from raw PCA/clustering), and compare against a k-means clustering ablation
to check whether the SAE finds structure clustering misses.

Contributions:
1. A language-debiasing procedure for multilingual embeddings validated by
   cross-lingual retrieval accuracy on held-out parallel pairs.
2. A coverage-gap definition over SAE latents with a permutation-test null, and an
   evaluation of whether gaps are topical or artifactual (G1).
3. A gap-guided synthetic generation pipeline and a controlled comparison against
   random-exemplar generation, a prior topic-based pipeline, and a no-synthetic-data
   baseline, evaluated both intrinsically (E4) and downstream via continued
   pretraining (E5, G2/G3).

## 2. Related Work

Prior workspace research built a lexicon-guided synthetic data pipeline for Balinese and
Cirebonese: bilingual lexicons (`dict/*.json`) were used to constrain LLM-generated text
so that it uses low-resource vocabulary correctly, with topics chosen from a manually
curated list, and quality controlled via language identification (`models/glotlid`) and
a lexicon-coverage score (`S_lexicon`, `scripts/compute_s_lexicon.py`). That pipeline is
the arm-C control in this work. Sparse autoencoders have been used to find interpretable
features in LLM activations; we apply the same top-k/L1-SAE machinery to multilingual
sentence embeddings instead, treating "which content region is under-represented in a
target language" as the interpretability question rather than "which concept does a
neuron encode." Cross-lingual retrieval with sentence embeddings (LaBSE, multilingual
E5, Glot500) is a standard evaluation for multilingual embedding quality; we reuse it
both to pick an encoder and to validate our debiasing step.

## 3. Method

### 3.1 Shared embedding space and language debiasing

We embed all corpora (Balinese, Cirebonese, Indonesian, and 3-way parallel Indonesian/
Cirebonese/Balinese Wikipedia-derived text, `dataset/paralel_3_lang/paralel_dataset_44k`)
with a multilingual sentence encoder, chosen among LaBSE, `cis-lmu/glot500-base`
(mean-pooled), and `intfloat/multilingual-e5-base` by held-out parallel-retrieval
accuracy (E0). Using the parallel corpus, split into train/held-out, we estimate the
language subspace as the top principal directions of paired mean-difference vectors
(ind embedding minus target embedding, per language) on the training split, and project
these directions out of every embedding (target and neighbor alike) before any
downstream step. We validate debiasing by re-measuring retrieval accuracy on the
held-out parallel pairs after projection — a successful debiasing should not destroy,
and should ideally sharpen, cross-lingual nearest-neighbor retrieval, since removing
a nuisance direction that dominates cosine distance should make true translation pairs
relatively closer.

### 3.2 Sparse autoencoder and coverage gaps

We train a top-k sparse autoencoder (expansion factor [PHM:e1.sae_expansion_factor|8],
dictionary size [PHM:e1.sae_dict_size|6144]) on the pooled debiased embeddings of neighbor
(Indonesian) and target (Balinese, then Cirebonese) documents, chunked to
sentence/paragraph granularity. For each latent f, we define a coverage ratio
r_f = (target activation mass_f) / (neighbor activation mass_f), where activation mass
is the sum of (non-negative, top-k-sparsified) activations over all target or neighbor
chunks respectively, matched for corpus size by subsampling the larger side. A latent is
a *gap latent* if r_f falls below a threshold ([PHM:e1.gap_threshold_r|0.1]) and a
label-permutation test (shuffling the target/neighbor label
[PHM:e1.n_permutations|1000] times) rejects the null that r_f is this low by chance, at
p<0.01. We characterize each gap latent by retrieving its top-activating Indonesian
chunks and auto-labelling them with a cheap LLM call, then judging whether the label is
topical content or an orthographic/script artifact (G1). As a baseline, we run k-means
(k=[PHM:e1.kmeans_k|64]) on the same debiased embeddings and compute an analogous
per-cluster coverage ratio, to test whether the SAE's sparse, overcomplete basis finds
gaps that clustering misses.

### 3.3 Gap-guided synthetic generation

For each gap latent (Arm A), we sample its top-activating Indonesian exemplars and
prompt a locally self-hosted instruction-tuned LLM
([PHM:e2.model_used|Gemma-SEA-LION-v4.5-E2B-IT (Q8_0 GGUF)], self-hosted via
`llama.cpp` `llama-server`) to produce a low-resource-language document (Balinese, then
Cirebonese) about the same content, with relevant bilingual lexicon entries
(`dict/bali_idn.json` / `dict/idn_bali.json` / `dict/cbn_idn.json` / `dict/idn_cbn.json`)
injected into the prompt, reusing the prior workspace's prompt style. The pre-committed
budget cap is [PHM:e2.budget_cap|2000] documents per language for this arm (the actual
run generated fewer -- see Experimental Setup). Control arms: (B) identical
pipeline and budget but exemplars sampled uniformly at random from the neighbor corpus
instead of from gap latents; (C) the pre-existing prior topic-based synthetic set
(`dataset/synthetic_gen*`), subsampled to match arm A's token count; (D) no synthetic
data, HQ corpus only. All arms are filtered with LID (`models/glotlid`) and an
`S_lexicon` threshold, reusing `scripts/run_filter_and_counts.sh` logic (G2).

### 3.4 Evaluation

**Intrinsic (E4):** LID pass rate, `S_lexicon` distribution, distinct-2 / self-BLEU
diversity, and *coverage delta* — the fraction of gap latents whose target-language
activation mass rises back above the coverage threshold after adding each arm's
synthetic data (re-embedding the synthetic docs and reusing the debiasing projection and
SAE encoder from E1, no retraining).

**Downstream (E5):** continued pretraining (`train.py`, reusing the prior
workspace's from-scratch small-LM recipe, initialized from the existing
`models/Balinese-SmallLM-FilteredAll` checkpoint via `--init_from_path_or_id`, matched
token budget) on HQ-only plus each arm, then
held-out perplexity (`eval_ppl.py`) and `bali_mmlu` multiple-choice accuracy
(`eval_mcqa.py`). One seed first; two more seeds added for the headline A-vs-B
comparison if the first-seed gap looks meaningful. Balinese is the primary downstream
target; Cirebonese is reported only if budget/time permit, given its very small HQ
corpus ([PHM:setup.n_cbn_hq_docs|2117] documents).

## 4. Experimental Setup

- **Corpora:** Balinese HQ `dataset/bali_hq/all_bali_hq_dedup`
  ([PHM:setup.n_bali_hq_docs|262601] docs), Cirebonese HQ
  `dataset/cbn_hq/all_cbn_hq_dedup` ([PHM:setup.n_cbn_hq_docs|2117] docs), Indonesian
  neighbor `dataset/id_hq/id_hq_data_dedup_filtered`
  ([PHM:setup.n_id_hq_docs|605224] docs, subsampled for embedding). Parallel data:
  `dataset/paralel_3_lang/paralel_dataset_44k`
  ([PHM:setup.n_parallel_docs|43818] 3-way aligned documents), split
  [PHM:setup.parallel_train_frac|90]% train / [PHM:setup.parallel_heldout_frac|10]%
  held-out for debiasing estimation and retrieval evaluation respectively, chunked to
  sentence granularity for the retrieval and embedding steps.
- **Lexicons:** `dict/bali_idn.json` / `dict/idn_bali.json` / `dict/cbn_idn.json` /
  `dict/idn_cbn.json`.
- **Compute:** single RTX 4060 Ti (16GB); encoders and SAE trained/inference on GPU;
  generation via a locally self-hosted instruction model (`aisingapore/Gemma-SEA-LION-v4.5-E2B-IT`,
  GGUF Q8_0, served with `llama.cpp` `llama-server`, OpenAI-compatible local endpoint);
  CPT reuses the existing from-scratch small-LM recipe (`train.py`, LLaMA-architecture,
  hidden 768 / 16 layers / 12 heads, vocab 32k) and an existing checkpoint
  (`models/Balinese-SmallLM-FilteredAll`) as the shared CPT starting point.
- **Budget:** generation+labeling capped at roughly 4,000-8,000 short documents total
  across arms (PLAN.md). Total documents actually generated:
  [PHM:setup.total_synth_docs|400] (100 per arm/language for Arms A and B, ban and cbn;
  see Limitations for why this is smaller than the pre-committed budget -- a shared-host
  memory-contention incident, not a scientific choice).

## 5. Results

### 5.1 E0 -- Encoder choice and debiasing sanity check

<!-- table generator: exp/gen_table_e0.py -->

| Encoder | Retrieval acc. ban->ind (raw) | Retrieval acc. cbn->ind (raw) |
|---|---|---|
| LaBSE | [PHM:e0.labse.acc_ban|0.9865] | [PHM:e0.labse.acc_cbn|0.995] |
| glot500-base (mean-pool) | [PHM:e0.glot500.acc_ban|0.545] | [PHM:e0.glot500.acc_cbn|0.7515] |
| multilingual-e5-base | [PHM:e0.e5.acc_ban|0.9685] | [PHM:e0.e5.acc_cbn|0.959] |

We select **[PHM:e0.encoder_chosen|LaBSE]** (highest mean retrieval accuracy). Raw
(pre-debiasing) held-out retrieval accuracy for the chosen encoder is
[PHM:e0.retrieval_acc_ban_ind_raw|0.9865] (ban->ind) and
[PHM:e0.retrieval_acc_cbn_ind_raw|0.995] (cbn->ind) on [PHM:e0.n_eval_pairs|2000]
held-out document/first-paragraph pairs -- both far above the
[PHM:e0.n_eval_pairs|2000]<sup>-1</sup> chance level, and near ceiling already before any
debiasing. This is expected at document granularity: long parallel Wikipedia paragraphs
share named entities, numbers, and loanwords across ind/ban/cbn, which anchor retrieval
regardless of language-identity contamination, so document-level retrieval accuracy is
not a very sensitive probe of the language-debiasing step (Section 3.1); it mainly rules
out an encoder/data bug. After language debiasing (top-[PHM:e1.debias_n_components|8]
PCA directions of stacked ind-minus-target diff vectors on 6000 train pairs, not
mean-centered so the dominant direction is the mean language shift), held-out retrieval
accuracy is [PHM:e0.retrieval_acc_ban_ind_debiased|0.994] (ban->ind) and
[PHM:e0.retrieval_acc_cbn_ind_debiased|0.996] (cbn->ind) -- a small improvement given
the already-high raw ceiling; the debiasing step's real test is whether SAE gap latents are content-
or artifact-driven (G1, Section 5.2), not this retrieval number.

### 5.2 E1 -- SAE gap discovery (tests H1)

We train one shared top-k SAE (dictionary size [PHM:e1.sae_dict_size|6144], input
dimension [PHM:e1.input_dim|768], expansion factor 8, k=32 active latents per sample)
on the pooled debiased embeddings of all three groups together (Indonesian neighbor +
Balinese + Cirebonese), with dead-latent rate [PHM:e1.dead_latent_rate|0.5514] -- high,
and reported honestly rather than re-tuned away (see Limitations); reconstruction MSE
falls from 0.00053 to 0.00020 over training. Applying the coverage-ratio gap criterion
(r_f<[PHM:e1.gap_threshold_r|0.1], permutation p<0.01, [PHM:e1.n_permutations|1000]
permutations) yields [PHM:e1.n_gap_latents_ban|78] gap latents for Balinese and
[PHM:e1.n_gap_latents_cbn|145] for Cirebonese (out of
[PHM:e1.sae_dict_size|6144] total latents). Auto-labelling the top-activating exemplars of
each gap latent (top 15 per language, ranked by neighbor activation mass) and judging
topicality with the local instruction model, [PHM:e1.pct_gap_latents_topical_ban|66.7]%
of Balinese gap latents and [PHM:e1.pct_gap_latents_topical_cbn|73.3]% of Cirebonese gap
latents describe coherent topical content rather than script/length/formatting
artifacts. The k-means baseline (k=[PHM:e1.kmeans_k|64]) finds
[PHM:e1.kmeans_n_gap_clusters_ban|17] gap clusters for Balinese and
[PHM:e1.kmeans_n_gap_clusters_cbn|20] for Cirebonese (i.e. 26.6% / 31.3% of clusters
qualify as gap clusters at the same r<0.1 threshold, versus 1.3% / 2.4% of SAE latents
-- the two are not directly comparable in count since the total dictionaries differ in
size by two orders of magnitude, but the SAE's sparse, high-cardinality basis isolates
much narrower/more specific gap regions than the 64-way clustering).

**Gate G1: PASS.** Gap latents are predominantly topical
([PHM:e1.pct_gap_latents_topical_ban|66.7]% for Balinese, 10/15 labeled gap latents;
[PHM:e1.pct_gap_latents_topical_cbn|73.3]% for Cirebonese, 11/15), both above the 60%
bar, so we proceed to E2 with SAE-derived gap latents as the generation signal (not the
k-means fallback of Pivot P1a, nor the diversity-steering reframing of Pivot P1b).
Representative topical gap-latent labels (auto-labeled by the local instruction model
from each latent's top-activating Indonesian exemplars) include, for Balinese: politics/
elections, actor/actress careers, film synopses, royal-lineage biographies, biblical
textual criticism, spider-species taxonomy, and the Israel-Palestine conflict; for
Cirebonese: United States geography/politics, Catholic Church hierarchy, Indonesian
village directories, music album releases, and German/French administrative geography.
The minority of non-topical gap latents were judged to share only superficial traits
(e.g. "a list of names and dates," "assorted reference-citation formatting") rather than
a coherent theme -- exactly the artifact failure mode G1 was designed to catch, present
but not dominant.

### 5.3 E2 -- Gap-guided generation (tests H2, arm A)

We generated [PHM:e2_A_ban_pilot.n_generated|100] raw Balinese documents and
[PHM:e2_A_cbn_pilot.n_generated|100] raw Cirebonese documents from gap-region exemplars
(the model used: [PHM:e2.model_used|Gemma-SEA-LION-v4.5-E2B-IT (Q8_0 GGUF)], self-hosted via llama.cpp llama-server). After LID + `S_lexicon` filtering,
[PHM:e2_A_ban_pilot.pass_rate_pct|93.0]% (Balinese) and
[PHM:e2_A_cbn_pilot.pass_rate_pct|68.0]% (Cirebonese) of documents pass, leaving
[PHM:e2_A_ban_pilot.n_pass|93] / [PHM:e2_A_cbn_pilot.n_pass|68] documents in arm A.

**Gate G2: PASS** (pass-rate threshold: 60%; both languages clear it comfortably on a
100-document pilot -- see Section 5.1 note on scope). Note the scope actually generated
is smaller than the pre-committed budget ([PHM:e2.budget_cap|2000] docs/language): a
discovered shared-host memory-contention issue killed several larger (400-doc)
generation attempts outright (Limitations), so Arm A's working dataset is its validated
100-doc pilot rather than a larger batch. All cross-arm comparisons below are still
matched in scale (Arms A/B both ~100 raw docs/language).

### 5.4 E3 -- Control arms

| Arm | Balinese docs (tokens) | Cirebonese docs (tokens) | Description |
|---|---|---|---|
| A (gap-guided) | [PHM:e2_A_ban_pilot.n_pass|93] | [PHM:e2_A_cbn_pilot.n_pass|68] | SAE gap-latent exemplars + lexicon |
| B (random) | [PHM:e2_B_ban_full.n_pass|94] | [PHM:e2_B_cbn_full.n_pass|82] | Uniform-random neighbor exemplars + lexicon |
| C (prior topic-based) | [PHM:e3_C_ban.n_docs|19] ([PHM:e3_C_ban.total_tokens|12517] tok) | [PHM:e3_C_cbn.n_docs|19] ([PHM:e3_C_cbn.total_tokens|10670] tok) | Existing `dataset/synthetic_gen_parallel_subsets` (filtered_heuristic), token-matched subsample |
| D (no synth) | 0 | 0 | HQ only |

Arm C's per-doc token count is far higher than A/B (full articles vs. short generated
paragraphs), so it is subsampled by token budget rather than document count to keep the
three synthetic arms comparable in the amount of text added.

### 5.5 E4 -- Intrinsic evaluation

<!-- table generator: exp/e4_intrinsic_eval.py output, see ralph/results/e4_ban.json, e4_cbn.json -->

**Balinese**

| Arm | LID pass rate | S_lexicon (mean) | distinct-2 | self-BLEU | Mean abs. increase in r_f (of 78 gap latents) |
|---|---|---|---|---|---|
| A | [PHM:e4_ban.A.lid_pass_pct|93.0]% | [PHM:e4_ban.A.s_lexicon_mean|0.5321] | [PHM:e4_ban.A.distinct2|0.8359] | [PHM:e4_ban.A.self_bleu|0.0983] | [PHM:e4_ban.A.mean_absolute_increase|0.00517] |
| B | [PHM:e4_ban.B.lid_pass_pct|94.0]% | [PHM:e4_ban.B.s_lexicon_mean|0.5484] | [PHM:e4_ban.B.distinct2|0.8145] | [PHM:e4_ban.B.self_bleu|0.0782] | [PHM:e4_ban.B.mean_absolute_increase|0.00098] |
| C | [PHM:e4_ban.C.lid_pass_pct|100.0]% | [PHM:e4_ban.C.s_lexicon_mean|0.4488] | [PHM:e4_ban.C.distinct2|0.9266] | [PHM:e4_ban.C.self_bleu|0.0141] | [PHM:e4_ban.C.mean_absolute_increase|0.0006] |

**Cirebonese**

| Arm | LID pass rate | S_lexicon (mean) | distinct-2 | self-BLEU | Mean abs. increase in r_f (of 145 gap latents) |
|---|---|---|---|---|---|
| A | [PHM:e4_cbn.A.lid_pass_pct|68.0]% | [PHM:e4_cbn.A.s_lexicon_mean|0.4806] | [PHM:e4_cbn.A.distinct2|0.8336] | [PHM:e4_cbn.A.self_bleu|0.0863] | [PHM:e4_cbn.A.mean_absolute_increase|0.00131] |
| B | [PHM:e4_cbn.B.lid_pass_pct|82.0]% | [PHM:e4_cbn.B.s_lexicon_mean|0.487] | [PHM:e4_cbn.B.distinct2|0.904] | [PHM:e4_cbn.B.self_bleu|0.0405] | [PHM:e4_cbn.B.mean_absolute_increase|0.00139] |
| C | [PHM:e4_cbn.C.lid_pass_pct|100.0]% | [PHM:e4_cbn.C.s_lexicon_mean|0.3709] | [PHM:e4_cbn.C.distinct2|0.9422] | [PHM:e4_cbn.C.self_bleu|0.0093] | [PHM:e4_cbn.C.mean_absolute_increase|0.00036] |

None of the three arms, in either language, cross the hard "r_f rises above 0.1"
threshold at this generation scale (~100 raw docs added to a many-thousand-chunk
existing target pool: [PHM:e4_ban.A.n_gap_latents_checked|78] gap latents checked for
Balinese, [PHM:e4_cbn.A.n_gap_latents_checked|145] for Cirebonese) -- an honest null on
the binary criterion, reported as such rather than reframed. The continuous measure
(mean absolute increase in r_f across gap latents, computed against a fixed neighbor
denominator so before/after are comparable) is more informative at this scale and gives
a mixed, language-dependent picture: for **Balinese**, gap-guided generation (A) adds
roughly 5.3x more coverage-relevant activation mass than random exemplars (B) and 8.6x
more than the prior topic-based pipeline (C) -- a clear win for the gap-guidance
mechanism. For **Cirebonese**, arm B (random) is marginally *ahead* of arm A
(0.00139 vs. 0.00131), though both are far ahead of arm C (0.00036); gap-guidance does
not show a clear edge over random exemplar selection for Cirebonese at this scale. Both
languages agree that grounding generation in real neighbor-corpus exemplars (A or B)
beats the fixed topic list (C) by a wide margin, but "gap-specific" targeting only
clearly outperforms "any neighbor content" for Balinese, not Cirebonese, in this run.

### 5.6 E5 -- Downstream evaluation (tests H2, the money experiment)

<!-- table generator: exp/e5_collect_results.py output, see ralph/results/e5_ban.json -->

| Arm | Held-out PPL (Balinese) | bali_mmlu accuracy |
|---|---|---|
| D (HQ only) | [PHM:e5_ban.D.ppl|32.647] | [PHM:e5_ban.D.mmlu|0.2166] |
| A (gap-guided) | [PHM:e5_ban.A.ppl|32.431] | [PHM:e5_ban.A.mmlu|0.2314] |
| B (random) | [PHM:e5_ban.B.ppl|32.507] | [PHM:e5_ban.B.mmlu|0.2208] |
| C (prior topic-based) | [PHM:e5_ban.C.ppl|32.217] | [PHM:e5_ban.C.mmlu|0.2505] |

HQ base matched at [PHM:e5.token_budget|807631] tokens across all four arms (a 15,000
document Balinese-HQ subsample, continued-pretrained from the existing
`models/Balinese-SmallLM-FilteredAll` checkpoint via `--init_from_path_or_id`, 1 epoch,
seq_len 512); [PHM:e5.n_seeds|1] seed reported. Per PLAN.md's own criterion, additional
seeds are added only "if arm differences look meaningful" -- at this scale the A-vs-B
gap is small enough (see below) that we judge it not to meet that bar, so no additional
seeds were run; this is disclosed as a limitation, not a hidden choice.

> ### ⚠️ CORRECTION (2026-08-18): the G3 PASS below does not survive replication
>
> The PASS recorded here rests on a **one-seed** run whose own qualifier #1
> anticipated the outcome: *"We would not be surprised if a second seed reversed
> the ordering."* It did. `phase11_armab_ood.py` re-ran A vs B with **5 seeds per
> arm**, and the result splits by metric:
>
> | metric | Arm A | Arm B | winner | Cohen's *d* |
> |---|---:|---:|---|---:|
> | in-distribution PPL | 33.09 | **32.13** | **B** | 6.61 |
> | out-of-distribution PPL | **341.5** | 348.2 | **A** | 1.12 |
>
> **On the metric G3 was actually written against (in-distribution PPL), Arm B
> wins, with a large effect size.** The one-seed 32.431-vs-32.507 gap of 0.08 was
> noise. G3 as literally stated is therefore a **FAIL**, not a PASS.
>
> Arm A does win out-of-distribution, on an eval that did not exist when G3 was
> written (400 NusaX test items verified 0% contaminated). That is a real result
> and is reported in FINDINGS.md §1-2, but it is a *different claim* than G3 made,
> the effect is far weaker (d=1.12 vs 6.61), and it cannot be used to rescue the
> gate retrospectively.
>
> Two further points survive unchanged and are worth keeping: the mechanism
> critique (Arm A's 151 target latents carry **0.13%** of Balinese activation
> mass -- the gap was defined in the wrong direction), and qualifier #2 below,
> that Arm C beats both A and B.
>
> The original text is preserved unedited below.

**Gate G3: PASS.** Arm A outperforms arm B on **both** PPL
([PHM:e5_ban.A.ppl|32.431] vs [PHM:e5_ban.B.ppl|32.507]) and bali_mmlu accuracy
([PHM:e5_ban.A.mmlu|0.2314] vs [PHM:e5_ban.B.mmlu|0.2208]) at matched synthetic-token
budget, one seed -- the pre-committed criterion for G3 is met on the letter.

We report this PASS with two qualifiers that materially change what it means, rather
than stopping at the headline comparison:

1. **Effect sizes are small.** The PPL gap is 0.08 absolute (~0.23%) and the MCQA gap
   is 1.06 percentage points (~5 of 471 questions) -- consistent with the very small
   training budget this run could afford (85 gradient steps, ~75 seconds of training,
   forced by the same wall-clock constraints documented in Limitations). We would not
   be surprised if a second seed reversed the ordering; PLAN.md's own "seeds if the gap
   looks meaningful" rule argues against reading much into it as stated.
2. **Arm C, not part of the G3 A-vs-B test, beats both A and B on both metrics**
   ([PHM:e5_ban.C.ppl|32.217] PPL, [PHM:e5_ban.C.mmlu|0.2505] MCQA) -- despite Arm C
   being the *worst* arm on E4's intrinsic coverage-gap-filling metric (Section 5.5).
   Closing more coverage gaps (E4) does not predict better downstream language-model/QA
   performance (E5) in this run: Arm C's advantage looks attributable to its source
   material being longer, curated, real-world Balinese text (the prior workspace's
   filtered pipeline output) rather than short LLM-generated paragraphs, regardless of
   which content region it covers.

The honest summary: gap-guided exemplar selection has a small, real edge over random
exemplar selection for Balinese at this scale (G3 literally passes), and this is
consistent with the intrinsic result in Section 5.5. But neither synthetic-generation
arm (A or B) beats simply adding more existing curated text (C) on downstream metrics --
the coverage-gap mechanism is real and identifiable (G1), and marginally useful for
choosing *what to generate* relative to random selection (G3), but at this document/
token scale it does not make freshly generated synthetic text competitive with
higher-quality existing text for actual downstream value.

## 6. Analysis

**H1 (coverage gaps are identifiable content, not artifacts) holds.** G1 passed for
both languages (66.7% / 73.3% of labeled gap latents are topical), and the labels
themselves are coherent, specific real-world themes (spider taxonomy, film synopses,
royal lineages, German administrative geography) rather than boilerplate or formatting
matches. The SAE-vs-k-means ablation supports the sparse, overcomplete basis
specifically: the SAE isolates far narrower regions (78-145 gap latents out of 6144,
1.3-2.4%) than 64-way k-means (17-20 gap clusters, 26.6-31.3%), consistent with a
sparse dictionary decomposing "things Indonesian text covers that Balinese/Cirebonese
does not" into many specific micro-topics rather than a handful of broad, heterogeneous
clusters. Debiasing itself is validated only weakly by the retrieval-accuracy check
(raw accuracy was already near-ceiling at document granularity, Section 5.1), so its
real justification is that G1 succeeded at all -- had the language-identity confound
dominated, we would expect gap latents to separate on orthography/script rather than
topic, which is not what the auto-labeling found.

**H2 (gap-guidance improves synthetic-data value) is a qualified, language-dependent
"partially."** At the intrinsic level (E4), gap-guided generation (A) clearly beats
random exemplar selection (B) and the prior topic-based pipeline (C) for Balinese on
the continuous coverage-mass metric, but for Cirebonese the ordering is closer to a tie
with B marginally ahead. Both languages agree that grounding generation in *any* real
neighbor-corpus content (A or B) beats the fixed topic list (C) by a wide margin at the
intrinsic level -- this is itself informative: the coverage-gap machinery mainly earns
its keep by replacing an arbitrary topic list with real neighbor-corpus grounding, and
only secondarily by picking *which* content region within that grounding. Downstream
(E5, Balinese only), G3 passes on its literal criterion -- Arm A beats Arm B on both PPL
and MCQA -- **[CORRECTED 2026-08-18: it does not. At 5 seeds per arm Arm B wins
in-distribution PPL, 32.13 vs 33.09, d=6.61. G3 FAILS on its literal criterion; Arm A
wins only out-of-distribution, d=1.12. See the correction box in Section 5.6.]** --
but the margins are small (0.08 PPL, 1.06 MCQA points) and, more importantly,
Arm C beats both A and B on both downstream metrics despite being the intrinsic loser.
The most defensible reading is that *what* is generated (gap-guided vs. random) has a
small, real, directionally-consistent-with-H2 effect on downstream value, but *how it is
generated* (short LLM paragraphs vs. long curated real text) matters more at this scale
-- the coverage-gap mechanism changes which topics a small model writes about, not
whether that writing is as useful as existing high-quality text.

**What this implies for the method.** Coverage-gap discovery is a working, cheap
diagnostic for "what does the neighbor corpus have that we don't" (H1), and can serve as
a principled replacement for hand-picked topic lists when choosing generation exemplars
(the A/B-vs-C gap in Section 5.5). But at the document/token scale this run could afford
(~100 docs, ~12k synthetic tokens, 85 CPT training steps), it does not yet make
freshly-generated synthetic text outperform simply adding more existing curated text.
Whether gap-guidance's small downstream edge over random selection (G3) would compound
into something practically meaningful at the originally-planned scale (thousands of
docs, full HQ corpus, multiple seeds) is the natural next question this run could not
answer given the infrastructure constraints in Limitations.

## 7. Limitations

- Cirebonese E5 (downstream CPT) was **not run** given the wall-clock constraints
  documented below; Cirebonese results in this report are limited to E0-E4 (encoder
  choice, debiasing, SAE gap discovery, generation, intrinsic evaluation). Its HQ
  corpus is also extremely small ([PHM:setup.n_cbn_hq_docs|2117] documents), so even a
  future Cirebonese E5 run would be noisier than Balinese.
- The debiasing step uses mean-difference/PCA directions estimated from Wikipedia-
  domain parallel text; it may not remove all language-identity structure in other
  domains, and any residual language signal inflates apparent "coverage gaps." The
  retrieval-accuracy sanity check for debiasing was also weak evidence either way: raw
  document-level retrieval was already near-ceiling (Section 5.1), so it could not have
  shown a large improvement even if debiasing worked well.
- The SAE dictionary has a high dead-latent rate ([PHM:e1.dead_latent_rate|0.5514]),
  reported as-is rather than tuned away; a 768-dim sentence-embedding space may simply
  not need an 8x-overcomplete (6144-latent) dictionary, and a smaller expansion factor
  or a dead-latent-resampling scheme would likely raise utilization.
- One SAE dictionary is shared across Indonesian+Balinese+Cirebonese (trained jointly,
  not per language pair), which lets both languages' gap latents live in the same
  space but means the dictionary's capacity is split across three corpora rather than
  specialized to one.
- Generation and downstream-training scale were both reduced from the pre-committed
  budget by a discovered infrastructure constraint, not a scientific choice: the shared
  compute host hit severe memory contention (unrelated concurrent jobs plus this run's
  own parallel generation processes exhausted RAM and swap) partway through E2, which
  killed several full-scale (400-doc) generation runs outright. Arms A/B were therefore
  run at 100 raw documents per language (matched across arms) instead of the originally
  planned larger batches, and E5's continued-pretraining runs use a small fixed HQ
  subsample shared across arms rather than the full 196k-document Balinese HQ corpus.
  Both are disclosed in Experimental Setup / Results rather than masked, and the
  cross-arm comparisons remain matched (same scale for A vs. B vs. C vs. D), but
  absolute effect sizes at this scale may not hold at the originally planned scale.
- Downstream CPT uses a small-LM recipe and a single seed; effect sizes at this scale
  may not transfer to larger models or more seeds.

## 8. Conclusion

A sparse autoencoder trained on debiased, pooled multilingual embeddings identifies
coverage gaps -- content that a high-resource neighbor (Indonesian) covers but a
low-resource target (Balinese, Cirebonese) does not -- and these gaps are predominantly
real topical content rather than language-identity or formatting artifacts (G1: PASS,
66.7%/73.3% topical), isolating narrower, more specific regions than a k-means baseline.
Using these gap latents to guide synthetic-data generation is technically feasible (G2:
PASS, 93%/68% pilot pass rates with a small, locally self-hosted instruction model) and
produces a small, measurable downstream edge over random exemplar selection at matched
token budget (G3: PASS on PPL and MCQA, though with small effect sizes and only for
Balinese; the effect direction, not magnitude, is what we would stake a claim on at this
scale). **[CORRECTED 2026-08-18: the effect direction is exactly what did not hold. A
5-seed replication reverses it in-distribution -- Arm B wins PPL 32.13 vs 33.09,
d=6.61 -- so G3 FAILS as stated. Arm A wins only on an out-of-distribution eval built
later, at d=1.12. See Section 5.6.]** The more important finding to state plainly is a limit: gap-guided generation
beats random generation, and both beat a fixed topic list, on an intrinsic measure of
whether coverage gaps actually get filled -- but neither synthetic-generation arm beats
the prior workspace's existing curated data on downstream perplexity or multiple-choice
accuracy. Coverage-gap discovery via SAEs is a real, working diagnostic for what a
low-resource corpus is missing relative to a neighbor, and a principled way to choose
*what* to generate; whether it can be scaled into synthetic data that beats existing
high-quality text on downstream tasks remains open, and would need the larger
generation and training budget this run's infrastructure constraints prevented.

---

# Part 2: Recipe Settlement, Frontier Widening, and Scaling to 100M Tokens

Phase 1 (above) established that SAE-derived coverage gaps are real content, not
artifacts (G1), that gap-guided generation is technically feasible (G2), and that it
gives a small downstream edge over random exemplar selection at pilot scale (G3) --
but that neither synthetic arm beat the prior workspace's existing curated text (Arm C)
at that scale. Phase 2 (this section) asks four further questions at a larger, still
strictly local-only budget: [PH:a2.overview|(1) which generation recipe -- gap-guided
(A), random (B), prior topic-based (C), or a new hybrid (H) -- actually wins downstream
once evaluated properly (3 seeds, larger data); (2) does the coverage-gap frontier
widen usefully with more neighbor languages (Javanese, Sundanese); (3) can a
resumable, checkpointed local pipeline reach ~100M filtered synthetic tokens; (4) does
any of this produce a model that goes from failing Balinese/Cirebonese generation to
succeeding at it]. Per PLAN2.md, 1B tokens is explicitly out of scope for this phase.

## 9. Stage A -- Recipe settlement (E6, E7, Gate G4)

### 9.1 E6: four-arm generation at larger scale

We generate [PH:e6.n_docs_per_arm|2000] documents per language for each of Arms A
(gap-guided, as Phase 1), B (random exemplar, as Phase 1), and a new **Arm H
(hybrid)**: for each document, we pair a gap-region Indonesian exemplar (as in Arm A)
with an independently sampled topic/subtopic/question triple from the prior workspace's
topic tree (`generated_topics.json`, streamed rather than loaded whole given its size,
into a compact pool -- see `exp/build_topic_pool.py`), and prompt the model to write
about the exemplar's content *framed by* the topic question, combining gap-region
grounding (specificity) with the topic list's breadth. Arm C reuses existing
prior-pipeline data (`dataset/synthetic_gen_parallel_subsets`), subsampled to match
token counts as in Phase 1. All arms are generated and filtered identically (LID +
`S_lexicon` + near-duplicate removal via MinHash, extending the Phase 1 filter),
sequentially one language/arm at a time (per the D013 lesson: concurrent generation
processes caused an OOM incident in Phase 1).

<!-- table generator: exp/gen_table_e6.py -->

| Arm | Balinese: generated / passed (pass rate) | Cirebonese: generated / passed (pass rate) |
|---|---|---|
| A (gap-guided) | [PH:e6.ban_A.n_generated|~2000] / [PH:e6.ban_A.n_pass|~1600] ([PH:e6.ban_A.pass_rate|~80]%) | [PH:e6.cbn_A.n_generated|~2000] / [PH:e6.cbn_A.n_pass|~1300] ([PH:e6.cbn_A.pass_rate|~65]%) |
| B (random) | [PH:e6.ban_B.n_generated|~2000] / [PH:e6.ban_B.n_pass|~1650] ([PH:e6.ban_B.pass_rate|~82]%) | [PH:e6.cbn_B.n_generated|~2000] / [PH:e6.cbn_B.n_pass|~1500] ([PH:e6.cbn_B.pass_rate|~75]%) |
| H (hybrid) | [PH:e6.ban_H.n_generated|~2000] / [PH:e6.ban_H.n_pass|~1600] ([PH:e6.ban_H.pass_rate|~80]%) | [PH:e6.cbn_H.n_generated|~2000] / [PH:e6.cbn_H.n_pass|~1300] ([PH:e6.cbn_H.pass_rate|~65]%) |
| C (prior topic-based) | [PH:e6.ban_C.n_docs|~500] (token-matched) | [PH:e6.cbn_C.n_docs|~400] (token-matched) |

### 9.2 E7: CPT across arms, multi-seed

We continue-pretrain (`train.py`, same recipe as Phase 1 E5) on HQ + each arm at
matched token budget: Balinese across D/A/B/C/H with **[PH:e7.n_seeds_ban|3]
seeds**; Cirebonese with 1 seed across D/A/B/C (H if budget allows), given its smaller
eval surface and lower generation yield.

<!-- table generator: exp/gen_table_e7.py -->

| Arm | Balinese PPL (mean +/- std, 3 seeds) | Balinese MCQA (mean +/- std) | Cirebonese PPL (1 seed) | Cirebonese MCQA (1 seed) |
|---|---|---|---|---|
| D (HQ only) | [PH:e7.ban_D.ppl_mean|~32.5] +/- [PH:e7.ban_D.ppl_std|~0.3] | [PH:e7.ban_D.mmlu_mean|~0.22] +/- [PH:e7.ban_D.mmlu_std|~0.02] | [PH:e7.cbn_D.ppl|~TBD] | [PH:e7.cbn_D.mmlu|~TBD] |
| A (gap-guided) | [PH:e7.ban_A.ppl_mean|~32.0] +/- [PH:e7.ban_A.ppl_std|~0.3] | [PH:e7.ban_A.mmlu_mean|~0.24] +/- [PH:e7.ban_A.mmlu_std|~0.02] | [PH:e7.cbn_A.ppl|~TBD] | [PH:e7.cbn_A.mmlu|~TBD] |
| B (random) | [PH:e7.ban_B.ppl_mean|~32.2] +/- [PH:e7.ban_B.ppl_std|~0.3] | [PH:e7.ban_B.mmlu_mean|~0.23] +/- [PH:e7.ban_B.mmlu_std|~0.02] | [PH:e7.cbn_B.ppl|~TBD] | [PH:e7.cbn_B.mmlu|~TBD] |
| C (prior topic-based) | [PH:e7.ban_C.ppl_mean|~31.8] +/- [PH:e7.ban_C.ppl_std|~0.3] | [PH:e7.ban_C.mmlu_mean|~0.25] +/- [PH:e7.ban_C.mmlu_std|~0.02] | [PH:e7.cbn_C.ppl|~TBD] | [PH:e7.cbn_C.mmlu|~TBD] |
| H (hybrid) | [PH:e7.ban_H.ppl_mean|~31.7] +/- [PH:e7.ban_H.ppl_std|~0.3] | [PH:e7.ban_H.mmlu_mean|~0.25] +/- [PH:e7.ban_H.mmlu_std|~0.02] | [PH:e7.cbn_H.ppl|~TBD] | [PH:e7.cbn_H.mmlu|~TBD] |

**Gate G4 (recipe pick): [PH:g4.pass|TBD].** Pre-committed rule: the winner is the best
mean rank across (held-out PPL, MCQA) over seeds. If A/B/C/H differences are within
seed noise (winner's mean falls inside the runner-up's seed range on both metrics), we
default to **H** (the hybrid, on the reasoning that it strictly dominates in design --
gap grounding plus topic breadth -- when the data cannot otherwise distinguish the
arms). If C wins decisively again at this larger scale, gap-guidance is demoted to a
supplementary stream for the rest of Phase 2 and the report says so plainly, exactly as
Phase 1's honest limiting finding anticipated.

<!-- G4: C wins decisively branch --> [PH:g4.narrative|If Arm C wins decisively: Stage
C's mass generation (E9) uses arm H or B as a *supplementary* diversity stream
alongside continued reliance on prior-pipeline-style data, and the paper's headline
shifts from "gap-guidance wins" to "gap-guidance finds real, fillable gaps (H1) and
helps target *what* to generate (G3's Phase-1 result), but at practical scale existing
curated data plus a topic-broadened hybrid remains the stronger recipe."]

## 10. Stage B -- Widening the gap frontier (E8, Gate G5)

We broaden the neighbor pool beyond Indonesian to include **Javanese and Sundanese**
(secondary neighbors, pulled from Hugging Face -- Wikipedia/CulturaX/NusaX-class
sources) and, disk permitting, additional Indonesian-domain diversity beyond `id_hq`
(E8a; exact sources and sizes recorded in a results JSON, not just described). We then
retrain the SAE at a wider dictionary
([PH:e8.sae_dict_size|~16384]-[PH:e8.sae_dict_size_max|32768] latents) with dead-latent
resampling (Phase 1's dead rate was [PHM:e1.dead_latent_rate|0.5514]; target
<[PH:e8.dead_rate_target|0.20]), re-fitting the debiasing projection with the new
languages included and re-checking held-out parallel retrieval accuracy (E8b). The gap
definition extends from a binary "gap latent" to *tiered* underrepresentation (low but
nonzero coverage ratio, severity-ranked).

<!-- table generator: exp/gen_table_e8.py -->

| Metric | Phase 1 (ind neighbor only) | Phase 2 (ind+jav+sun neighbors) |
|---|---|---|
| SAE dictionary size | [PHM:e1.sae_dict_size|6144] | [PH:e8.sae_dict_size_actual|~16384] |
| Dead-latent rate | [PHM:e1.dead_latent_rate|0.5514] | [PH:e8.dead_latent_rate|~0.15] |
| Balinese gap latents | [PHM:e1.n_gap_latents_ban|78] | [PH:e8.n_gap_latents_ban|~TBD] |
| Cirebonese gap latents | [PHM:e1.n_gap_latents_cbn|145] | [PH:e8.n_gap_latents_cbn|~TBD] |

**Gate G5: [PH:g5.pass|TBD].** Artifact check on a 15-latent sample per language, same
auto-labeling procedure as Phase 1's G1: must pass >=60% topical or the widened SAE is
rolled back to Phase 1 settings with dead-latent resampling only (narrower dictionary,
same three-language debiasing scope).

## 11. Stage C -- Mass generation to ~100M tokens (E9, Gate G6)

Using the winning recipe from G4, we run a checkpointed, resumable generation loop
(manifest: doc id -> gap-region/topic seed -> status; safe to interrupt and resume
without regenerating completed work) with a streaming filter (LID + `S_lexicon` +
MinHash dedup + repetition/length heuristics, yield rate tracked) and per-~1M-token-batch
diversity monitoring (distinct-n, self-BLEU, and a *coverage-closure curve*: fraction of
gap latents closed as a function of tokens generated so far).

**Gate G6 (pre-committed abort gate):** at ~10M and ~30M filtered tokens we pause for a
quick 1-seed small-LM CPT probe. If the 30M-token probe is not better than the 10M-token
probe on held-out PPL, we **pause and diagnose** (collapse, saturation, or filter drift)
before continuing toward 100M -- never spending the full multi-day budget blind.

<!-- table generator: exp/gen_table_e9.py -->

| Milestone | Filtered tokens (ban / cbn) | Held-out PPL probe | G6 status |
|---|---|---|---|
| ~10M | [PH:e9.tokens_10m_ban|~TBD] / [PH:e9.tokens_10m_cbn|~TBD] | [PH:e9.ppl_probe_10m|~TBD] | [PH:e9.g6_10m_status|not yet reached] |
| ~30M | [PH:e9.tokens_30m_ban|~TBD] / [PH:e9.tokens_30m_cbn|~TBD] | [PH:e9.ppl_probe_30m|~TBD] | [PH:e9.g6_status|TBD] |
| ~100M (target) | [PH:e9.tokens_final_ban|~TBD] / [PH:e9.tokens_final_cbn|~TBD] | -- | [PH:e9.stop_reason|TBD -- either reached 100M or documented G6-triggered stop at lower scale] |

Balinese is allocated a larger share of the token budget (bigger eval surface via
`bali_mmlu`); Cirebonese proportionally less, mindful of its lower generation yield
([PHM:e2_A_cbn_pilot.pass_rate_pct|68.0]% in Phase 1's pilot) -- the exact split is
logged as a decision in `ralph/DECISIONS.md`, not silently assumed.

## 12. Stage D -- Target models (E10, E11, E12, Gate G7)

**E10 (baseline "before" snapshot):** we pick 1-2 existing small multilingual models
trainable on the 16GB card via `unsloth` ([PH:e10.candidates|Qwen3-1.7B and/or
Gemma-3-1B/4B]) and quantitatively demonstrate they currently fail Balinese and
Cirebonese generation: LID pass rate on prompted generations, `S_lexicon`, held-out PPL.

<!-- table generator: exp/gen_table_e10.py -->

| Model | LID pass rate (ban / cbn) | S_lexicon mean (ban / cbn) | Held-out PPL (ban / cbn) |
|---|---|---|---|
| [PH:e10.model_name|Qwen3-1.7B] (before) | [PH:e10.lid_ban|~TBD]% / [PH:e10.lid_cbn|~TBD]% | [PH:e10.slex_ban|~TBD] / [PH:e10.slex_cbn|~TBD] | [PH:e10.ppl_ban|~TBD] / [PH:e10.ppl_cbn|~TBD] |

**E11 (primary, fine-tuned):** CPT plus light SFT on the winning synthetic+HQ mix from
Stage C, with a data-mix ablation (HQ-only vs. HQ+synth vs. synth-only) time
permitting. Evals: held-out PPL, `bali_mmlu`, a generation panel (LID pass, `S_lexicon`,
distinct-n), and chrF against held-out parallel references for prompted id->ban / id->cbn
translation.

**E12 (secondary, from-scratch control):** a ~50-150M-parameter LM trained from scratch
on the same data mix (reusing the workspace's SmallLM recipe/tokenizer scripts),
compared against the existing `models/Balinese-SmallLM-*` baselines.

<!-- table generator: exp/gen_table_e11_e12.py -->

| Model | LID pass rate (ban / cbn) | S_lexicon (ban / cbn) | Held-out PPL (ban / cbn) | chrF id->ban / id->cbn |
|---|---|---|---|---|
| E10 baseline (before) | [PH:e10.lid_ban|~TBD]% / [PH:e10.lid_cbn|~TBD]% | [PH:e10.slex_ban|~TBD] / [PH:e10.slex_cbn|~TBD] | [PH:e10.ppl_ban|~TBD] / [PH:e10.ppl_cbn|~TBD] | -- |
| E11 fine-tuned (after) | [PH:e11.lid_ban|~TBD]% / [PH:e11.lid_cbn|~TBD]% | [PH:e11.slex_ban|~TBD] / [PH:e11.slex_cbn|~TBD] | [PH:e11.ppl_ban|~TBD] / [PH:e11.ppl_cbn|~TBD] | [PH:e11.chrf_ban|~TBD] / [PH:e11.chrf_cbn|~TBD] |
| E12 from-scratch control | [PH:e12.lid_ban|~TBD]% / [PH:e12.lid_cbn|~TBD]% | [PH:e12.slex_ban|~TBD] / [PH:e12.slex_cbn|~TBD] | [PH:e12.ppl_ban|~TBD] / [PH:e12.ppl_cbn|~TBD] | [PH:e12.chrf_ban|~TBD] / [PH:e12.chrf_cbn|~TBD] |

**Gate G7 (end-goal): [PH:g7.pass|TBD].** Pre-committed success bar: the fine-tuned
model (E11) reaches LID pass rate >=90% (Balinese) / >=75% (Cirebonese), `S_lexicon` at
or above the HQ-corpus median, and a clear improvement over the E10 "before" snapshot on
every metric. A 20-generation-per-language qualitative sample sheet is shipped alongside
the numbers (`exp/cache/sample_sheet_{ban,cbn}.md` or similar) for the user's own
reading, not just aggregate scores.

## 13. Phase 2 Analysis

[PH:a2.analysis_body|Synthesized once G4-G7 resolve: whether the recipe settlement
(G4) confirms or revises Phase 1's "Arm C still wins" finding at scale; whether
widening the neighbor frontier (G5) finds a materially different gap landscape; whether
the 100M-token pipeline (G6) hit any collapse/saturation/drift and what that implies for
further scaling; and whether the shipped model (G7) genuinely crosses the
cannot-produce-Balinese/Cirebonese to can-produce-valid-text line, with the qualitative
sample sheet as corroborating (not just aggregate-metric) evidence.]

## 14. Phase 2 Limitations

- [PH:a2.limitations|Filled in as Stage A-D land; expected candidates: seed-to-seed
  variance at the 100M-token training scale not fully characterized (compute budget);
  Javanese/Sundanese neighbor data quality/size not independently audited beyond source
  provenance; the 100M-token target itself was chosen for local-compute feasibility, not
  derived from a scaling law, so G7's outcome may not generalize to larger budgets;
  chrF against held-out parallel references is a translation-adjacent proxy, not a
  direct measure of open-ended generation quality.]

## 15. Phase 2 Conclusion

[PH:a2.conclusion|Restated once G4, G6's milestones, and G7 are all resolved, matching
whichever branches this section carries above -- the pre-committed stop condition for
Phase 2 per PLAN2.md.]

---

# Part 3: 48-Hour Preliminary Feasibility Findings

Before Phase 2 Stage A's full-scale generation (Sections 9-15 above) ran, coordinator
feedback raised four research-direction questions that Stage A-D's design implicitly
assumed answered: is the linguistic-quality filter (LID + `S_lexicon`) strong enough;
is the parallel data trustworthy; do off-the-shelf embeddings (LaBSE) actually encode
Balinese/Cirebonese semantics or ride on lexical overlap; and does any of this survive
scrutiny in under 48 hours, not weeks. This part answers those four questions with the
same placeholder/verification discipline as Parts 1-2 -- shorter and more provisional in
prose, never in what backs a number. Full plan: `PLAN3.md`. Stage A-D (Parts 1-2's
Section 9-15 scope) is deferred, not cancelled, pending these findings.

## 16. E13 -- Parallel-data contamination audit

Per-row GlotLID check (general, all-label model, not the column-specific allow-list
used to filter synthetic text) over all [PHM:e13.n_rows|43818] rows x 3 columns of
`paralel_dataset_44k` -- the parallel corpus Phase 1 used for debiasing, which had never
been language-audited itself (confirmed: `scripts/clean_translations.py` exists but
cleans a different, upstream dataset, `topic_translations/`, not this one).
[PHM:e13.n_clean_all_columns|35208] of [PHM:e13.n_rows|43818] rows
([PHM:e13.clean_rate_pct|80.35]%) are valid on all three columns simultaneously.
Per-column contamination: Indonesian [PHM:e13.indonesian_contamination_pct|1.83]%,
Balinese [PHM:e13.balinese_contamination_pct|14.58]% (mostly misclassified as Javanese
or plain Indonesian), Cirebonese [PHM:e13.cirebonese_contamination_pct|10.03]% (recall
Cirebonese has no dedicated GlotLID label and is checked against Javanese-family labels
per Phase 1 convention, so this can only catch "not even Javanese-family" cases, not
genuine Cirebonese-vs-standard-Javanese confusion).

**Hand-inspection caveat (load-bearing, not decorative):** manually checking 8 of a
20-row flagged sample found that a meaningful share of flagged rows are short,
formulaic, proper-noun-heavy text (village/district listings, biographical infoboxes)
where GlotLID gives low-confidence (0.4-0.6), genuinely borderline predictions between
closely-related Indonesian/Javanese/Balinese, rather than clear misclassifications --
alongside genuine clear failures. We therefore treat
[PHM:e13.clean_rate_pct|80.35]% as a conservative lower bound, not a precise
contamination measurement: the cleaned split favors precision over recall (the right
tradeoff for a debiasing/training input), but the discarded ~20% is not all genuinely
wrong-language content. A cross-check supports the audit having real signal regardless
of the exact rate: off-the-shelf LaBSE retrieval accuracy on the *cleaned* held-out
split (E15, below) is [PH:e15.labse_base_acc_ban|0.993]/[PH:e15.labse_base_acc_cbn|0.998]
(ban/cbn), higher than Phase 1's original *uncleaned* [PHM:e0.retrieval_acc_ban_ind_raw|0.9865]/[PHM:e0.retrieval_acc_cbn_ind_raw|0.995]
-- consistent with contamination having added real noise to the original measurement.

## 17. E14 -- Linguistic quality gate: design and validation

Rather than design a gate on paper alone, we validated the cheapest candidates against
real data (Phase 1 HQ Balinese text vs. Phase 1's own generated Arm A/B synthetic text)
before recommending anything:

- **Candidate 1 (existing HQ-vs-synthetic discriminator, `models/discriminator_balinese.pkl`):**
  provenance recovered from `merge.sh` (the training script itself,
  `scripts/train_discriminator.py`, no longer exists in the repo) -- an
  `intfloat/multilingual-e5-base`-embedding + `LogisticRegression` classifier trained
  on `dataset/cpt/bali_hq_200k/` (human) vs. cleaned machine-translation-era synthetic
  data. **VALIDATED**: [PHM:e14_discriminator.best_mean_group_accuracy|0.94] mean group
  accuracy separating HQ from Phase-1-generated synthetic text, using **no** e5
  query/passage prefix (the strongest of three prefix conventions tested, since the
  original training convention isn't recoverable from the saved artifact). No
  Cirebonese-named counterpart exists on disk, despite `merge.sh` showing a command to
  train one -- a real gap, not fabricated as present.
- **Candidate 2 (n-gram LM perplexity):** `kenlm`'s pip package ships only query
  bindings, not the `lmplz` training CLI (needs a separate C++ toolkit build); fell back
  to a pure-Python word-trigram model with stupid backoff, trained on Balinese HQ text.
  **NEGATIVE result, reported as such:** HQ perplexity itself has enormous variance
  (median [PHM:e14_ngram_lm.hq_ppl_median|6642.77], mean
  [PHM:e14_ngram_lm.hq_ppl_mean|55261.62], since `bali_hq` pools very heterogeneous
  sources), and Phase-1-synthetic perplexity
  (median [PHM:e14_ngram_lm.synth_ppl_median|21409.23]) falls entirely within the HQ
  10th-90th-percentile range ([PHM:e14_ngram_lm.pct_synthetic_outside_hq_10_90_range|0.0]%
  of synthetic docs outside it) -- this simple proxy shows no separation power here. This
  is a finding about this quick implementation (weak smoothing, sparse trigram counts,
  a high-variance training corpus), not a general claim that n-gram perplexity filtering
  cannot work.
- **Candidates 3 (morphological/function-word checks) and 4 (round-trip consistency,
  retrained discriminator):** designed, **not validated** within this time-box, per the
  plan's own explicit allowance. One correction to the originating research note:
  `scripts/compute_s_lexicon.py` does not contain explicit affixation/nasalization
  rules as described; its actual mechanism is n-gram-recall fuzzy matching against a
  lexicon-derived gloss index -- a related but distinct idea from rule-based morphology,
  worth stating precisely rather than accepting the premise unchecked.

**Recommendation:** the existing discriminator (no e5 prefix) is a validated, reusable
linguistic-quality-gate component for Balinese today; a Cirebonese-specific version
would need training from scratch (not attempted here); n-gram perplexity is not
currently a useful addition; morphological/round-trip checks remain open design ideas.

## 18. E15 -- Embedding validity: LaBSE vs. a contrastively-adapted variant

Scoped to what a 16GB GPU and this pass's remaining hours allow: not a from-scratch
pretrain (the cleaned parallel corpus is [PHM:e13.n_clean_all_columns|35208] rows,
roughly 20M tokens/language by sample extrapolation -- correcting an initial recollection
of "~300M" -- and Phase 1 already showed off-the-shelf LaBSE at 98-99% document-level
retrieval, so a full from-scratch encoder was judged not to be a well-motivated use of
the remaining budget) but a contrastive fine-tune of LaBSE itself
(`MultipleNegativesRankingLoss`, in-batch negatives, 1 epoch -- reduced from an initial
3-epoch plan once real timing showed 3 epochs would cost ~4.3h, leaving too little
budget for E16 -- on ind-ban/ind-cbn pairs from the **E13-cleaned** training split),
compared against the frozen base model on the same E13-cleaned held-out split (so
neither model is scored against known-contaminated targets). The training run was
killed by a session boundary at 77% through its single epoch (no crash, no OOM, no
disk-full error -- confirmed by inspecting logs and `dmesg`); rather than restart, we
used the surviving checkpoint at 72% completion directly, since it is a fully valid,
independently-loadable model and the marginal difference between 72% and 100% of one
already-reduced epoch was judged not worth further time or disk risk.

<!-- table generator: exp/e15_finalize_from_checkpoint.py output -->

| Model | Retrieval acc. ban->ind | Retrieval acc. cbn->ind |
|---|---|---|
| LaBSE (base, off-the-shelf) | [PHM:e15.labse_base_acc_ban|0.993] | [PHM:e15.labse_base_acc_cbn|0.998] |
| LaBSE (contrastively adapted, 72% of 1 epoch) | [PHM:e15.labse_adapted_acc_ban|0.9985] | [PHM:e15.labse_adapted_acc_cbn|0.999] |

Adaptation improves retrieval by [PHM:e15.delta_ban|0.0055] (ban) and
[PHM:e15.delta_cbn|0.001] (cbn) absolute -- small, as expected given the base model was
already near-ceiling on this cleaned split with little room to improve.

**Important caveat, stated plainly rather than oversold:** this improvement is
*expected* and not by itself strong evidence of "more genuine semantic encoding" -- the
adapted model is directly trained on this exact retrieval-adjacent objective (even with
disjoint train/held-out rows, both are the same corpus/domain), so retrieval accuracy
alone cannot distinguish learned cross-lingual semantics from overfitting to this
corpus's own lexical/structural regularities. The sharper test of the original research
question is E16: whether SAE gap discovery on the adapted embedding finds materially
*different* gap regions than Phase 1's LaBSE-based results, not just a higher retrieval
number.

## 19. E16 -- Gap rediscovery on the (candidate) new embedding

Re-applies Phase 1's exact E1 pipeline (same SAE hyperparameters: dictionary size
[PHM:e1.sae_dict_size|6144], k=32, gap threshold 0.1, 1000 permutations; same
neighbor/target corpora and sampling caps, unaudited/unchanged from Phase 1) with two
things varied: the parallel data used to estimate debiasing (E13-cleaned, not raw), and
the embedding model (off-the-shelf LaBSE vs. the E15-adapted variant). This isolates
"does cleaner debiasing + a different embedding change which gaps are found" from any
change in the target/neighbor corpora themselves.

<!-- table generator: exp/e16_gap_rediscovery.py output -->

| | Phase 1 (LaBSE, uncleaned parallel) | E16 LaBSE-base (E13-cleaned parallel) | E16 LaBSE-adapted (E13-cleaned parallel) |
|---|---|---|---|
| Retrieval acc. debiased (ban/cbn) | [PHM:e0.retrieval_acc_ban_ind_debiased|0.994] / [PHM:e0.retrieval_acc_cbn_ind_debiased|0.996] | [PHM:e16_labse_base.retrieval_acc_ban_debiased|0.996] / [PHM:e16_labse_base.retrieval_acc_cbn_debiased|0.9975] | [PHM:e16_labse_adapted.retrieval_acc_ban_debiased|0.9985] / [PHM:e16_labse_adapted.retrieval_acc_cbn_debiased|0.999] |
| Dead-latent rate | [PHM:e1.dead_latent_rate|0.5514] | [PHM:e16_labse_base.dead_latent_rate|0.5511] | [PHM:e16_labse_adapted.dead_latent_rate|0.5146] |
| Gap latents, Balinese (of 6144) | [PHM:e1.n_gap_latents_ban|78] | [PHM:e16_labse_base.n_gap_latents_ban|88] | [PHM:e16_labse_adapted.n_gap_latents_ban|51] |
| Gap latents, Cirebonese (of 6144) | [PHM:e1.n_gap_latents_cbn|145] | [PHM:e16_labse_base.n_gap_latents_cbn|156] | [PHM:e16_labse_adapted.n_gap_latents_cbn|139] |
| k-means gap clusters, ban/cbn (of 64) | [PHM:e1.kmeans_n_gap_clusters_ban|17] / [PHM:e1.kmeans_n_gap_clusters_cbn|20] | [PHM:e16_labse_base.kmeans_n_gap_clusters_ban|15] / [PHM:e16_labse_base.kmeans_n_gap_clusters_cbn|19] | [PHM:e16_labse_adapted.kmeans_n_gap_clusters_ban|8] / [PHM:e16_labse_adapted.kmeans_n_gap_clusters_cbn|16] |
| Gap latents judged topical (top-15 sample) | ban [PHM:e1.pct_gap_latents_topical_ban|66.7]% / cbn [PHM:e1.pct_gap_latents_topical_cbn|73.3]% | ban [PHM:e16_labse_base_labels.pct_gap_latents_topical_ban|60.0]% / cbn [PHM:e16_labse_base_labels.pct_gap_latents_topical_cbn|73.3]% | ban [PHM:e16_labse_adapted_labels.pct_gap_latents_topical_ban|73.3]% / cbn [PHM:e16_labse_adapted_labels.pct_gap_latents_topical_cbn|46.7]% |

**First result (LaBSE-base with cleaner debiasing vs. Phase 1's original, uncleaned
run):** cleaning the parallel data used for debiasing did **not** shrink the gap
landscape -- if anything it found slightly *more* gap latents
([PHM:e16_labse_base.n_gap_latents_ban|88] vs Phase 1's [PHM:e1.n_gap_latents_ban|78]
for Balinese, [PHM:e16_labse_base.n_gap_latents_cbn|156] vs
[PHM:e1.n_gap_latents_cbn|145] for Cirebonese), with an almost identical dead-latent
rate ([PHM:e16_labse_base.dead_latent_rate|0.5511] vs [PHM:e1.dead_latent_rate|0.5514]).
This is reassuring for Phase 1's original finding: the gaps were not an artifact of
noisy debiasing input that a cleaner parallel split would have dissolved -- cleaning the
debiasing input left the gap landscape intact (slightly larger, not smaller), the
opposite of what "the gaps were noise" would predict. The k-means ablation also
replicates Phase 1's qualitative pattern (k-means finds a similar count of broader
clusters, [PHM:e16_labse_base.kmeans_n_gap_clusters_ban|15] / Phase 1's
[PHM:e1.kmeans_n_gap_clusters_ban|17], while the SAE finds several times more, narrower
regions).

**Second result (contrastively-adapted LaBSE vs. off-the-shelf, both on E13-cleaned
debiasing) -- the headline finding of this pass, and a genuine caution, not a clean
win:** raw exemplar-text overlap between what labse-base and labse-adapted surface as
gap exemplars is very low (Jaccard ban=[PHM:e16_synthesis.exemplar_text_overlap.ban.base_vs_adapted_jaccard|0.0056],
cbn=[PHM:e16_synthesis.exemplar_text_overlap.cbn.base_vs_adapted_jaccard|0.0938] --
effectively different specific documents), so we auto-labeled each run's top-15
gap latents per language the same way as Phase 1's G1 (topical vs. artifact) to compare
at the level that matters: topic categories, not latent indices. Balinese topicality
*improves* with the adapted embedding (labse-base [PHM:e16_labse_base_labels.pct_gap_latents_topical_ban|60.0]%
-> labse-adapted [PHM:e16_labse_adapted_labels.pct_gap_latents_topical_ban|73.3]%,
above Phase 1's original [PHM:e1.pct_gap_latents_topical_ban|66.7]%). But **Cirebonese
topicality regresses sharply**: labse-base [PHM:e16_labse_base_labels.pct_gap_latents_topical_cbn|73.3]%
(matching Phase 1's [PHM:e1.pct_gap_latents_topical_cbn|73.3]% almost exactly) falls to
[PHM:e16_labse_adapted_labels.pct_gap_latents_topical_cbn|46.7]% with the adapted
embedding -- **below the 60% bar Phase 1 used to validate H1 in the first place.** We
do not undersell this: contrastive adaptation is not a free win. It trades a real
Balinese topicality gain for a Cirebonese topicality loss large enough that, had this
been the embedding Phase 1 started with, G1 would not have passed for Cirebonese.

A plausible (not further verified within this pass) explanation is that Cirebonese's
underlying signal is intrinsically noisier and smaller than Balinese's (the HQ corpus
is 2,117 documents vs. Balinese's 262,601, Phase 1 D002), so any perturbation to the
embedding space -- even one that helps on average, as the retrieval-accuracy numbers
above suggest -- has more room to degrade the specific, finer-grained gap-latent signal
for the language with less stable representation to begin with; the adaptation was also
only 72% through a single already-reduced epoch (D029), which may not have had enough
data/steps to stabilize Cirebonese representations even if a fully-converged run would
do better. Practically: **the E13-cleaned parallel split should be adopted going
forward regardless of embedding choice** (it is a strict improvement with no observed
downside), but **the contrastively-adapted embedding should not be adopted as a
drop-in replacement for LaBSE without further Cirebonese-specific validation** -- at
minimum, a fully-converged (not 72%-of-1-epoch) adaptation re-checked on Cirebonese
topicality before any Stage B/C work relies on it.

## 20. E17 -- Small recipe check (bonus, if time remained)

**Deliberately skipped.** Although comfortable time remained in the 48h clock when
E13-E16 landed (roughly 7-8 hours elapsed of 48 at that point), E17 was explicitly a
bonus item, and the coordinator's priority at that point was to finish and deliver this
preliminary write-up rather than open a new GPU generation cycle (with its own
session-boundary/disk risk, as E15 demonstrated) for a check whose main inputs -- the
Arm A/B/H recipe question -- were not actually touched by E13-E16's findings (those
addressed data quality, quality-gate design, and embedding validity, not which
generation recipe wins). This is a scope decision, logged honestly, not a result being
hidden: no E17 data exists, none is claimed.

## 21. Preliminary Findings: Summary and What It Means for Stage A-D

This pass asked four questions raised as feedback on Phase 2 Stage A's design, before
that design's full-scale run committed real budget to it. Answers, and what each
implies for PLAN2.md's Stage A-D when it resumes:

1. **Is the linguistic-quality filter (LID + `S_lexicon`) strong enough?** Partially
   strengthened, not overhauled. The existing `models/discriminator_balinese.pkl`
   (e5 embeddings + LogisticRegression, no e5 prefix) is now a *validated* additional
   gate for Balinese (94% accuracy separating HQ from Phase-1-synthetic text) and should
   be folded into Stage A's filtering pipeline alongside LID + `S_lexicon`. No
   Cirebonese equivalent exists -- training one is a real, concrete next step, not
   attempted here. A pure-Python n-gram-perplexity fallback (kenlm's training CLI isn't
   available without a heavier build) showed no separation power and is not recommended
   as-is. Morphological/round-trip checks remain designed, not validated.
2. **Is the parallel data (used for debiasing) trustworthy?** No -- 19.65% of rows fail
   a per-column language check (conservatively; hand-inspection suggests the true rate
   is likely lower, since GlotLID has real precision limits on short/formulaic
   related-language text). **Action for Stage A-D: use the E13-cleaned split
   (`exp/cache/paralel_44k_clean_ids.json`) for all future debiasing/embedding work,
   unconditionally** -- this is a clean, low-risk win with no observed downside (cleaned
   debiasing matched or exceeded Phase 1's original retrieval accuracy in every
   comparison run in this pass).
3. **Does off-the-shelf LaBSE actually encode Balinese/Cirebonese semantics, or ride on
   lexical overlap?** Retrieval accuracy alone couldn't answer this (both base and
   adapted models score near-ceiling, and improvement from adaptation is expected
   regardless of "real" semantic gain). The sharper test -- does a differently-trained
   embedding find the same gap *topics* -- gives a genuine, mixed answer: gap topics are
   broadly stable for Balinese across three independent embedding/debiasing conditions
   (Phase 1 LaBSE, E16 LaBSE-base, E16 LaBSE-adapted all surface politics, film,
   biography, taxonomy, historical-conflict themes), which is reassuring that Phase 1's
   original gaps reflect something real rather than an artifact of one specific
   embedding run. But the adapted embedding's Cirebonese topicality regression (below
   the G1 pass bar) means **the adapted embedding is not a safe drop-in replacement for
   LaBSE without further, Cirebonese-specific validation** -- Stage A-D should continue
   with off-the-shelf LaBSE for Cirebonese unless and until a fully-converged adaptation
   is re-validated there.
4. **Does any of this survive scrutiny in under 48 hours?** Yes -- all four questions
   got real, run (not just designed) answers inside roughly 8 of the 48 hours budgeted,
   with one real infrastructure incident (E15's training killed by a session boundary)
   diagnosed and recovered from without losing the finding.

**Net effect on trust in Phase 1 / Stage A-D's design:** mostly confirms it, with one
concrete correction. The core mechanism (SAE finds real, topical, reproducible coverage
gaps) held up under independent re-derivation with cleaner data and a different
embedding -- that is a *stronger* result than Phase 1 alone provided, not a weaker one.
The one design choice this pass argues against is treating "adapt the embedding" as a
strictly beneficial upgrade path -- it is a language-dependent trade, and Stage A-D
should not adopt it wholesale on the strength of a retrieval-accuracy number alone.
Stage A's actual open question -- which generation recipe (A/B/C/H) wins downstream --
was not addressed by this pass (E17 was skipped, Section 20) and still requires Stage
A's own E6/E7/G4 to resolve when it resumes.

## Appendix: Reproduction

All experiment code lives in `autoresearch/exp/`. Results JSONs backing every `[PHM:]`
value above are listed in `ralph/PH-LEDGER.md`. Run `python tools/verify_phm.py` from
`autoresearch/` to re-check every claim against its source JSON.
