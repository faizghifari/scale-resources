# Findings: synthetic data for low-resource Balinese

Single reference for what is established, what was retracted, and what is open.
Language: Balinese (`ban`). Last updated 2026-08-18.

---

## 1. The headline

**Real data repeated 4× plus synthetic data is the best recipe, and synthetic
data is what allows a bigger model to help at all.**

Out-of-distribution perplexity on 400 NusaX test items verified unseen:

| params | real ×4 | real ×4 + synthetic | mixture ahead by |
|---:|---:|---:|---:|
| 33.5M | 328.9 | **269.2** | 59.7 |
| 125.6M | 335.4 | **238.1** | **97.3** |
| 182.2M | 332.9 | **253.7** | 79.2 |

Two facts, both replicated across three model sizes:

- **Repetition alone does not scale.** Going from 33.5M to 182.2M parameters
  moved real-only from 328.9 to 332.9 — flat. Over the same range its
  *in-distribution* perplexity nearly halved (37.4 → 20.7). Every extra
  parameter went into fitting the 13M-token corpus harder.
- **With synthetic data, scale pays** — up to a point. The mixture improved
  269.2 → 238.1 from 33.5M to 125.6M, then fell back to 253.7 at 182.2M. It has
  an interior optimum around 125.6M, which reads as: **359M tokens supports
  about 125M parameters, and past that you need more tokens, not more
  parameters.**

**Dose-response at fixed model size (125.6M).** Adding a 100M Arm C cell splits
the two effects that were previously bundled:

| recipe | synth tokens | real share | total tokens | in-dist | **OOD** | grammar |
|---|---:|---:|---:|---:|---:|---:|
| real ×4 | 0 | 100% | 50M | 22.67 | 335.44 | 0.9750 |
| real ×4 + C 100M | 100M | 33% | 150M | **18.54** | 269.22 | **0.9805** |
| real ×4 + C 300M | 300M | 14% | 350M | 23.35 | **238.06** | 0.9760 |

Two things worth separating. **OOD improves monotonically with more synthetic
data** — 335 → 269 → 238. But **in-distribution perplexity is non-monotonic**,
best at the middle cell (18.54, the lowest recorded anywhere at this size,
beating even real ×4's 22.67). The 100M cell holds the best grammar score too.

So the mixture ratio is a real axis, not just a budget: at 33% real the model
still fits the corpus well *and* generalises much better than real-only; push to
14% real and in-distribution fit degrades while OOD keeps improving.

*Caveat, load-bearing:* these two cells differ in synthetic **share** and total
**tokens** at the same time (150M vs 350M). The monotone OOD gain cannot be
attributed to share rather than volume from this pair alone. Separating them
needs a constant-token, varying-ratio row, which has not been run.

---

## 2. The measurement problem, which is the real story

Everything above was invisible — and inverted — under the evaluation the
programme had been using.

`ban_clean_v6_val` is a random split of the *same pooled sources* as training
(`phase02e_rebuild_clean_corpora.py:186-190`). It measures corpus fit. The
corpus is formulaic: held-out human Balinese shares **55.4%** of its 10-grams
with the training split, so a model can score well by learning boilerplate.

The consequence, at its starkest:

| checkpoint | in-distribution | out-of-distribution | ratio |
|---|---:|---:|---:|
| real ×16 | **18.7** (best in programme) | **1371.5** (near-worst) | **73×** |
| real ×28 | 25.4 | 5242.5 | **206×** |
| real ×4 | 37.4 | 328.9 | 8.9× |
| real ×4 + synth | 39.8 | **269.2** | 7.1× |

The same two recipes swap rank depending on which eval you trust, with three
seeds on each side (in-distribution: real ×4 37.39 ±0.60 beats mixture 39.82
±0.23; out-of-distribution the mixture wins by 59.7).

**Repetition breaks after ~4 epochs.** Not at 16, where in-distribution
perplexity still improves — at 4, which is where every quality metric peaks.

**It is distributional overfitting, not recitation.** Verbatim 10-gram overlap
with training *falls* for the worst-generalising checkpoints (×16: 0.044, ×28:
0.045, against ×4: 0.093), and all are far below the 0.554 rate at which real
held-out Balinese overlaps the same corpus. The models emit novel word
sequences; they have simply learned the corpus's shape so tightly that unseen
text becomes improbable.

---

## 3. Quality metrics, which agree with the OOD story

**Blind fluency, three judges** (`gemini-3.7-flash`, `gpt-5.6-luna-pro`, Claude),
each passing a real-vs-scrambled control gate, agreeing at Spearman 0.71–0.81.
Cost $0.44.

| | pooled fluency /5 |
|---|---:|
| human Balinese | **4.21** |
| real ×4 | **2.73** ← best model |
| real ×8 | 2.46 |
| real ×4 + synth | 2.37 |
| real ×1 | 1.99 |

**Minimal-pair grammar** peaks at real ×4 (0.9735) and is flat after; it improves
with model size and with mixing, reaching 0.980 at `large/mix4x`.

Two caveats carried forward: every model sits ~1.5 points below human Balinese,
and all three judges under-penalise Indonesian substitution by 0.31–1.03 points,
so Indonesian leakage is systematically under-detected.

**Generation audit at 125.6M** (`phase06`, 8 prompts × 8 samples, 96 new tokens):

| checkpoint | verbatim-10g | verbatim-20g | distinct_2 | % Balinese |
|---|---:|---:|---:|---:|
| *human held-out Balinese* | *0.5536* | *0.4624* | *0.7690* | *89.8* |
| gpt2 real ×4 | 0.0836 | 0.0473 | 0.7767 | 98.4 |
| gpt2 real ×4 + C 300M | 0.0330 | 0.0244 | **0.8406** | **100.0** |
| gpt2 real ×4 + C 100M | **0.0174** | **0.0074** | 0.8322 | 96.9 |

**Mixtures memorise less and vary more than real-only at the same size** — the
mixture checkpoints sit at a third to a fifth of real ×4's verbatim overlap. This
replicates the "distributional overfitting, not recitation" result at 125.6M:
every model is an order of magnitude below the 0.5536 rate at which *human*
held-out Balinese overlaps the same corpus.

**Do not read the diversity column as a win.** Both mixtures exceed human
distinct-2 (0.84/0.83 vs 0.7690). Exceeding human lexical diversity usually
indicates incoherence rather than richness — a model sampling loosely scores high
here. distinct-2 is a diagnostic for collapse, not a quality score, and only the
fluency judges speak to quality. Note also that the 100M mixture, which took the
best grammar and in-distribution scores, has the *lowest* Balinese language-ID
rate of the three (96.9%, with 3.1% unclassifiable).

---

## 4. Why the arms failed, and which failure was real

**Arm A (SAE gap-latent guidance) — the verdict reversed, the mechanism critique
stands.** Out of distribution Arm A beats Arm B (341.5 ±7.8 vs 348.2 ±3.1,
d=1.12, 5 seeds each) while losing in-distribution (33.09 vs 32.13, d=6.61).
Asymmetric, so a dissociation rather than a clean reversal — and it measures CPT
on a base checkpoint, not the arms as complements to real data (#52). The 151 targeted
latents carry **0.13%** of Balinese activation mass and 2.4% of Indonesian's —
a peripheral sliver of both. The symmetric reverse gap (what Balinese owns and
Indonesian lacks) carries 6.07% after discounting contamination, a 47× larger
target. The gap was defined in the wrong direction — that critique survives the
reversal. Both things are true: the objective was badly chosen, *and* it was
judged on the wrong metric.

**At matched budget, Arm A and Arm C are indistinguishable.** Both were trained
at 125.6M params on real ×4 plus their own synthetic data, matched in *training*
tokens (`phase52`):

| recipe | synth tokens | in-dist | **OOD** | grammar | train s |
|---|---:|---:|---:|---:|---:|
| real ×4 | 0 | 22.67 | 335.44 | 0.9750 | 3,178 |
| real ×4 + **Arm A** | 62.10M | **18.21** | 282.38 | **0.9785** | 7,005 |
| real ×4 + **Arm C** | 62.57M | 18.41 | **280.94** | 0.9760 | 7,042 |

**The 1.44 ppl gap is not a result.** Arm C's 0.76% token surplus alone predicts
~0.12 of it, and the 5-seed Arm A/B replication measured OOD standard deviations
of 3.13 and 7.82 on this same metric — so 1.44 at n=1 per cell is comfortably
inside noise. Arm A is nominally ahead on in-distribution perplexity (18.21, the
lowest recorded anywhere in the programme) and grammar; Arm C is nominally ahead
out of distribution. All three differences are within noise. The runs are matched
on optimisation steps as well as tokens (7,112 each), so step count explains
nothing.

**What is a result: both beat real-only by ~53 ppl**, and gap-latent guidance
reaches translation-pipeline quality while operating under two handicaps —
covering 60 of 131 latents (below) and producing documents a fifth the length.
The honest summary is that a genuinely new generation method **matches** a mature
translation pipeline at matched budget. Not that it beats it.

**The 62.1M-token Arm A corpus covers only 60 of 131 available gap latents.**
`gap_exemplar_pool_ban_filtered.json` is stored **grouped by latent** — 131
contiguous blocks, largest first — and `phase12` walked it with `j = i % len(texts)`,
consuming whole latent blocks in order. At 517,400 requests against 625,432
exemplars (83% of the pool), the run therefore drew on a *prefix*: 60 latents
supplied every document, the other 71 supplied none, and the surviving 60 are
biased toward the most populous — plausibly the least distinctive — gaps.

Audit of the resulting corpus (514,389 passing docs):

| property | value |
|---|---:|
| exact duplicate texts | **0** (0.000%) |
| language ID `ban_latn` | **514,389** (100%) |
| distinct latents | **60** of 131 |
| single most common latent | 2.83% of docs |
| top-10 latents | 26.66% of docs |
| s_lexicon mean (p05 / p50 / p95) | 0.590 (0.442 / 0.593 / 0.724) |

The corpus is clean — no duplication, no language leakage — but **narrower in
guidance than the method claims**. Fixed for future runs with a fixed-seed
permutation of the pool before slicing (`POOL_PERM_SEED`), verified to lift
coverage of the same 517,400-request prefix from 60 latents to all 131. The
existing corpus predates the fix and is used as-is.

*This is a live confound for the matched-budget comparison:* if Arm A
underperforms, narrow latent coverage is an alternative explanation to
gap-guidance being unhelpful, and the two cannot be separated without
regenerating.

**Arm C (translation) — inherits the source's content distribution.** Arm C's
Indonesian source is separable from real Balinese at **ROC-AUC 1.0000** in
cross-lingual LaBSE space; translating moved it only to 0.9999. Diversity 0.538
against real's 0.852, inherited from the source's 0.502. Type-token ratio 3.6×
lower, Indonesian vocabulary leakage 12.87% against ~4% for Arms A/B, and a
Balinese/Indonesian length ratio pinned at median 0.937 — clause-for-clause
tracking.

**But that distance is not purely a defect.** Out of distribution the mixtures
win, and the mechanism appears to be exactly this: topical breadth (social
media, flooding, water quality) the Wikisource-heavy real corpus cannot supply.

**Not the corpus.** Pure synthetic never works at any scale: 937M synthetic
tokens at *above* Chinchilla-optimal density scores 1986 in-distribution and
1291 out. Composition, not quantity.

---

## 4a. Perplexity-filtering synthetic data does not work — in either direction

`phase03c` selected 300M synthetic tokens by perplexity under an LM trained only
on real Balinese, at identical budget and real-repeat count to the random
baseline. Both directions lose to random selection, by the same margin:

| selection | OOD ppl | in-dist ppl | grammar |
|---|---:|---:|---:|
| **random** | **269.2** | 40.02 | 0.9605 |
| best (lowest ppl) | 276.1 | 39.99 | 0.9615 |
| worst (highest ppl) | 276.2 | 40.06 | 0.9620 |

The 0.07 gap between best and worst is the result. If the filter were ranking
anything that mattered, the two extremes of a 1.54M-document corpus would not
land on top of each other. Both are simply *less diverse subsamples* than a
random draw of the same size, and they lose the ~7 ppl that costs. This runs
against the filtering literature (Doddapaneni et al., EMNLP 2024) and is
consistent with §1: synthetic data earns its place by being unlike the real
corpus, so ranking it by similarity to that corpus selects on the wrong axis.

**The diagnostic explains why, and inverts a published signature.** Zhu et al.
report synthetic text piling into the *lower* quartile of the human perplexity
range. Here the opposite holds — and the variance collapse is the real finding:

| statistic | value |
|---|---:|
| synthetic below real p25 | **0.0%** |
| synthetic above real p75 | **98.2%** |
| synthetic NLL std ÷ real NLL std | **0.111** |

Arm C is uniformly improbable under a real-Balinese LM and extremely tightly
concentrated — real Balinese has NLL std 1.77, Arm C has 0.18. There is no
quality gradient inside the synthetic corpus for a perplexity filter to find.

**Consequence:** perplexity filtering is closed as a line of work here. A useful
filter would have to score something other than agreement with the real corpus.

---

## 5. Data hygiene

- **NusaX contamination is not a benchmark leak.** 372 of 500 NusaX *train*
  items are in our corpus; **test and valid are 0% contaminated**. NusaX test
  scores from these checkpoints are valid. 17 NusaX train items sit in our val
  split (0.25%).
- **The gap-discovery corpus was 6.88% English** e-commerce spam, admitted via
  the `ring` homograph (a high-frequency Balinese preposition; 22.88% of
  documents containing it are English jewellery listings). Scoped to the SAE
  artifacts only — `ban_clean_v6` is 0.44% English, so the v6 rebuild had
  already fixed it.

---

## 6. Open

| question | status |
|---|---|
| Does filtering synthetic by real-LM perplexity help? | **Answered: no, in either direction** — see §4a |
| Does the Arm A verdict survive an OOD eval? | **No — it reverses.** A 341.5 vs B 348.2, d=1.12 (5 seeds) |
| Is Arm A a better complement than Arm C at matched budget? | **Balinese: they tie** (282.38 vs 280.94, n=1). **Cirebonese: Arm A wins** at both sizes (§8f). The Balinese tie is confounded — see §6a |
| Is the ceiling token supply? | Reframed by the owned-GPU fleet — tokens are no longer scarce, so the informative version is **tokens at fixed size** (does the Arm A win survive a healthy tok/param?) and **exemplar diversity at fixed tokens**. See §6b and `PLAN3.md` |
| Cirebonese | **Answered** — full table in §8, benchmarks in §9 |
| Is the Cirebonese win larger than seed noise? | **Answered — yes, at both replicated sizes.** 33.5M t = 5.21 d = 4.25; 125.6M t = 4.19 d = 3.42, 3 seeds each; see §6b |
| Does the Cirebonese win survive scale? | **Yes to 125.6M** (+21.53 ppl, replicated). Shape is non-monotonic, not narrowing — reverses at 8.8M (n=1). Capacity and starvation are confounded by the fixed token budget; see §6b |

---

## 6a. The Balinese tie is confounded, and the confound is now measured

The Balinese matched-budget tie (282.38 vs 280.94) was reported alongside a
suspicion that Arm A was handicapped by narrow gap-latent coverage. That was an
inference from how `phase12` walked the pool. It is now a measurement, taken
directly over the corpus that was actually trained on
(`gen_scaled_balinese_A.jsonl`):

| property | value |
|---|---:|
| records | 517,400 |
| passing the filter | 514,389 (99.4%) |
| **distinct gap latents among passing docs** | **60 of 131** |
| single most common latent | 2.83% of docs |
| top-10 latents | 26.66% of docs |

So Arm A contested the Balinese comparison on 46% of its own guidance signal,
biased toward the most populous — plausibly least distinctive — gaps.

**The fix is verified, offline and for free.** Replaying the same 517,400-request
prefix against the same 625,432-exemplar pool with `POOL_PERM_SEED = 12345`:

```
sequential walk (what shipped):    60 latents covered
POOL_PERM_SEED = 12345 walk:      131 latents covered
```

Full coverage at identical request count and identical cost. What this does
**not** establish is whether coverage was the binding constraint — that needs a
regenerated corpus and a retrain, and regeneration is a paid step
(517,400 requests, ~$22 synchronous or ~$11 via OpenRouter's batch endpoint).

**Status: deliberately not run** (decision 2026-08-19). Until it is, the honest
statement of the Balinese result is *"tie, with Arm A covering 60 of 131
latents"* — a null that cannot be separated from a handicapped one. It should
not be cited as evidence that gap guidance fails to help on Balinese.

---

## 6b. Every Cirebonese cell is n=1, and the win is narrowing

Two properties of §8f that the table does not show on its face:

1. **No error bar anywhere.** Each cell is a single training run at seed 42, so
   "Arm A by 13.3 ppl" at 125.6M has no spread to compare against and could be a
   coin flip. This is the same hole as the Balinese tie, and it is why that tie
   was never upgraded to a result.
2. **The advantage shrinks with capacity**: 43.2 ppl at 33.5M, 13.3 ppl at
   125.6M. Two points cannot separate a trend from two noisy draws, but if it is
   a trend, a linear fit in log-parameters crosses zero somewhere near
   250–350M — which would make gap guidance a **scarcity aid** rather than a
   better method, useful exactly where the model is too small to exploit the
   translation corpus.

`chain_phase24.sh` addresses both on the same axis, all on the identical cached
matched-budget datasets: seeds 43/44 at 33.5M and 125.6M for both arms, plus two
new sizes (8.8M and 284.8M) to extend the curve in both directions.

### Result (complete, 12 of 12 cells)

| size | tok/param | Arm A | Arm C | gap (C − A) | n | verdict |
|---|---:|---:|---:|---:|---:|---|
| 8.8M | 10.31 | 413.84 | 388.31 | **−25.53** | 1 | **Arm C ahead** — sign reverses |
| 33.5M | 2.72 | 251.23 ± 4.01 | 287.20 ± 11.27 | **+35.98** | 3 | **t = 5.21, d = 4.25** |
| 125.6M | 0.73 | 231.91 ± 3.48 | 253.44 ± 8.20 | **+21.53** | 3 | **t = 4.19, d = 3.42** |
| 284.8M | 0.32 | 237.92 | 240.22 | **+2.30** | 1 | converged — no error bar |

**Three things change here.**

**Both replicated sizes clear seed noise, in the same direction.** At 33.5M the
arms' ranges do not overlap at all (A: 247.75–255.62, C: 274.19–293.95). At
125.6M the single-seed gap of +13.26 was an *under*-estimate: with three seeds it
is +21.53, because seed 42 happened to be Arm C's best draw (244.53 against 260.66
and 255.12). Gap guidance beats translation at both sizes by margins far outside
optimiser noise. **This is the first time the Arm A claim has been replicated.**

**The narrowing story in §8f was the wrong shape.** The advantage is not
monotonically shrinking with capacity — it *reverses* at 8.8M, peaks at 33.5M,
and is still large at 125.6M. A least-squares line through those three points
returns a positive slope, which is an artefact of fitting a hump with a line;
`phase24_summarise.py` now refuses to fit or extrapolate when the gaps are
non-monotonic, because the "crossover near 250–350M" that a linear fit would
produce is a number the data does not contain.

**The token budget is fixed across sizes, so "capacity" and "starvation" are
confounded in this design.** Every cell trains on the same ~91M tokens, so
tok/param falls from 10.31 to 0.32 as size rises — against Chinchilla's 20,
*nothing here is well fed, and the largest model is the most starved of all*.
Consistent with that, 284.8M Arm A (237.92) is **worse** out of distribution than
125.6M Arm A (231.91): on a fixed budget the scaling curve has already turned
over between those two sizes. Two readings therefore fit the hump, and they
disagree about what to do next:

- **(a) Capacity window** — a model too small cannot exploit gap guidance, one
  large enough stops needing it.
- **(b) Starvation effect** — guidance pays only when the model is data-starved
  for its capacity, and 8.8M (the one point where Arm C wins) is simply the
  best-fed point in the sweep at 10.3 tok/param.

**The 284.8M cell refutes (b).** Under (b) the most starved cell in the sweep
(0.32 tok/param) should show the *largest* gap. It shows the smallest, +2.30 —
the arms have converged. And (a) does not fit either: at 0.32 tok/param the
284.8M model is in no sense one that "does not need help".

What the per-arm trajectories show is that **the two arms move in opposite
directions across the top of the range**:

| arm | 8.8M | 33.5M | 125.6M | 284.8M | shape |
|---|---:|---:|---:|---:|---|
| Arm A | 413.84 | 251.23 | **231.91** | 237.92 | improves, then **turns over** |
| Arm C | 388.31 | 287.20 | 253.44 | **240.22** | **monotonically improving** |

Arm A's best size is 125.6M and it gets *worse* at 284.8M (+6.01, ≈1.7× its own
seed sd). Arm C improves at every step, gaining 13.22 over the same interval
(≈1.6× its sd). The gap is not closing because gap guidance "stopped being
needed" — it is closing because **Arm C's corpus keeps scaling and Arm A's stops.**

- **(c) Corpus diversity** — the arms' corpora differ in internal diversity, not
  just token count, and diversity is what a larger model can exploit. Arm A's
  88.9M tokens come from an 840,254-exemplar pool; Arm C's 93.1M tokens are a
  9.5% slice of 983.5M distinct tokens. Predicts targeted guidance winning at
  small capacity and the diverse corpus winning as capacity grows.

**(c) IS REFUTED BY DIRECT MEASUREMENT.** phase29 scored both prepared training
sets over an identical 2M-token budget. Arm A's corpus is *less* repetitive, not
more, on five of six metrics:

| metric | mixA_match | mixC_match | favours |
|---|---:|---:|---|
| docs per 2M tokens | 29,986 | 6,579 | — |
| vocabulary | **137,407** | 67,657 | **Arm A, 2.0×** |
| type-token ratio | 0.0687 | 0.0338 | Arm A |
| exact-duplicate rate | 0.0015 | 0.0084 | Arm A |
| near-duplicate rate | **0.0000** | 0.0012 | Arm A |
| mean self-repetition | 0.0173 | 0.0206 | Arm A |
| distinct-5gram ratio | 0.9772 | 0.9819 | Arm C, by 0.5% |

The 84×-reuse-per-exemplar arithmetic did **not** produce measurable repetition.
Whatever caps Arm A, it is not near-duplicate collapse at this corpus size —
which also weakens the exemplar-reuse worry in `PLAN3.md` §2 as a *near-term*
concern, though that argument was about 60–90× reuse at Chinchilla scale, an
order of magnitude beyond anything measured here.

- **(d) Document length / fragment structure** — the arms differ **4.5× in
  document length**: Arm A emits ~67-word fragments, Arm C ~304-word documents,
  so at matched tokens Arm A hands the model 4.5× as many documents. A larger
  model has more capacity for long-range structure and gets less from short
  fragments; and Arm A's doubled vocabulary at short document length is as
  consistent with lexical *noise* a big model memorises as with genuine richness.

Reading (d) is untested. It is also a **confound underneath every matched-budget
comparison in this programme**, which has matched tokens and never document
count, document length, or long-range structure. Testing it means matching on
document count or length rather than tokens, or truncating/concatenating one arm
to the other's length profile — none of which has been done.

Both endpoints of this curve are **n=1** (8.8M and 284.8M), so the shape's ends
are unreplicated and the convergence is suggestive rather than established.
Separating (a) from (c) requires varying tokens at fixed size (`chain_phase27.sh`,
running) and exemplar count at fixed tokens (fleet, `PLAN3.md`).

*Limit of that design, carried into its output:* `prepare()` caches one dataset
per point, so every seed of a cell trains on the same bytes. The spread is
**optimiser noise only** and is a lower bound on the true variance, which would
also include which synthetic documents got sampled. A gap that fails to clear
this bar certainly fails to clear the real one.

---

## 6bis. Blind fluency disagrees with perplexity, and Arm A comes last

The judges are **validated**. After the id-alignment fix (§ below), both API
judges clear the control gate decisively — the earlier "FAIL" was an artefact of
ratings joined to the wrong documents, not a property of the judges:

| judge | real | scrambled | id-swapped | gap | gate |
|---|---:|---:|---:|---:|---|
| gemini-3.7-flash | 4.53 | 1.00 | 3.50 | **+3.53** | PASS |
| gpt-5.6-luna-pro | 3.56 | 1.33 | 3.30 | **+2.23** | PASS |

Inter-judge agreement is respectable (n=286, Pearson 0.744, Spearman 0.713,
mean |diff| 0.51). So blind LLM judging **is** a usable second axis for
Balinese, and the pessimistic reading recorded earlier is withdrawn.

**Pooled fluency, against a human ceiling of 4.39:**

| checkpoint | fluency | | checkpoint | fluency |
|---|---:|---|---|---:|
| *human ceiling* | **4.39** | | `gpt2__mixC100_4x` | 2.49 |
| `gpt2__real4x` | **2.81** | | `mix_300M_real4x` | 2.38 |
| `real_only_4x` | 2.74 | | `real_only_8x` | 2.38 |
| `gpt2__mixC_m` | 2.33 | | `gpt2__mix4x` | 2.25 |
| `real_only_2x` | 2.28 | | `mix_100M` | 2.17 |
| `real_only`/`_16x` | 1.88 | | `real_only_28x` | 1.66 |
| **`gpt2__mixA_m`** | **1.75** | | | |

Three things follow, and none of them is visible in perplexity.

**1. Every checkpoint is far below the human ceiling.** The best is 2.81 against
4.39. No configuration in this programme writes Balinese a judge rates as fluent;
the differences being argued over are differences between degrees of *not fluent*.

**2. Arm A is the WORST 125.6M checkpoint on fluency (1.75)**, below Arm C
(2.33) and well below real-data-only (2.81). Perplexity said the Balinese arms
**tie** (282.38 vs 280.94). Fluency says they do not, and it ranks Arm A last.
The two axes disagree, which is the strongest evidence yet for the position in
task #47 that generation quality should be primary rather than a supplement.

**3. No synthetic mixture beats real-only at matched size.** `gpt2__real4x`
(2.81) tops every `gpt2__mix*` cell. And among real-only variants, heavy
repetition is the worst: 4× scores 2.74 while 16×, 28× fall to 1.88 and 1.66.
Repetition degrades fluency even when it helps perplexity — which is exactly the
mechanism the diversity ladder (`mixA_div05/15/40`) was queued to price.

**CAVEATS, and they are not small.** Coverage is partial and only partly random:
gemini parsed 595/755 (78.8%), luna-pro 366/755 (48.5%) after hitting its $0.60
per-judge budget stop at item 392. The budget truncation is over a shuffled pool
so it subsamples randomly, but the *parse* drops are content-correlated — 100% of
scrambled controls parsed against 85% of real ones, biasing the gate quantity
downward. The gate passes anyway, by a margin far larger than that bias. The
Claude column is `nan`: the blind subsample was never hand-graded. Per-checkpoint
n is roughly 30–50 after drops, so the ordering within ~0.3 should not be
over-read; the Arm A gap of 0.58 below Arm C is larger than that.

**Scope.** These are **Balinese** checkpoints (`phase07_models`, `ban_16k`), not
the Cirebonese ones in `phase21_models` whose names run parallel
(`gpt2__mixA_m` vs `gpt2__mixA_match`). The Cirebonese result in §6b has **no**
generation-quality measurement; producing one needs a Cirebonese control set,
prompt, and ID-swap list, none of which exist.

---

## 6c. The matched budget throws away 11× of Arm C, and that may be the result

The matched-budget design caps Arm C at Arm A's 88.9M tokens. Arm C's corpus
actually holds **983.5M training tokens** — 1,544,286 documents at 636.9 mean
`cbn_16k` tokens — because translation scales with a bilingual lexicon while gap
guidance is bounded by an 840,254-item exemplar pool. **Arm C has 11.1× the
headroom, and Arm A has none.**

So §6b answers *"which recipe is better per token"*. It does not answer *"which
recipe should we build"*, and the existing cells already suggest the two answers
differ — by size:

### The ladder, complete through the whole corpus — 987.0M tokens (phase 27 + 31)

| size | tok/param | budget | n | Arm C OOD | vs Arm A ceiling |
|---|---:|---:|---:|---:|---:|
| 33.5M | 2.78 | 93.1M | 3 | 287.20 ± 11.27 | +35.98 |
| 33.5M | 3.03 | 101.5M | 1 | 284.80 | +33.57 |
| 33.5M | 3.08 | 103.2M | 1 | 288.04 | +36.81 |
| | | | | | *ceiling 251.23 ± 4.01* |
| 125.6M | 0.74 | 93.1M | 3 | 253.44 ± 8.20 | +21.53 |
| 125.6M | 0.81 | 101.5M | 3 | 242.51 ± 8.55 | +10.61 |
| 125.6M | 1.61 | 202.7M | 1 | **195.15** | **−36.76 AHEAD** |
| 125.6M | 3.22 | 404.9M | 1 | **177.25** | **−54.66 AHEAD** |
| 125.6M | 7.86 | **987.0M** | 1 | **155.24** | **−76.67 AHEAD** |
| | | | | | *ceiling 231.91 ± 3.48* |
| 284.8M | 0.33 | 93.1M | 1 | 240.22 | +2.30 |
| 284.8M | 0.36 | 101.5M | 1 | **227.84** | **−10.08 AHEAD** |
| | | | | | *ceiling 237.92* |

**At 33.5M, Arm C cannot buy its way out.** Three budgets spanning +11% move it
by ~3 ppl against a 36 ppl gap, and the largest budget is the *worst* of the
three. The Arm A advantage at this size is real and not a token artefact.

**At 125.6M and above, Arm C overtakes Arm A outright, and keeps descending.**
The crossing sits between 101.5M and 202.7M tokens — i.e. Arm C needs roughly
1.5–2× Arm A's budget, out of a corpus holding 11× it. By 404.9M tokens Arm C is
**54.66 ppl below** Arm A's ceiling, which is 15.7× Arm A's own seed sd. No floor
has appeared. At 284.8M params the crossing happens even earlier — a 9% token
increase is already enough.

The `mixC_200M`/`mixC_400M`/`mixC_full` cells are n=1, so the *magnitude* is
provisional. The *sign* is not: −36.76, −54.66 and −76.67 are 10.6×, 15.7× and
22.0× Arm A's seed sd, and 4.3× / 6.4× / 9.0× Arm C's own sd at the neighbouring
rungs. Seed replication is queued.

### The whole corpus is now spent, and the curve had not flattened (phase 31)

`mixC_full` takes everything that survives the filter — 1,543,954 documents,
987,021,715 training tokens, 7.86 tok/param, 16.2h on the 4060 Ti. It scores
**OOD 155.24**, another **22.01 ppl below** the 404.9M rung for 2.44× the tokens.
Ten and a half times the matched budget, and the descent has not stopped.

**The four-point fit said the opposite, and it was wrong.** Before this rung
landed, `phase30_scaling_fit` was run on four points and reported β = 1.1748,
floor 164.0, and a 1B→10B gain of +4.14 ppl — *below* the 8.20 seed noise, i.e.
"scaling past 1B is not worth committing to; the constraint is corpus QUALITY,
not volume." That fit was degenerate: **B railed against its `1e9` upper bound**,
and when B pins, β is unidentified and inflates to compensate, which is exactly
why β came out 3–4× the natural-language range. It is quarantined as
`phase30_scaling_fit.INVALID_4pt_oom.json` and must not be cited.

With five points:

| | 4-point (degenerate) | 5-point |
|---|---:|---:|
| β | 1.1748 | **0.6386** |
| leave-one-out β | *(unavailable)* | 0.4133 – 1.1748 |
| irreducible loss E | 5.0999 | 4.9181 |
| floor ppl | 164.0 | **136.7** |
| 1B → 10B gain | +4.14 (below noise) | **+15.33 (1.9× noise)** |

The verdict inverts: a 10× spend now buys a real, measurable gain. Note this is
not "the data changed the answer" — the earlier answer was an artefact of a
boundary-railed optimizer, and the fifth point is what made the fit identifiable.

**What this does and does not license.** The leave-one-out β range is 0.4133 to
1.1748 — still wide, and its upper end *is* the old degenerate value, so the
extrapolation carries real uncertainty. β = 0.64 remains roughly 2× the 0.28–0.37
that natural-language fits land on, which is expected for a synthetic corpus but
means the curve is steeper than a natural one and should be treated as such.
Above all: **987M tokens is the entire corpus**. Every row past it in the
projection table is labelled "requires N× MORE corpus than exists", so reaching
10B is not a training decision but a *generation* decision — and for Arm C,
generation is translation, bounded by how much Indonesian source text can be
sourced (§8i: Arm C's donor is full Indonesian documents, median 366 words).

**The in-distribution number moves the other way, and this is the caveat that
matters most.** Across the same gpt2 ladder, held-out *real* Cirebonese
perplexity degrades monotonically as synthetic tokens grow:

| budget | OOD | in-dist (real held-out) |
|---:|---:|---:|
| 93.1M | 253.44 | 46.66 |
| 202.7M | 195.15 | 60.53 |
| 404.9M | 177.25 | 78.51 |
| 987.0M | **155.24** | **128.79** |

OOD improves 39% while in-distribution worsens 176%. These runs hold real data
fixed at ×4 repeats while synthetic grows, so the real fraction falls from 4.01%
to 0.38% — the ladder varies synthetic volume and **dilutes real data at the same
time**. Phase 33 was built to separate the two, and did.

**RESOLVED (phase 33): the dilution is a good trade, and in-distribution
perplexity here is a memorisation readout, not a quality metric.** Holding
synthetic fixed at 404.9M and raising real repeats 4 → 16 restores the real
fraction to 3.61% — and the two metrics move in *opposite* directions:

| cell | total | real reps | real % | OOD | in-dist |
|---|---:|---:|---:|---:|---:|
| real_4x | 3.7M | 4 | 100% | 1938.45 | 484.20 |
| real_16x | 14.1M | 16 | 100% | **3081.05** | **11.87** |
| mixC_match | 93.1M | 4 | 4.01% | 253.44 | 46.66 |
| mixC_400M | 404.9M | 4 | 0.92% | **177.25** | 78.51 |
| mixC_400M_r16 | 414.0M | 16 | 3.61% | **353.60** | **8.26** |
| mixC_full | 987.0M | 4 | 0.38% | **155.24** | 128.79 |

Restoring the real fraction cuts in-distribution perplexity 78.51 → **8.26**
(9.5× better) while *doubling* OOD, 177.25 → **353.60**. The same pattern appears
without synthetic data at all: `real_16x` scores 11.87 in-distribution — the best
number in the entire programme — and **3081.05** out of distribution, the worst.

In-distribution perplexity tracks **real repetition**, not language quality. With
only 3,507 real documents, sixteen epochs memorise them, and `cbn_expanded_v4_val`
is close enough to that training distribution to reward the memorisation. A model
scoring 8.26 in-distribution generalises *twice as badly* as one scoring 78.51.
Had in-distribution been the headline metric, the whole programme would have
selected `real_16x` — the model §8g's blind judges scored at the scrambled floor.

Two consequences. First, the phase 27/31 result is **not** an artefact of
dilution: the low real fraction is what makes OOD good, so the honest reading
reverses — scaling Arm C buys generalisation, and the in-distribution cost is the
*absence of memorisation* rather than a loss of language. Second, "pair generation
past 1B with more real repeats" is now positively contraindicated at ×16. The
`r40` rung is running to locate whether any benefit exists below that.

**This inverts the §6b headline for every size at or above 125.6M.** Arm A wins
per token and loses per corpus. Since the deliverable is a model, not a
token-efficiency ratio, the build decision at ≥125.6M params is Arm C — unless
Arm A's ceiling can be lifted, which is exactly what the diversity ladder
(phase 30) and fleet regeneration (`PLAN3.md`) are for.

**What a crossing would and would not mean.** Arm A is a horizontal line here,
not a curve — its corpus is exhausted at this pool size. Arm C overtaking it
means *"Arm C wins at Arm A's ceiling"*, which is the build decision. It is
**not** evidence that Arm A loses given equal data; that needs the ceiling
lifted, via a larger exemplar pool (§ diversity scaling) or fleet regeneration.
Both are tracked in `PLAN3.md`.

---

## 8. Cirebonese

**An OOD evaluation now exists.** NusaX has no `cbn` and a Hub search finds no
public Cirebonese benchmark at all, so `phase20_build_cbn_eval.py` built one by
decontamination: `dataset/eval/cbn_ood_clean`, **673 docs / 166,759 tokens**,
zero 10-gram overlap with training. The obvious candidate had to be discarded —
`cbn_expanded_v4_val` is **76.02%** contaminated, with 353 of its 399 documents
touching training text. `cbn_valid_hq_1000` is a different source mix (653
tok/doc against train's 282) and contributed 627 clean documents.

*Caveat on every number it produces:* selected ON DISSIMILARITY to training, so
it ranks checkpoints; absolute values are not comparable to the Balinese NusaX
figures.

**The baseline is far worse than Balinese, as expected from 13.7× less data:**

| checkpoint | tokens | OOD | in-dist |
|---|---:|---:|---:|
| small real ×4 (Cirebonese) | 3.7M | **2095.47** | 557.62 |
| small real ×4 (Balinese) | 52M | 328.9 | 37.4 |

### 8a. Repetition helps the small model and destroys the large one

The full 2×2 over `{33.5M, 125.6M} × {×4, ×16}` on the same 883K-token corpus:

| params | epochs | train tokens | tok/param | in-dist | OOD | OOD/in-dist |
|---|---:|---:|---:|---:|---:|---:|
| 33.5M | ×4 | 3.7M | 0.11 | 557.62 | 2095.47 | 3.8 |
| 33.5M | ×16 | 14.1M | 0.42 | 47.17 | **1484.05** | 31.5 |
| 125.6M | ×4 | 3.7M | 0.03 | 484.20 | 1938.45 | 4.0 |
| 125.6M | ×16 | 14.1M | 0.11 | **11.87** | 3081.05 | **259.6** |

**Repetition flips sign with capacity.** Going ×4 → ×16 *improves* OOD by 29% at
33.5M and *degrades* it by 59% at 125.6M. Both models see byte-identical data;
only capacity differs. So the "~4-epoch repetition limit" is not a property of
the corpus and not a property of the method — it is a property of the
tokens-per-parameter ratio. At 0.42 tok/param the extra epochs still buy
generalisable structure; at 0.11 they buy memorisation.

**Bigger is worse here, and the in-distribution number hides it completely.** At
matched tokens (14.1M), quadrupling parameters improves in-distribution
perplexity 4× (47.17 → 11.87) while *doubling* OOD perplexity (1484 → 3081). A
practitioner watching validation loss on a held-out split of their own corpus
would read 11.87 as the best model they have ever trained on Cirebonese. It is
the worst of the four.

This is the §2 measurement problem in its sharpest form yet: the generalisation
ratio spans 3.8 → 259.6 across four runs whose in-distribution ranking is almost
exactly inverted from their OOD ranking.

*Correction:* after the 33.5M pair alone, this was written up here as Cirebonese
*reversing* the Balinese repetition result. It does not. The 125.6M pair agrees
with Balinese — ×16 destroys OOD. The 33.5M row is the exception, and it is
explained by capacity, not by language.

### 8b. Synthetic data is worth 6× more on Cirebonese than on Balinese

First synthetic cell, 33.5M params, Arm C at 100M tokens:

| recipe (33.5M) | train tokens | real share | in-dist | OOD | OOD/in-dist |
|---|---:|---:|---:|---:|---:|
| real ×4 | 3.7M | 100% | 557.62 | 2095.47 | 3.8 |
| real ×16 | 14.1M | 100% | 47.17 | 1484.05 | 31.5 |
| real ×4 + Arm C | 101.5M | **3.7%** | 86.51 | **284.80** | **3.3** |

**OOD falls 7.4× against real ×4, and 5.2× against the best real-only run.** For
comparison, the same move on Balinese — where 13.7× more real data exists — buys
1.22× (328.9 → 269.2 at the same model size). The benefit of synthetic data
scales inversely with how much real data you have, which is the premise this
programme was built on and the first direct measurement of it.

**The mixture also overfits least of anything trained here.** Its
generalisation ratio is 3.3, below even real ×4 at 3.8 and an order of magnitude
below real ×16 at 31.5. It is not trading in-distribution fit for OOD fit: it
beats real ×4 on *both* axes simultaneously, and only loses in-distribution to
the ×16 run that we already know is memorising.

**Worth stating plainly: this model is 96.3% synthetic.** 3,507 real documents
repeated four times against 154,736 generated ones. A model trained almost
entirely on machine-translated Cirebonese generalises five times better than one
trained on every real Cirebonese token we could find. At 987K real tokens,
"train on the real corpus" is not the strong baseline it is assumed to be.

*Caveat:* Cirebonese and Balinese OOD figures come from different eval sets and
are not comparable in absolute terms — only the within-language ratios above
are.

### 8c. Synthetic data is what makes parameters pay — 13× at 125.6M

Completing the grid at both model sizes (OOD perplexity):

| recipe | 33.5M | 125.6M | effect of 3.75× params |
|---|---:|---:|---|
| real ×4 | 2095.47 | 1938.45 | −7.5% |
| real ×16 | 1484.05 | 3081.05 | **+108%** |
| real ×4 + Arm C 100M | 284.80 | **232.87** | **−18.2%** |

**Parameters only pay when there is data to spend them on.** Scaling 3.75× on
the real corpus buys 7.5% at ×4 and *doubles* OOD perplexity at ×16. The same
scaling on the mixture buys 18.2%, the largest and the only reliably positive
return in the grid. This reproduces the Balinese §1 result — where real-only OOD
was flat across 5.4× parameters while mixtures improved — but far more sharply,
because the underlying scarcity is worse.

**The best Cirebonese model is `gpt2/mixC_100M` at OOD 232.87**, which is 8.3×
better than the same architecture on real data alone and 13.2× better than the
real-only run that looks best in-distribution. Its generalisation ratio is 5.2,
against 259.6 for `gpt2/real_16x`.

Reading §8a and §8c together: repetition and parameters are not substitutes for
tokens. Both make the in-distribution number better and the model worse. Only
adding genuinely new text moved both in the same direction.

### 8d. Real Javanese beats 100M synthetic tokens — the least comfortable result

Adding the *real* high-resource neighbour instead of synthetic target-language
text, at 33.5M:

| auxiliary data | train tokens | Cirebonese share | in-dist | OOD |
|---|---:|---:|---:|---:|
| none (real ×4) | 3.7M | 100% | 557.62 | 2095.47 |
| Arm C synthetic, 100M | 101.5M | 3.7% | 86.51 | 284.80 |
| **real Javanese, all of it** | 47.7M | **7.8%** | **74.39** | **267.58** |

And it holds at 125.6M, where it produces the best model in the study:

| auxiliary data | 33.5M OOD | 125.6M OOD |
|---|---:|---:|
| none (real ×4) | 2095.47 | 1938.45 |
| Arm C synthetic, 100M | 284.80 | 232.87 |
| **real Javanese** | **267.58** | **218.22** |

**Real Javanese wins on both axes, at both model sizes, with 2.1× fewer tokens.**
This is the strongest baseline the synthetic arms have faced, and the synthetic
corpus does not clear it. Stated as engineering advice: *if a high-resource
neighbour language exists, use it before you generate anything.* Synthetic
target-language data has to justify itself against that, and here it does not.

Two things keep this from being a refutation of the programme, and neither is a
rescue:

1. **It answers a different scientific question.** The programme exists to
   separate the *language* effect from multilingual transfer, which is why the
   arms are constrained to target-language-only data. mixJav is transfer — 92%
   of its tokens are Javanese, and it is substantially a Javanese model that
   happens to score well on Cirebonese. As *engineering* the comparison is fair
   and synthetic loses; as *science* they answer different questions.
2. **They are not exclusive.** Nothing tested combines them. Real neighbour plus
   synthetic target is the obvious next cell and is not in the current grid.

**The validity check passed, and it was worth running.** If a model that is 92%
Javanese scores 218.22 on `cbn_ood_clean`, it is fair to ask whether that eval
discriminates Cirebonese from Javanese at all. `small/javOnly` — Javanese alone,
**zero Cirebonese documents** — answers it:

| training data (33.5M) | tokens | in-dist | OOD |
|---|---:|---:|---:|
| Cirebonese only, ×4 | 3.7M | 557.62 | 2095.47 |
| **Javanese only, no Cirebonese** | 34.2M | **1093.24** | **487.26** |
| Javanese + Cirebonese | 47.7M | 74.39 | 267.58 |
| Arm A synthetic + Cirebonese | 92.8M | 69.77 | 250.31 |

Removing the Cirebonese data costs **1.8× on OOD** (267.58 → 487.26) and
**14.7× in-distribution** (74.39 → 1093.24). The eval is therefore measuring
Cirebonese, not the Javanese family, and every §8 number stands.

**But the same row says something uncomfortable about the baseline.** A model
that has never seen a single word of Cirebonese scores 487.26, while a model
trained on *every real Cirebonese token in existence* scores 2095.47. Cross-
lingual transfer from a related language beats the entire target-language corpus
by 4.3×. That is a statement about how little 987K tokens buys, and it is the
sharpest available argument for why generating the corpus is the only route to a
usable model here.

### 8e. A post-hoc filter, and the defect it cannot reach

The generation-time filter only asks whether the top LID label is in the
Javanese–Sundanese family. Reading the corpus showed two defects it cannot see,
and `posthoc_filter.py` removes them with two purely lexical rules — lexical so
that they need no LID and apply identically to Arm A and Arm C, which matters
because a matched-budget comparison is meaningless if only one arm is filtered.

**Rule 1 — at least one Javanese function word.** Marker lists were *derived
from the corpus* by document-frequency ratio (`phase22_posthoc_calibrate.py`)
rather than hand-written, and the method recovered the linguistically correct
words unprompted: `lan, uga, nanging, kuwi, padha, punika, ana, marang, wong`
for Javanese against `nu, jeung, ku, dina, éta, pikeun, ti, ieu, ogé, téh, teu`
for Sundanese. The discrimination is sharp:

| Javanese markers per doc | `jav_latn` pool | `sun_latn` pool |
|---|---:|---:|
| 0 | 2.7% | **76.4%** |
| 5+ | 71.4% | 0.2% |

**76.4% of sun-labelled text carries no Javanese features at all** — it is
Sundanese, not Cirebonese. Because 97.3% of jav-labelled text already clears the
bar, the rule is applied label-independently.

**Rule 2 — out-of-vocabulary rate ≤ 0.30**, against a 94,145-word vocabulary
built from real Cirebonese plus 200K real Javanese documents (a word needs 3
occurrences to count, so a real-corpus typo cannot whitelist a generated one):

| text | median OOV | p90 |
|---|---:|---:|
| real Javanese (held out) | 0.000 | 0.136 |
| real Cirebonese (held out) | 0.125 | 0.204 |
| generated `jav_latn` | 0.093 | 0.224 |
| generated `sun_latn` | **0.256** | 0.362 |

The threshold sits above real Cirebonese's p90, so it trims outliers rather than
cutting into the legitimate distribution. Applied to the full corpus:

```
kept 664,666/900,040 (73.8%)
  no_javanese_features 204,130 (22.7%)   invented_wordforms 31,244 (3.5%)
```

Arm A's post-filter budget is **88,889,226 `cbn_16k` tokens**, and Arm C is cut
to exactly that.

**What neither rule reaches, and it is the more serious defect.** Semantic
garbling in text whose words all exist: `gula tengah` for "Jawa Tengah",
`Kaler Sumatera` for "Sumatera Utara", the invented `anatap` recurring across
independent documents where a locative should be. Every word is real, so no
lexical rule fires. *A correction is on the record here:* this was first written
up as "the median document is garbled", which the control refuted — generated
`jav_latn` text has a **lower** OOV rate than real Cirebonese. The claim that
survives is only about the sun-labelled half. Measuring the garbling rate needs
a native speaker or a fluency model, not a vocabulary test; a stratified 30+30
sample is staged at `cbn_spotcheck_sample.md`.

*Scope:* `mixC_100M` in §8b/§8c was trained on the **unfiltered** Arm C corpus
and stands as reported — it is a dose-response point, not part of the matched
pair. The matched cells are not comparable to it.

### 8f. Arm A beats Arm C on Cirebonese — clearly, unlike the Balinese tie

At 33.5M, on budgets matched to **187 tokens out of 88.9 million** (0.0002%):

| recipe (33.5M) | synth tokens | in-dist | OOD |
|---|---:|---:|---:|
| real ×4 | 0 | 557.62 | 2095.47 |
| + Arm C, **exactly matched** | 88,889,039 | 84.80 | **293.47** |
| + Arm C, +9.4% over budget | 101.6M | 87.65 | 288.04 |
| + Arm C, 100M (unfiltered) | 101.5M | 86.51 | 284.80 |
| + real Javanese | 47.7M real | 74.39 | 267.58 |
| **+ Arm A, exactly matched** | **88,889,226** | **69.77** | **250.31** |

**Arm A wins by 43.2 ppl on an exactly matched token budget**, and by 14.75 ppl
on in-distribution as well. No token-count caveat remains: the two corpora differ
by 187 tokens.

The three Arm C builds form a coherent dose-response — 88.9M → 293.47,
101.6M → 288.04, 101.5M unfiltered → 284.80 — so more Arm C tokens help Arm C
monotonically, and even 14% more of them does not reach Arm A. That the
over-budget run predicted the matched run's direction correctly (I said it would
land worse than 288.04; it landed at 293.47) is a small check that the pipeline
is behaving.

Set against Balinese, where the same comparison was a **tie** (18.21 vs 18.41,
1.44 ppl apart on a metric with 5-seed SD 3.13–7.82), this is the first evidence
that **gap-latent guidance earns its keep specifically where data is scarce**.
Balinese has 13.7× more real text; there, translation was just as good. On
Cirebonese the mechanism separates decisively.

**Two caveats attach to that scarcity reading, and both are live.** The Balinese
half of the contrast is confounded — Arm A covered 60 of 131 gap latents there
against 182 of 182 on Cirebonese (§6a), so "Balinese ties" may report a
handicapped arm rather than a language where guidance does not pay. And the
Cirebonese half is n=1 per cell with an advantage that halves from 43.2 to 13.3
ppl between the two sizes measured (§6b). Scarcity is the most natural reading of
the contrast, but neither leg of it is nailed down yet.

Two internal consistency checks support the number. The over-budget Arm C
(288.04) lands within 3.2 ppl of the independently-built unfiltered `mixC_100M`
(284.80) at nearly identical token counts — two separate corpus builds agreeing.
And the post-hoc filter removed **30 of 160,000** Arm C documents (100.0% kept)
against 26% of Arm A's, so the filter is not a hidden advantage handed to Arm A;
it repaired a defect that only Arm A had.

**It holds at 125.6M, where the Balinese arms converged.** Both cells at the same
88.9M-token budget:

| recipe | 33.5M OOD | 125.6M OOD | 33.5M in-dist | 125.6M in-dist |
|---|---:|---:|---:|---:|
| + Arm C, matched | 293.47 | 244.53 | 84.80 | 45.63 |
| **+ Arm A, matched** | **250.31** | **231.27** | **69.77** | **40.71** |
| Arm A advantage | **43.2** | **13.3** | 15.0 | 4.9 |

Arm A wins at both sizes and on both axes. `gpt2/mixA_match` at **OOD 231.27** is
the best Cirebonese model in the study, ahead of the real-Javanese auxiliary
(218.22 — no longer ahead; see below) — *correction:* real Javanese at 218.22
remains the single best OOD number recorded. Arm A is the best **synthetic**
recipe and the best at matched budget, not the best model overall.

**The advantage narrows with scale, from 43.2 to 13.3 ppl.** That is the same
direction as Balinese, where the arms converged to a tie at this size. Two
readings are live and this study cannot separate them: either the mechanism's
edge is a small-model phenomenon that will vanish at larger scale, or it decays
with the *ratio* of synthetic tokens to parameters and would persist if the
corpus grew with the model. Deciding it needs a third size or a larger corpus,
and it is the most important open question the Cirebonese result leaves.

*What is still open:* n=1 seed per arm at every cell. And the arms are equal in *tokens*, not in *cost*: Arm
A's corpus took $36.85 of generation, Arm C's already existed.

### 8f-note. The earlier preliminary framing, and why it changed

First gap-guided cell, 33.5M, on the post-hoc filtered corpus:

| recipe (33.5M) | synth tokens | filtered | in-dist | OOD |
|---|---:|:--:|---:|---:|
| real ×4 | 0 | — | 557.62 | 2095.47 |
| + Arm C, 100M | 101.5M | no | 86.51 | 284.80 |
| + real Javanese | 47.7M (real) | — | 74.39 | 267.58 |
| **+ Arm A, matched** | **88.9M** | **yes** | **69.77** | **250.31** |

Arm A is the best 33.5M model in the study on both axes, ahead of unfiltered
Arm C by 34.5 ppl and ahead of the real-Javanese auxiliary by 17.3 ppl.

**Do not read this as Arm A beating Arm C yet.** Three things differ at once
between the Arm A and Arm C rows: the guidance mechanism, the post-hoc filter
(Arm A yes, `mixC_100M` no), and the token budget (88.9M vs 101.5M). The filter
alone removed 26% of Arm A's corpus as plain Sundanese or invented word-forms,
and there is no reason to think the same treatment would not help Arm C.

`mixC_match` is the control that separates them: same filter, cut to Arm A's
exact 88,889,226-token budget, leaving the guidance mechanism as the only
difference. It is queued. Until it lands, the defensible claim is narrower and
still useful — **a filtered synthetic corpus beats a real high-resource
neighbour at this model size**, which reverses §8d's ordering and suggests the
Javanese result was partly a statement about corpus quality rather than about
real-versus-synthetic.

**The generator cannot reliably stay in Cirebonese.** Where Balinese generation
passed the filter at 99.4%, Cirebonese passed at ~64% under the original filter.
The rejections were not marginal quality — they were a different language:

| reject label | share of rejects |
|---|---:|
| `sun_latn` (Sundanese) | **76%** |
| `jav_latn` low-confidence | 13% |
| `bew_latn`, `ban_latn`, `ind_latn`, `mad_latn` | 11% |

Sundanese substitution alone burned ~32% of every request. This is a real limit
on using a general-purpose LLM for a language this far down the resource curve,
and it has no analogue in the Balinese run.

**`sun_Latn` was subsequently admitted (2026-08-19), on native-speaker
judgement.** Cirebon sits on the Javanese–Sundanese border and Cirebonese draws
on both, so a Sundanese prediction can be *correct* rather than a failure. The
lexicon signal, which is independent of LID, supports it: sun-labelled output
scores median `s_lexicon` 0.333 against 0.444 for accepted jav-labelled output —
well above the 0.15 floor and heavily overlapping the accepted band.

Combined with the threshold change, the keep rate went 67% → 93.2%, roughly
tripling the corpus obtainable per dollar (~40M → ~120M `cbn_only_16k` tokens at
the $40 cap) *from filter decisions alone, with no change to the generator*.

**This is the single largest quality assumption in the corpus.** The filter can
no longer separate "Cirebonese with Sundanese features" from "the generator
drifted into plain Sundanese", and `sun_latn` was 76% of everything previously
rejected. A post-hoc filter is available if wanted — Javanese-family lexical
evidence plus `s_lexicon` — but only 13.3% of sun-labelled docs carry *any*
Javanese probability mass in the top-5 (p25/p50/p75 all 0.000), so it would be a
large cut. Deferred pending native-speaker spot-check.

**LID threshold lowered 0.7 → 0.5 for Cirebonese.** Cirebonese has no ISO code,
so GlotLID can only reach it through a PROXY label (Javanese), and a confidence
bar tuned for true Javanese penalises the target language. Measured on 800
generated documents: accepted text sits at median jav-probability **0.999** —
near-certain *standard* Javanese — while the rejected jav-labelled band sits at
**0.36–0.68**, which is what Javanese-family-but-not-Javanese should look like.
The accepted band may therefore be the *less* Cirebonese half.

Safe by construction: `evaluate_text` checks label and probability
independently, so this admits only already-`jav`-labelled text; `sun_latn` stays
rejected at any threshold. Applied retroactively at corpus-build time rather
than by regenerating — records carry the verdict they got at generation time, so
`load_arm_a` re-adjudicates the jav-labelled rejects to keep the corpus uniform.

---

### 8g. Blind fluency on Cirebonese: real-only training produces literal word salad

Phase 09 `--lang cirebonese`, 445 items, two blind judges, $0.9375. The control
gate passes on the full pool, so the scores below are interpretable:

| judge | real | scrambled | ID-swapped | gate |
|---|---:|---:|---:|---:|
| gemini-3.7-flash | 4.45 | 1.00 | 3.84 | PASS |
| gpt-5.6-luna-pro | 3.20 | 1.00 | 2.88 | PASS |

Judge agreement is Pearson **0.809** over 385 co-rated items. Gemini covered
93–100% of every group and is the primary read; luna's caveat is below.

| checkpoint | gemini | n | cov | luna | cov |
|---|---:|---:|---:|---:|---:|
| *human ceiling* | *4.56* | 39 | 98% | *3.52* | 100% |
| large / mixC_match | **2.75** | 57 | 98% | 2.33 | 74% |
| gpt2 / mixA_match | 2.68 | 63 | 100% | 2.21 | 83% |
| gpt2 / mixC_100M | 2.62 | 50 | 93% | 2.38 | 83% |
| gpt2 / mixC_match | 2.49 | 57 | 98% | 2.31 | 95% |
| large / mixA_match | 2.34 | 61 | 95% | 2.12 | 91% |
| gpt2 / real_4x | **1.00** | 47 | 98% | 1.06 | 100% |

**`real_4x` scores 1.00 with sd 0.00 — every one of 47 samples rated the floor,
identical to the scrambled controls.** A model trained only on real Cirebonese,
repeated 4×, generates text that two independent judges cannot distinguish from
word salad. This is the direct generation-quality consequence of §28: ~620 clean
Cirebonese documents is not a corpus, it is a sample. Any synthetic arm beats it
by d = 2.55 (t = 13.62).

**This is the exact opposite of the Balinese result in §6bis**, where `real4x`
scored *best* (2.81) and `mixA_m` came last (1.75). The two languages invert
because their real corpora do: Balinese has enough real text to train on, and
Cirebonese does not. Any claim of the form "real data is what matters" is a
statement about corpus size, not about data provenance.

**Arm A vs Arm C on generation quality, which is the metric §47 promotes:**

- At 125.6M, Arm A 2.68 vs Arm C 2.49 — **not significant** (t = 1.22, d = 0.22).
  The clear perplexity win at this size does not reproduce in generation.
- At 284.8M, Arm C 2.75 vs Arm A 2.34 — **significant** (t = 2.52, d = 0.46),
  and it agrees in sign with luna despite the coverage gap.

So fluency **corroborates the phase 27 crossing**: at 284.8M params, Arm C wins
on perplexity (227.84 vs 237.92) *and* on blind fluency. The two metrics
dissociated on Balinese; here they agree, which makes the ≥125.6M build decision
for Arm C substantially firmer than perplexity alone would justify.

Arm A also **degrades with scale** on fluency — 2.68 at 125.6M down to 2.34 at
284.8M (t = 1.97, d = 0.35) — mirroring the perplexity turnover in §6b, where
Arm A went 231.91 → 237.92 over the same two sizes. Two independent metrics show
the same non-monotonicity, so it is a property of the arm, not of the metric.

**Coverage caveat, and why it does not rescue Arm A.** Luna lost 48/362 replies
to `max_tokens` truncation (see below), leaving 89.2% coverage and only 74% on
`large/mixC_match`. The dropout is **not random**: scored by gemini, the items
luna dropped average **2.767** against **2.295** for the items it kept (+0.47).
Truncation removed the *better* text, presumably because fluent, content-rich
passages produce longer reasoning. So low-coverage luna cells are **deflated**,
and `large/mixC_match` — the lowest-coverage cell — is the one that already wins.
Correcting the bias would widen Arm C's margin, not close it. Gemini's read
carries the finding regardless, at 93–100% coverage everywhere.

**Instrument defect to fix before the next judge run.** `llm_client` sends
`reasoning={"effort":"low"}` while phase09 calls with `max_tokens=200`, and
OpenRouter counts reasoning tokens against the same budget as content. Long
reasoning truncates the JSON mid-token (saved raw text ends at `` ```json\n{"is_cire ``
or is empty). Retrying is not the fix — temperature 0.0 with a fixed seed
reproduces the same truncation. Raise `max_tokens` for reasoning-capable judges.
Gemini lost 3.7% this way and luna 13.3%.

---

### 8h. Arm A's ceiling is exemplar diversity, not token supply — and the fleet cannot fix it

Phase 30 stage 1. Token budget held at mixA_match's 88.9M for every cell; only
the number of **distinct documents** changes, by restricting how many gap latents
contribute. The remainder tiles to refill the budget. Latents are shuffled, not
taken largest-first, so this measures latent *breadth* rather than *productivity*.

| cell | latents | distinct docs | repetition | tokens | OOD | cost vs 1× |
|---|---:|---:|---:|---:|---:|---:|
| mixA_div05 | 7 | 48,732 | 18.0× | 91.4M | **3452.32** | +3220.41 |
| mixA_div15 | 29 | 138,341 | 6.3× | 90.7M | **519.96** | +288.05 |
| mixA_div40 | 75 | 352,689 | 2.5× | 91.1M | **274.87** | +42.96 |
| mixA_match | 182 | 876,924 | 1.0× | 91.2M | 231.91 ± 3.48 | — |

The rungs are n=1, but against a seed sd of 3.48 the smallest effect here is
12σ, so the shape is not in question.

**The damage accelerates.** Per unit of ln(repetition), loss rises by 0.19, then
0.69, then 1.81 — this is worse than a power law, and repetition costs compound
rather than accumulate. Even the gentlest rung, **2.5× repetition, costs 42.96
ppl — twice Arm A's entire matched-budget win over Arm C (21.53)**. Arm A's
advantage at 125.6M is therefore wholly contingent on its corpus being consumed
at 1×; it does not survive being stretched even slightly.

**This settles the fleet question in §PLAN3 and closes #62.** Arm A's ceiling is
set by its 840,254-item exemplar pool, and the ladder shows the ceiling is made
of *diversity*, not tokens. Nineteen more GPUs generating from the same pool
produce more tokens drawn from the same documents — i.e. they move Arm A *down*
this table, not along it. The fleet cannot lift Arm A's ceiling. Only a larger
exemplar pool can, which means more SAE gap latents or a wider source corpus,
not more inference.

**What this ladder does and does not isolate.** Restricting to 7 latents narrows
*topical coverage* as well as raising repetition; the two move together and this
design cannot separate them. That is deliberate — the fleet decision depends on
the joint variable, because generating more from a fixed pool changes neither the
pool's span nor its size. But it means the +3220 ppl at div05 must **not** be
read as "repetition alone costs that much". A clean separation would need a
fixed-topic, varying-repetition ladder, which is #63's shape.

Read together with §8g and phase 27: Arm C is still descending at 41% of its
corpus while Arm A degrades sharply the moment its corpus is stretched. The two
arms are on opposite sides of their data constraints.

**Amended by §8i.** The claim above that "only a larger pool" can lift Arm A's
ceiling is too strong. It assumes generation already extracts all the diversity
the current pool holds. §8i measures that assumption and finds it false along the
form axis, which adds a third route 8h does not list.

---

### 8i. Arm A's document form comes from the prompt, not from the donor — and #65 was filed backwards

Phase 32 (`phase32_form_diversity.py`). #65 was opened on the belief that Arm A's
documents are ~4.5× *longer* than Arm C's, unmatching document count under every
matched-budget comparison. The direction is wrong. **Arm C's documents are 4.90×
longer than Arm A's** (311.5 vs 63.6 words), so at a matched token budget Arm A
enters holding ~4.9× *more* distinct documents — a confound that favours the arm
that wins.

Both arms have an Indonesian donor on record, which makes the test symmetric: Arm
C's is the `indonesian` column of the same row; Arm A's is the exemplar, recovered
through phase12's fixed permutation (`j = perm[i % len(texts)]`, seed 12345).

| corpus | n | median | p05 | p95 | max | CV |
|---|---:|---:|---:|---:|---:|---:|
| real Cirebonese | 3,507 | 109 | 41 | 188 | **30,632** | **6.84** |
| Arm A output (passed) | 876,924 | 63 | 41 | 87 | 173 | 0.22 |
| Arm A donor pool | 840,254 | 36 | 8 | 46 | **99** | 0.42 |
| Arm C output | 1,544,286 | 316 | 159 | 436 | 745 | 0.27 |
| Arm C donor (Indonesian) | 1,544,286 | 366 | 241 | 505 | 3,795 | 0.22 |

**Donor → output length correlation is the discriminating test**, and it separates
the arms completely: Arm C **r = 0.589**, Arm A **r = 0.003**. A translator
inherits its source's length. Arm A's length is statistically independent of the
donor it was given — it is coming from somewhere else.

That somewhere else is one line. `e2_generate.build_system` hard-codes *"menulis
SATU paragraf pendek (4-8 kalimat)"* — one short paragraph, 4–8 sentences — into
every Arm A request. The output obeys: p05 41 words, p95 87, CV 0.22, and a
maximum of 173 words across 876,924 documents. Arm A has never once produced a
long document.

**There are two independent clamps, and this is the part that matters for the
research programme.** The prompt is only the second one. The first is that Arm A's
donor pool **is not made of documents at all** — it is SAE activation chunks,
median 36 words and a hard maximum of **99 words**. Arm C draws from full
Indonesian documents (median 366, max 3,795); Arm A draws from fragments. The two
arms are not sampling the same Indonesian source in different ways; they are
sampling different things. (Note the 600-character truncation in `build_user` is
therefore inert — the exemplars are already far shorter than the clip, which is
why the full-donor and clipped-donor correlations are identical to four decimals.)

So the intuition that a diverse Indonesian donor should yield a diverse Arm A is
right in principle and blocked twice in practice: **there is no long-form donor in
the pool to inherit diversity from, and the prompt would override it if there
were.** Neither is a property of gap-latent guidance. Both are implementation
choices, and both are cheap to change — which is the third route §8h omits.

**Neither arm resembles real Cirebonese in form.** Real text has CV 6.84 and runs
to 30,632 words; both synthetic arms are essentially unimodal (CV 0.22 and 0.27)
with hard ceilings at 173 and 745 words. Whatever long-document structure real
Cirebonese has — discourse, sectioning, topic shift across thousands of words — no
model trained on either corpus has seen a single example of it. This is a
plausible and untested contributor to the OOD plateau in §6c.

**Caveats.** The log-entropy column from the script is reported in the JSON but
deliberately not tabled above: it is range-normalized, so real Cirebonese's 30,632
-word outlier compresses its mass into few bins and it scores *lower* (0.465) than
Arm A's clamped output (0.604), which inverts the plain meaning of "diverse". CV
and the quantiles are the honest summary here. Separately, this section measures
*form* only — length is a proxy for register, domain, and genre, not a substitute,
and those were not measured. And the document-count confound is now known to
favour Arm A, but its *size* is not established: §8h's ladder varied distinct-doc
count by tiling (repetition), whereas Arm C simply has fewer, longer documents
with no repetition at all. Those are different manipulations and the +288 ppl from
the div15 rung must not be transferred to this comparison.

---

### 8j. The prompt clamp is real and removable — the pool clamp is still untested

Phase 34 (`phase34_form_unclamp.py`), 300 requests, $0.0178, zero errors. §8i named
two candidate causes for Arm A's form collapse and could not separate them: the
prompt's hard-coded *"SATU paragraf pendek (4-8 kalimat)"*, and a donor pool made
of SAE chunks capped at 99 words. This batch tests the prompt alone, because it is
the half that costs nothing to change.

Paired within-run design: the same 150 donors, same seed, same provider pin, run
twice — once with `build_system` verbatim, once with only the form clause swapped
for one of five sampled length bands.

**The control reproduces the production corpus almost exactly**, which is what
makes the rest interpretable:

| | production (876,924 docs) | clamped control (150) | free (150) |
|---|---:|---:|---:|
| median words | 63 | **64** | 139 |
| mean | 63.6 | **63.5** | 174.7 |
| CV | 0.2243 | **0.2213** | **0.9119** |
| p95 | 87 | **87** | 542 |
| max | 173 | 120 | **678** |
| r donor→output | 0.0032 | −0.0513 | 0.1622 |
| filter pass rate | — | 0.960 | 0.853 |

Swapping one clause widens the length CV **4.1×** and lifts the ceiling from 120
to 678 words. Band adherence is monotonic and clean — median 21 / 64 / 160 / 189 /
445 words across the five bands — and the band that restates the *current* clamp
lands at 64 words against the control's 66, an internal check that the
manipulation does only what it claims.

**So clamp 1 is real, and it is removable for free.** Arm A's uniformity was never
a property of gap-latent guidance; it was one sentence in a prompt.

**What this does NOT show, and it is the more important half.** Donor→output
correlation moved only 0.003 → 0.162, still nowhere near Arm C's 0.589. That is
*by design and cannot be read as a negative result*: bands were assigned at random,
independent of the donor, so the band — not the donor — drives length here. This
batch demonstrates that output length is *controllable*, not that it can be made to
*track a source*. Making it track would mean deriving the band from the donor's own
properties, and the donor is a ≤99-word chunk with little length signal to track.
**Clamp 2 remains untested and is still the likely binding constraint.**

**The quality cost is real but concentrated at the extremes.** Overall filter pass
falls 0.960 → 0.853. Per band: b3 0.97 and b4 0.90 hold near baseline while
delivering 160–189 word documents, so the useful middle of the range is close to
free. The two ends are where it goes: b5 (40–60 sentences) drops to 0.83 on genuine
drift out of Cirebonese over long spans, and b1 (single sentence) collapses to 0.60
— though that one is likely a measurement artefact rather than bad text, since
GlotLID is unreliable on ~21-word inputs and `MIN_CHARS` is 60. b1 should be dropped
from any production recipe regardless.

**Scale caveats.** n=150 per arm, one model, one provider pin, length only. Register,
formality and domain — the other axes — are untested, and conflating them into this
batch would have confounded the length measurement. And the gap to real text is
narrowed, not closed: real Cirebonese has CV 6.84 and runs to 30,632 words, against
the free arm's 0.91 and 678.

---

### 8k. The quality filter measured the wrong thing; the real defect is speech level, and one prompt clause fixes it

Three results from the previously-unused human annotation set (`dataset/annotation/`,
600 dual-annotated samples the programme had never opened).

**The gate we trusted does not track human judgement (#25, phase 32 analysis).**
`s_lexicon` correlates with annotator word-validity at r = 0.175 (Cirebonese) and
0.123 (Balinese) — essentially zero. On Balinese, where labels are well spread
(BAD 91 / OK 145 / GOOD 64, κ = 0.474), the filters rank *backwards*: GlotLID passes
**81.3% of BAD text but only 76.6% of GOOD**. The G2 gate's 88.3% pass rate is
therefore not evidence of quality. This does not touch the training results — those
are measured by OOD perplexity and blind fluency — but every claim of the form "the
corpus is 88% clean" is unsupported.

**Why it misses: the dominant error is REGISTER, not mistranslation (#72, phase 36).**
2,333 human substitutions parsed from both annotators. The most frequent Cirebonese
corrections are `wong→tiang`, `bisa→saged`, `reang→kula`, `uwis→sampun`,
`deweke→kiyambeke`, `jero→dalem` — familiar (ngoko) forms raised to polite (krama).
Only **11.4%** of Cirebonese corrections are untranslated Indonesian carry-over. A
lexicon-coverage metric cannot possibly detect this, because the offending words *are*
in the lexicon; they are simply the wrong speech level. Balinese is the harder case at
**39.1%** carry-over *on top of* register error, which is the most likely explanation
for annotators marking ~30% of Balinese unusable against ~2% of Cirebonese.

**One prompt clause fixes it (#74, phase 37).** `build_system` never mentioned speech
level. Adding a single sentence, paired design, same donors, gpt-oss-120b:

| arm | ngoko hits | krama hits | register score | filter pass |
|---|---:|---:|---:|---:|
| base | 186 | 52 | 0.219 | 0.917 |
| + krama clause | 76 | 313 | **0.805** | **0.975** |

A 3.7× shift, and the filter pass rate *rose*. The metric is human-derived and needs no
judge: 21 curated (ngoko, krama) pairs the annotators actually applied.

**It transfers to a model we can afford to run — but only one of them.** gpt-oss-120b
is priced out of billion-token generation, so the fix only matters if it survives
locally. Both local candidates were re-run clean at 240/240 after a readiness bug
(below):

| model | base | + krama clause | base pass | + krama pass |
|---|---:|---:|---:|---:|
| gpt-oss-120b (hosted) | 0.218 | **0.805** | 0.917 | 0.975 |
| SEA-LION v4.5-E2B (local) | 0.293 | **0.789** | 0.775 | 0.758 |
| Qwen3-4B-Instruct (local) | 0.364 | **0.288** | 0.517 | 0.442 |

**SEA-LION reproduces the effect almost exactly** (0.293 → 0.789 against gpt-oss's
0.218 → 0.805), so register control is available on hardware we own. **Qwen3-4B does
not**: the clause moves it the *wrong way*, and only about half its output clears the
LID + s_lexicon gate at all (0.517 base) against SEA-LION's 0.775. On this evidence
Qwen3-4B at Q5_K_M is not a viable Cirebonese generator and SEA-LION is.

*Instrument note.* The first local runs were contaminated: `curl -s .../health` exits 0
even on a 503, and llama-server answers `/health` with `503 {"status":"loading model"}`
while reading weights, so both probes fired before their model was up — SEA-LION lost
157/240 requests, Qwen 56/240. The survivors are not a random subset, and the Qwen
partial read 0.245 → 0.344 where the clean run reads 0.364 → 0.288, i.e. the
contamination inverted the sign of the effect. Both were quarantined as
`*.PARTIAL_503.json` and re-run against the ready payload rather than a bare response. Curation was
necessary — the raw top-50 contains Indonesian targets (`sekeret→sebuah`, the single
most frequent pair, would have made carry-over inflate the register score),
orthographic fixes, and one genuine contradiction (`ning→teng` ×25 *and* `teng→ning`
×5, annotators disagreeing on direction — itself consistent with Cirebonese regional
variation). All exclusions are recorded in the results file.

**And there is now a validated scalable instrument (#71, phase 39).** Calibrated on
the Balinese gold set, 300 items × 2 judges, $0.24:

| rater | κ vs consensus | agreement | BAD↔GOOD confusions |
|---|---:|---:|---:|
| **human ceiling** (ANT01 vs ANT02) | **0.4742** | 67.3% | 0 |
| google/gemini-3.7-flash | **0.4588** | 66.7% | **0** |
| openai/gpt-5.6-luna-pro | 0.2367 | 57.3% | 1 |

gemini reaches 96.8% of the human ceiling and reproduces the humans' zero BAD↔GOOD
confusions. luna-pro collapses to 230 OK and a single GOOD — unusable. **Limit:** BAD
recall is 0.637 (33 of 91 missed, 40 false alarms), so this is sound for ranking and
for corpus-level rate estimation with the recorded confusion matrix, but *not* a
reliable per-document gate.

**Scope.** The annotated samples come from an earlier, weaker generator, are
sentence-length (median 33 words) against the corpus's 316, and appear nowhere in the
trained corpus. They are a conservative floor on pipeline quality, not a measurement of
the 987M-token corpus. The ngoko/krama reading is inferred from the substitution pairs
and wants a speaker's confirmation. The target throughout is *acceptable*, not
native-perfect — the appropriate bar for a small model trained on a language with very
little natural data.

---

### 8l. Real Javanese beats more synthetic data by roughly 40× per token

Phase 35 (#69). Cirebonese is a Javanese variety, and ~38M tokens of real Javanese
were already on disk. Every previous cell used Javanese *instead of* synthetic
(`mixJav`) or alone (`javOnly`); none had ever combined it with Arm C at volume.

| cell | tokens | OOD | in-dist |
|---|---:|---:|---:|
| mixA_match (Arm A ceiling) | 91.2M | 231.91 ± 3.48 | 42.26 |
| mixC_match | 93.1M | 253.44 ± 8.20 | 46.66 |
| mixC_400M | 404.9M | 177.25 | 78.51 |
| mixC_full | 987.0M | 155.24 | 128.79 |
| **mixC_400M_jav** | **443.0M** | **117.03** | **66.47** |

Adding 38.1M tokens of real Javanese to `mixC_400M` cuts OOD by **60.22 ppl** (a 34%
reduction) — and beats `mixC_full` by 38.21 ppl while using **55% fewer tokens**. It
sits 114.88 below Arm A's ceiling.

**The per-token comparison is the finding.** Going from 404.9M to 987.0M synthetic
tokens — 582.2M more — bought 22.01 ppl, or 0.038 ppl per million. The 38.1M Javanese
tokens bought 60.22 ppl, or 1.579 per million. **Real neighbour-language data is ~42×
more valuable per token than additional synthetic data at this scale.**

**Both metrics improved together, which matters.** The dilution ladder (§6c) had OOD
and in-distribution moving in opposite directions, so gains there were always a trade.
Here in-distribution *also* improves (78.51 → 66.47) alongside OOD. That pattern is
what a genuine capability gain looks like rather than a rebalancing of what the model
memorises.

**The eval is not merely rewarding family resemblance.** `javOnly` — Javanese alone,
every Cirebonese document dropped — scores 487.26, far worse than anything above. The
OOD set genuinely discriminates Cirebonese from the Javanese family, so this is not
the model learning to score by looking Javanese.

**Caveats.** ~~n=1.~~ **REPLICATED, 2026-08-27 (phase45/#70):** `mixC_400M_jav` now has
three seeds — 117.03 / 118.60 / 115.29, mean **116.97, sd 1.66** — against `mixC_full`'s
two seeds at 155.24 / 149.33, mean **152.29, sd 4.18**. The 35.3 ppl gap is roughly 10×
the pooled seed sd, so the sign is not seed luck. The Javanese corpus is ~38M tokens and
that is all there is, so this particular lever does not itself scale — it is a one-time
addition, not a curve. Whether the gain survives at the full 987M synthetic budget is
untested (`mixC_full_jav` is defined but not run).

---

## 9. The quiz benchmarks measure label priors, not language

All 20 from-scratch checkpoints scored on Cirebonese MCQA (1,389 items),
Balinese MCQA (471) and Cirebonese short-answer (342, 4-way ranked).

**Not one checkpoint beats "always answer `a`".** On the 1,386 evaluated
Cirebonese items that baseline is 407/1386 = **0.2937**; five checkpoints land on
it *exactly*, because they answer `a` to every single question.

| checkpoint | OOD ppl | MCQA | answers | share |
|---|---:|---:|---|---:|
| gpt2 / + real Javanese | 218.22 | 0.2605 | — | — |
| gpt2 / + Arm A | 231.27 | 0.2828 | `a` | 75.2% |
| gpt2 / + Arm C | 244.53 | 0.2597 | `c` | 53.0% |
| small / Javanese only | 487.26 | 0.2937 | `a` | 100.0% |
| gpt2 / real ×16 | 3081.05 | 0.2937 | `a` | 100.0% |

Each model collapses onto a single letter and scores that letter's frequency in
the answer key. Perplexity spans **218 → 3081**, a 14× range, with no
relationship to MCQA. Balinese behaves identically: 7 checkpoints, 0.2017–0.2527,
none reaching baseline. Short-answer ranges 0.2398–0.2895 against 0.25 chance,
every confidence interval containing chance.

*Two corrections belong here.* Chance is **0.263**, not 0.333 — the questions
carry 2–5 choices, mostly 4, and reporting 1/3 would have made every model look
far worse than random rather than at the majority-label floor. And the first
explanation offered for the perplexity-inverted ranking — that synthetic-heavy
models have "diluted" label priors — was wrong: their priors are equally strong,
just centred on a different letter.

**What this means for the deck:** a floor effect is indistinguishable from "all
recipes are equivalent". These scores cannot rank checkpoints and should be
reported only alongside the majority-label baseline and the collapse diagnostic.

---

## 7. Retracted claims

Kept visible because the corrections are part of the result.

| claimed | status |
|---|---|
| "Repetition beats synthetic" | **Retracted.** True in-distribution, false out-of-distribution |
| "Repeating past ×4 buys nothing" | **Retracted then restored.** A 60-item single-judge pilot suggested fluency kept improving; the full three-judge data put the peak back at ×4 |
| "Arm A is a settled negative" | **Retracted.** In-distribution B wins (d=6.61); out-of-distribution A wins (d=1.12), 5 seeds each |
| "NusaX contamination requires disclosure" | **Retracted.** Train-split only; test is clean |
| "Synthetic data is worthless at any scale" | **Retracted.** It is what makes scale usable |
| "The winning mixture used Arm C only because Arm C is the only arm at scale" | **Retired, not retracted.** Arm A now exists at 62.1M and ties Arm C at matched budget |

---

## 10. Quality instruments, 2026-08-27: what the judge can and cannot measure

Three probes ran together (phase48/49/50, $0.33 total). They are reported as one
section because each is only interpretable next to the others: the first says the
generator's Balinese looks clean on every word-level marker we have, the second says a
validated judge rejects nearly half of it anyway, and the third explains why we cannot
run that judge on Cirebonese at all.

### 10a. The #74 register clause does not transfer to Balinese, because the disease is absent

phase48 replicated #74's design on Balinese with three arms (base / `+basa alus` /
`+no Indonesian`) × 100 donors on gpt-oss-120b, $0.019. The metric had to change:
#72 showed Cirebonese corrections are 11.4% Indonesian carry-over and mostly
ngoko→krama, while Balinese corrections are 39.1% carry-over — different diseases, so
register score **and** carry-over rate were scored on every arm.

| arm | register score | carry-over rate | pass rate | median words |
|---|---|---|---|---|
| base | 0.9787 | 0.0195 | 0.940 | 72 |
| `+alus` | 0.9849 | 0.0114 | 0.960 | 80 |
| `+noidn` | 0.9776 | 0.0108 | **0.850** | 69 |

Cirebonese, same generator, for contrast: 0.218 → 0.805.

Both metrics are already at ceiling before any clause is added, and the per-word
breakdown says why: the five *andap* markers appear **8 times across 100 base
documents**, and the Indonesian markers 16 times, 14 of them the single word *tahun*.
There is no denominator, so there is nothing for a clause to move.

**The honest claim is narrow.** These specific markers are absent. That is *not* the
same as "the Balinese output is in the alus register" — the word-pair metric is
degenerate here and cannot carry the stronger claim. §10b is what settles the quality
question, and it disagrees sharply.

Two usable side results. The **`noidn` clause is harmful**: pass rate 0.940 → 0.850
(two-proportion p=0.038). Forbidding Indonesian outright pushes output off the
LID + s_lexicon gate. Do not ship it. The **`alus` clause is free**: pass 0.940 → 0.960
(p=0.52, n.s.), output 72 → 80 words, *tahun* leaks 14 → 8. Harmless, not load-bearing.

**The transferable lesson: a mined error taxonomy is generator-specific and expires.**
The annotation sheets were produced by a different, weaker model (gpt-4o-nano). Its
39.1% Balinese carry-over describes *that* generator. gpt-oss-120b does not make those
mistakes. For Cirebonese the taxonomy *did* still transfer — the 0.218 baseline
confirmed the disease was live. So a taxonomy must be re-validated against the current
generator before a fix is designed for it, and this probe is the cheap way to do that.

### 10b. The Balinese synthetic corpus is 52.9% acceptable, and the production filter cannot see it

phase49 applied the phase39-certified judge (κ 0.4588 vs a human ceiling of 0.4742) to
1,255 documents of `gen_ban_A_filtered_v1`, $0.140.

**52.9% acceptable, 95% CI [50.1, 55.7]** — 591 BAD / 605 OK / 59 GOOD.

This corpus had already passed the production G2 gate at a 96.7% pass rate. So the gate
admits a corpus that is 47% unusable, and §10a's word-level markers all looked clean on
it. The judge is the only instrument that sees this.

Held-out AUC for predicting the judge's verdict from free features:

| feature | \|AUC\| |
|---|---|
| n_words | 0.621 |
| s_lexicon | 0.549 |
| completion_tokens | 0.547 |
| idn_rate | 0.543 |
| everything else | ≤ 0.531 |
| **all 8, multivariate** | **0.629** |

**s_lexicon — the quantity the production filter thresholds on — is at 0.549, and its
fitted coefficient points the wrong way** (+0.198 toward BAD; BAD documents average
s_lexicon 0.560 against acceptable documents' 0.538). This reproduces #25's sign
inversion on a 1,255-document sample against a validated judge rather than 300 human
labels, and it is the strongest evidence yet that the gate is not merely weak but
anti-correlated on Balinese.

**The proxy "works" for the wrong reason.** Top vs bottom proxy quartile separates
68.1% vs 38.3% acceptable (+29.8pp) — but length alone gives +25.9pp (z=6.48), so
~87% of the separation is document length. Stratifying #73 this way would build a
high-quality arm of long documents and a low-quality arm of short ones, confounding
quality with document form, which §8i/§8j already showed is a live axis.

**So #73 should not use a proxy.** Judging the whole 11,970-document corpus costs
~$1.33 at the measured rate, and the entire Balinese synthetic pool (48,902 passed
documents, 3.12M words) costs ~$5.40. At that price the right move is to label
everything and stratify on the judge directly, length-matched.

### 10c. Few-shot does not calibrate the judge — it is a severity knob, and #25 closes negative

phase50 gave the judge nine annotator-rated worked examples per language and re-scored
both gold sets, $0.172. Paired on the items *both* arms scored:

| lang | arm | n | judge acc | human acc | κ | BAD recall | false alarms |
|---|---|---|---|---|---|---|---|
| cirebonese | zero | 217 | 0.585 | 1.000 | 0.047 | — | 90 |
| cirebonese | few | 217 | 0.558 | 1.000 | 0.064 | — | 96 |
| balinese | zero | 203 | 0.655 | 0.700 | **0.521** | 0.705 | 27 |
| balinese | few | 203 | 0.488 | 0.700 | 0.493 | 0.902 | 49 |

The examples moved the judge **away** from the humans in both languages —
0.585 → 0.558 against a human 1.000, and 0.655 → 0.488 against a human 0.700 — and the
Balinese flips are entirely one-directional: **34 acceptable→BAD, 0 BAD→acceptable**
(McNemar χ²=32.0). Showing the judge texts that annotators *accepted* made it harsher.
It is not learning a bar from the examples; it is just becoming more severe.

This also disarms the run's own trap. Balinese BAD recall rose 0.705 → 0.902, which
looks like the intervention working — but false alarms rose 27 → 49 and κ **fell**
0.521 → 0.493. Recall rises for free on any judge that grows stricter, so κ is the
discrimination metric and recall alone would have scored a no-machine as a success.

**#25 closes as a negative: there is no validated Cirebonese instrument, and we should
stop paying to look for one.** Threshold refitting was already dead (Spearman 0.037 on
the ordering); few-shot is now dead too, and the shared one-directional shift says the
failure is not in the shot selection. The Cirebonese gold set contains **zero** consensus
BAD items — 263 OK + 37 GOOD — so there is no negative class to calibrate a bar against.
Fixing this needs new annotation with genuinely bad Cirebonese in it, not more prompting.

**Bonus: the zero-shot Balinese judge re-validated on held-out items.** Paired κ 0.521
against a 0.474 human ceiling, and acceptable 0.655 against the humans' 0.700 — it
under-calls acceptable by ~4.5pp. Applying that correction to §10b puts the Balinese
corpus at ~53–57% acceptable.

**Instrument defect found and fixed.** 162 requests were lost to gemini-3.7-flash
`model_limit_rpm` 429s, and the loss was **arm-asymmetric** — 66 dropped from the
Cirebonese few-shot arm against 8 from its zero-shot arm, because the few-shot prompt is
~3× longer and hits the limiter harder. The unpaired comparison that attrition produced
said Balinese κ *rose* 0.466 → 0.492; the paired comparison says it *fell* 0.521 → 0.493.
phase50 now retries 429s with backoff, reports drops per arm, and reads its verdict off
the paired table only. Any judge run that compares arms must pair on common items.

---

## 11. The quality stack, 2026-08-28: three probes, and none of the instruments survives

phase55 (free), phase56/56b ($0.142) and phase54 (4 GPU runs) were run together
because each one answers what the previous one leaves open. Read in order they say:
the Cirebonese lexicon is inverted and that is a real, fixable bug; enforcing correct
vocabulary nevertheless does not change the language; and the one quality instrument
that IS human-calibrated does not predict training value either.

### 11a. `s_lexicon` prefers Javanese over Cirebonese — the gate is inverted, not weak

phase55 scored every entry of both target lexicons by smoothed document-frequency
ratio against the real target corpus and the real contaminant corpus.

| language | contaminant | entries | target-only | shared | contaminant-only | unattested |
|---|---|---:|---:|---:|---:|---:|
| Cirebonese | Javanese | 15,622 | 2,058 | 3,468 | **28** | 10,068 |
| Balinese | Indonesian | 19,979 | 738 | 9,989 | 295 | 8,957 |

Twenty-eight contaminated Cirebonese entries sounds trivial. It is not, because they
are the highest-frequency closed class in the contaminant: `ing, saka, kanthi,
sampeyan, amarga, menyang, saiki, babagan, banjur, marang, kowe, dheweke`. phase53's
four spot-checked words are all confirmed — `menyang` 0 Cirebonese documents against
1,645 Javanese, `babagan` 0/1,296, `menehi` 0/775, `maneh` 1/814.

**The consequence is a sign, and the sign is the finding:**

| | real target | real contaminant | verdict |
|---|---:|---:|---|
| `s_lexicon`, Cirebonese | 0.4015 | **0.4527** | **INVERTED** — prefers Javanese |
| `s_lexicon`, Balinese | 0.5022 | 0.1650 | correct — prefers Balinese |

A gate that scores the contaminant *higher* than the target does not merely fail to
help: **raising its threshold makes the corpus more Javanese, not less.** Every
Cirebonese filtering decision in this programme was taken with that gate, including
the `sun_Latn` admission that tripled corpus yield. This is the mechanism behind
§8's jav_lean 0.9964, and it is a bug with a fix — remove or reweight the 28 entries.

**Balinese is a different problem, and the falsification test says so.** Recomputing
`s_lexicon` over only the target-only entries, on the 23,880 judge-labelled documents
of phase51's strata:

| lexicon used | acceptable mean | BAD mean | AUC |
|---|---:|---:|---:|
| full | 0.5456 | 0.5729 | **0.4147** |
| target-only (cleaned) | 0.3136 | 0.3223 | **0.4728** |
| target-only + shared | 0.4852 | 0.5119 | 0.4203 |

Cleaning closes about two thirds of the distance to 0.5 and **still does not
un-invert it**. So Indonesian contamination is not why `s_lexicon` is anti-correlated
with Balinese quality. The Balinese lexicon discriminates *language* correctly and
carries no information about *quality*. Two different failures that happened to
produce the same-looking symptom, now separated.

### 11b. Enforcing the right words does not produce the right language

phase56 put a mandatory block of 36 genuine Cirebonese closed-class forms into every
prompt — `teng, isun, niku, mboten, mawon, maning, sinten, lamun, siweg` — sourced
from phase55's target-only entries, screened against real Indonesian, curated to the
closed class. Two design rules kept the metric honest: **the prompt never names a
Javanese word**, so the Javanese half of `jav_lean` is entirely held out, and every
injected word is deleted from the Cirebonese half before scoring (34 of 118 were).

| arm | n | jav hits | cbn hits | **jav_lean** | pass | s_lexicon | block words used |
|---|---:|---:|---:|---:|---:|---:|---:|
| *anchor: real Cirebonese* | 1,246 | 98 | 34,498 | *0.0028* | — | — | — |
| base | 276 | 322 | 131 | **0.7108** | 0.935 | 0.4167 | 0.30 |
| block | 254 | 254 | 137 | **0.6496** | 0.891 | 0.5327 | **11.07** |
| *anchor: real Javanese* | 2,000 | 4,324 | 428 | *0.9099* | — | — | — |

**The instruction was followed thoroughly — 0.30 to 11.07 injected words per
document, a 37× increase — and the language did not move.** Paired on donor: 38
donors more Cirebonese, 35 more Javanese, 49 tied; mean Δ jav_lean −0.011. That is a
coin flip.

The base row is itself worth recording: **at 0.7108 against a real-Cirebonese anchor
of 0.0028, the production generator writes Javanese**, confirming §8's corpus-level
finding at the generation step on a fresh sample.

*Correction, and the reason this section exists in this form.* A first run at n=100
scored 0.7065 → 0.5455, and three sampled documents read convincingly Cirebonese
(`Isun nginget… mundhun teng lomba… Jare sira, tim niku diadegna teng taun 1976`
against base's `Kimia laktosa iku… sing… karo gula liyane, nanging`). That looked
like a working intervention. It did not replicate at n=300. The eyeball evidence was
real — the *words* do change — but word substitution is not language identity, and
the pilot's margin was noise.

*Two instrument notes.* The original metric was phase53's 23-vs-23 vocabulary, which
recorded **zero** Cirebonese hits in every arm including base, pinning `jav_lean` at
1.0000 and reporting "no change" whatever the generator did. It was built to separate
large corpora, where rare literary forms have room to appear; on 100 documents of ~62
words it is degenerate. Publishing that null would have been wrong. And the rebuilt
vocabulary needed the same Indonesian screen phase55 needed — without it the
Cirebonese side filled with `yang, dengan, pada, dari, dalam, tidak` and the
real-Javanese anchor fell to 0.848, because the metric had become an Indonesian-ness
score. **Any df-ratio vocabulary built from the Cirebonese corpus needs three
languages, not two.**

*The `block_shot` arm is not interpretable.* Adding two real Cirebonese passages as
style exemplars collapsed output — 85% of replies under `MIN_CHARS` at
`max_tokens=700`, and still 76% at 1,400, so it is not the §8g reasoning-truncation
defect. Something about the exemplars suppresses generation. Not diagnosed.

### 11c. The judge's label does not predict training value either (#73 closes)

phase51's two strata differ in judged quality and in nothing else measurable — 11,940
documents each, 769,145 vs 768,331 words, median 65 words both, identical arm mix,
matched inside 20 length-decile × arm cells. Both were tiled 8× to a common budget
and trained at 33.5M params, identical in seed, steps and real component.

| cell | recipe | tokens | **OOD** | in-dist | grammar |
|---|---|---:|---:|---:|---:|
| hi_real4x | real ×4 + HIGH | 60.4M | **316.49** | — | 0.9695 |
| lo_real4x | real ×4 + LOW | 60.5M | **319.73** | — | 0.9745 |
| hi_only | HIGH alone | 10.1M | 5047.71 | 9215.7 | 0.8020 |
| lo_only | LOW alone | 10.2M | 4432.64 | 8825.6 | 0.7905 |

**In the setting a filtering decision is actually made for, there is no separation.**
3.24 ppl between a corpus the judge called acceptable and one it called BAD, against
a seed noise floor of 3.13–7.82 on this metric. Grammar splits the other way by
0.005. Nothing here distinguishes the strata.

The synthetic-only pair moves 615 ppl toward LOW, which clears a CV-scaled floor of
190 — but **grammar points the opposite way** (HIGH 0.8020 vs LOW 0.7905), and both
models are degenerate at 4,400–5,000 OOD against real ×4's 328.9 at the same size.
Two metrics disagreeing at n=1 on models this far outside the working range is not a
result in either direction, and the verdict function now refuses to call it.

**What this closes.** The judge reaches 96.8% of the human ceiling at *agreeing with
annotators about which documents look bad* (κ 0.4588 vs 0.4742). It does not follow
that those documents train worse, and the direct test says they do not. Set beside
§10b (free features are a length detector, multivariate AUC 0.629), §10c (few-shot is
a severity knob), §4a (perplexity filtering loses in both directions) and §11a
(`s_lexicon` inverted on one language, uninformative on the other), the position is
now unambiguous:

> **No quality instrument in this programme has been shown to select synthetic data
> that trains better models.** Five have been tested and five have failed. Filtering
> should be treated as unvalidated overhead until one passes this test, and the test
> is cheap — two matched training runs.

*Caveats, load-bearing.* n=1 per cell; seeds 43/44 would tighten the null but a
follow-up on a 3-ppl gap is a poor use of the GPU. Tiling 8× costs both arms heavily
and could in principle compress a real difference — but it compresses both identically,
and phase30's ladder says repetition damage grows with *repetition*, not with corpus
quality. And this is Balinese, where §11a shows the *lexicon* is sound; the judge has
never been calibratable on Cirebonese at all (§10c).
