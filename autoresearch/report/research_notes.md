# Synthetic Data for Low-Resource Language Modelling: What We Measured, and What the Measurement Hid

**Working research notes — Balinese (`ban`), with Cirebonese (`cbn`) pending.**
Status: results below are complete unless marked *in progress*. Last updated 2026-08-18.

---

## Abstract

We ask whether synthetic text can substitute for the missing corpus of a
low-resource language. Training 33.5M–182.2M parameter models from scratch on
Balinese, we find that the answer depends almost entirely on how it is measured,
and that the standard in-domain held-out split gives the wrong answer.

On a held-out split of the same corpus used for training, repeating 13.0M real
tokens sixteen times produces the best model in the study (perplexity 18.7) and
synthetic data appears worthless. On 400 items of an external benchmark verified
unseen, that same checkpoint is close to the worst model we trained
(perplexity 1371.5, a 73× generalisation gap), and a mixture of real and
synthetic data is the best (269.2). The two evaluations rank the same recipes in
opposite orders, with three seeds on each.

Scaling makes the divergence structural rather than incidental. Increasing model
size 5.4× leaves out-of-distribution perplexity for the repetition-only recipe
flat (328.9 → 332.9) while nearly halving its in-domain perplexity (37.4 → 20.7);
every additional parameter is absorbed by fitting the corpus. The same increase
improves the real-plus-synthetic mixture (269.2 → 238.1 at 125.6M). **Synthetic
data is what allows a larger model to help at all**, and its benefit is bounded
by synthetic token supply rather than by parameters.

We also report a negative result with a measured mechanism: sparse-autoencoder
coverage-gap guidance raises its own intrinsic metric 2.04× while targeting
latents that carry 0.13% of the target language's activation mass.

---

## 1. Setting

Balinese has roughly 13.0M tokens of usable real text after cleaning
(`ban_clean_v6`, 145,427 documents from Wikisource/WikiPustaka, BASAbali, HPLT,
GlotCC and curated sources). Cirebonese has 987,223 tokens — 14× less. Both sit
beside Indonesian, a high-resource neighbour with shared Austronesian ancestry.

Models are trained **from scratch** throughout, deliberately: a base checkpoint's
prior knowledge would confound the data effect we are trying to isolate.
Architecture is Llama-style with SwiGLU and tied embeddings, 16k vocabulary,
sequence length 512, cosine schedule over each run's own length.

Three generation strategies were compared:

| arm | method |
|---|---|
| **A** | in-context exemplars chosen by SAE coverage-gap latents |
| **B** | randomly sampled Indonesian exemplars (control) |
| **C** | bilingual-lexicon-in-context translation, Indonesian → Balinese |

Arm C is the only one produced at scale (937M tokens); A and B are ~1.9M each.

---

## 2. The evaluation problem

`ban_clean_v6_val` is a random sample of the **same pooled sources** as training,
drawn after deduplication. It is a legitimate held-out split — no document
overlap — but it measures corpus fit, not language competence. The corpus is
also unusually formulaic: held-out human Balinese shares **55.4%** of its
10-grams with the training split, so boilerplate alone scores well.

We therefore built an out-of-distribution evaluation from **NusaX**
(Winata et al., ACL 2023), an expert-authored benchmark covering Balinese. Before
using it we measured contamination per split:

| NusaX split | unique items | in our train | in our val |
|---|---:|---:|---:|
| sentiment / MT train | 500 | 372 (74.4%) | 17 |
| sentiment / MT valid | 100 | **0** | 0 |
| sentiment / MT test | 400 | **0** | 0 |

Contamination is confined to the *train* split — human-written Balinese entering
a language-modelling corpus, which is unobjectionable. **Test and valid are
clean**, so all 400 test items are unseen by construction rather than by
filtering, and their absolute perplexities are interpretable.

---

## 3. Main results

### 3.1 The two evaluations disagree, systematically

| checkpoint | in-domain ppl | **OOD ppl** | ratio |
|---|---:|---:|---:|
| real ×16 | **18.7** | 1371.5 | **73×** |
| real ×28 | 25.4 | 5242.5 | **206×** |
| real ×8 | 20.8 | 427.5 | 20.6× |
| real ×4 | 37.4 | 328.9 | 8.9× |
| **real ×4 + synthetic (302M)** | 39.8 | **269.2** | **7.1×** |
| real ×1 + synthetic (346M) | 115.6 | 424.1 | 4.1× |
| real ×1 | 180.1 | 812.4 | 4.5× |
| synthetic only (937M) | 1836.0 | 1291.3 | 0.7× |

With three seeds per side, in-domain evaluation prefers repetition (37.39 ±0.60
vs 39.82 ±0.23); out-of-distribution prefers the mixture by 59.7. **The same two
recipes swap rank on the choice of evaluation.**

Repetition is beneficial to about **four epochs** and harmful well before the
in-domain metric notices. Minimal-pair grammar peaks at ×4 (0.9735) and blind
fluency peaks at ×4 (2.73/5); in-domain perplexity keeps improving to ×16.

The failure is **distributional overfitting, not recitation**. Verbatim 10-gram
overlap with training *falls* for the worst-generalising checkpoints (×16: 0.044,
×28: 0.045, against ×4: 0.093) and all sit far below the 0.554 rate at which real
held-out Balinese overlaps the same corpus. The models emit novel word sequences;
they have simply made unseen text improbable.

### 3.2 Synthetic data is what makes scale usable

Out-of-distribution perplexity, two recipes × three sizes:

| params | real ×4 | real ×4 + synthetic | gap |
|---:|---:|---:|---:|
| 33.5M | 328.9 | **269.2** | 59.7 |
| 125.6M | 335.4 | **238.1** | **97.3** |
| 182.2M | 332.9 | **253.7** | 79.2 |

Repetition-only is **flat across a 5.4× parameter increase** while its in-domain
perplexity nearly halves (37.4 → 20.7). The mixture improves to 125.6M and falls
back at 182.2M, an interior optimum consistent with 359M tokens supporting about
125M parameters. The binding constraint is **synthetic token supply, not
parameters**. Grammar improves monotonically with both size and mixing, reaching
0.980.

### 3.3 Quality, judged rather than inferred

Three blind judges (`gemini-3.7-flash`, `gpt-5.6-luna-pro`, and an LLM assistant),
each required to separate real Balinese from word-scrambled Balinese before their
ratings were counted, agreeing at Spearman 0.71–0.81:

| | pooled fluency /5 |
|---|---:|
| human Balinese | **4.21** |
| real ×4 | 2.73 |
| real ×8 | 2.46 |
| real ×4 + synthetic | 2.37 |
| real ×1 | 1.99 |

Every model sits ~1.5 points below human text. All three judges under-penalise
Indonesian substitution (0.31–1.03 points), so Indonesian leakage is
systematically under-detected — relevant because Arm C leaks Indonesian
vocabulary at 12.87%.

### 3.4 Why coverage-gap guidance failed

Arm A raises its own intrinsic metric 2.04× over the random-exemplar control and
loses downstream. The mechanism is a mass problem:

| latent set | count | share of Indonesian mass | share of **Balinese** mass |
|---|---:|---:|---:|
| forward gap (Arm A's targets) | 151 | 2.44% | **0.13%** |
| reverse gap (Balinese owns) | 97 | 0.41% | 13.70% |

The targeted latents carry **0.13% of Balinese activation mass** — a peripheral
sliver of both languages. The gap was defined in the wrong direction. Notably the
SAE dictionary is *not* capacity-starved for Balinese despite 90.86% of its
training rows being Indonesian: both languages activate ~1,515 of 6,144 atoms.

**The downstream verdict, however, reversed on re-evaluation.** Out of
distribution Arm A beats Arm B (341.54 ±7.82 vs 348.23 ±3.13, Cohen's *d* =
1.12, five seeds each) while losing in-distribution (33.09 vs 32.13, *d* =
6.61). The effects are asymmetric, so this is a dissociation rather than a clean
reversal, and it measures continued pretraining on a base checkpoint rather than
the arms as complements to real data. Both claims stand together: the objective
was badly chosen, *and* it was judged on the wrong metric.

### 3.5 Arm C inherits its source's distribution

Arm C's Indonesian source is separable from real Balinese at **ROC-AUC 1.0000**
in cross-lingual LaBSE space; translation moved it only to 0.9999. Type-token
ratio is 3.6× lower than real, Indonesian vocabulary leakage 12.87%, and the
per-pair Balinese/Indonesian length ratio is pinned at median 0.937 —
clause-for-clause tracking, the structural signature of translationese.

That distance is not purely a defect. Out of distribution the mixtures win, and
the mechanism appears to be exactly this: topical breadth (social media,
flooding, water quality) that the Wikisource-heavy real corpus cannot supply.

---

## 4. Work in progress

| experiment | question | status |
|---|---|---|
| `phase03c` | Does selecting synthetic by real-LM perplexity help or hurt? | **complete — neither; both directions lose to random** |
| `phase11` | Does the Arm A verdict survive an OOD evaluation? | **complete — it reverses** |
| `phase12` | Scale Arm A from 1.9M to a usable corpus | **complete — 62.1M training tokens, $20.6** |
| `phase52` | At **matched budget**, is Arm A a better complement than Arm C? | **complete — they tie** |
| `mixfull4x` | Is the ceiling token supply? 977M tokens at 125.6M params | running (~16h) |

**At matched budget the two arms are indistinguishable.** Both trained at 125.6M
parameters on real ×4 plus their own synthetic data, matched in *training* tokens:

| recipe | synth | in-dist | OOD | grammar |
|---|---:|---:|---:|---:|
| real ×4 | 0 | 22.67 | 335.44 | 0.9750 |
| real ×4 + **Arm A** | 62.10M | **18.21** | 282.38 | **0.9785** |
| real ×4 + **Arm C** | 62.57M | 18.41 | **280.94** | 0.9760 |

The 1.44 ppl OOD gap is not a result: Arm C's 0.76% token surplus predicts ~0.12
of it, and the five-seed Arm A/B replication put the standard deviation of this
metric at 3.13–7.82. At n=1 per cell, 1.44 is inside noise, as are Arm A's
nominal wins on in-distribution perplexity and grammar. Both runs took 7,112
optimisation steps, so step count explains nothing either.

What *is* established: **both arms improve out-of-distribution perplexity over
real-only by ~53 ppl**, and coverage-gap guidance reaches translation-pipeline
quality while operating under two handicaps — 60 of 131 latents, and documents a
fifth the length. A new generation method **matches** a mature translation
pipeline at matched budget; it does not beat it. Separating the two would need
seeds, which at ~2h per run is ~12h for three seeds per arm.

**Perplexity filtering fails in both directions** (`phase03c`). Selecting the
300M synthetic tokens by perplexity under a real-Balinese LM gives OOD 276.1
(lowest-perplexity) and 276.2 (highest-perplexity) against **269.2 for random
selection**. The 0.07 gap between the two extremes of a 1.54M-document corpus is
the finding: the filter ranks nothing that matters, and both selections are
simply less diverse than a random draw. The diagnostic says why — 0% of the
synthetic corpus falls below real's p25, 98.2% sits above real's p75, and its
NLL standard deviation is **0.111×** real's (0.18 vs 1.77). The corpus is
uniformly improbable and tightly concentrated, so no quality gradient exists
inside it to filter on. This inverts Zhu et al., who report synthetic text
piling into the *low* perplexity quartile.

**Arm A is now at scale, with a caveat that constrains the comparison.** The
62.1M-token corpus is clean (0 exact duplicates in 514,389 docs, 100% language-ID
Balinese) but draws on only **60 of 131 available gap latents**: the exemplar
pool is stored grouped by latent, and generation walked it in order, so an 83%
prefix consumed whole latent blocks rather than sampling across them. Fixed for
future runs with a fixed-seed permutation; the existing corpus predates the fix.
If Arm A underperforms, narrow latent coverage is an alternative explanation to
gap-guidance being unhelpful, and the two are not separable without regenerating.

The third follows from a distributional observation that inverts the received
view of the arms:

| corpus | AUC vs real | diversity | centroid distance |
|---|---:|---:|---:|
| real | — | 0.8523 | 0 |
| Arm B | 0.8148 | 0.8490 | 0.082 |
| **Arm A** | 0.8498 | 0.8276 | 0.137 |
| **Arm C** | 0.9999 | 0.5382 | 0.332 |

Arm A is 54% more diverse than Arm C and 2.4× closer to real, yet the mixture
that won out-of-distribution used Arm C — because Arm C is the only arm produced
at scale. Prior work on data mixing allocates weight toward diversity over
quality and recommends mixing multiple generators, so Arm A being useful despite
lower judged quality is the expected outcome rather than a long shot.

---

## 5. Limitations

1. **The second language is running, not finished.** Cirebonese now has an OOD
   evaluation (§7) and a baseline, but the synthetic cells are still training, so
   every cross-language claim here rests on Balinese alone.
2. **The OOD set is small and short.** 400 items averaging ~26 words, where the
   training corpus is document-length. It probes the short end of the objective
   and nothing longer.
3. **The matched-budget arm comparison carries three confounds**, all disclosed:
   - Arms A and C differ in generator, prompt, *and* source selection at once, so
     a win belongs to the pipeline, not to gap-latent guidance specifically. Arm B
     was the control isolating this and is excluded at this scale (9.9M tokens).
   - Arm A covers 60 of 131 gap latents (§4), biased toward the most populous.
   - At matched tokens Arm A supplies **5× as many documents at 1/5 the length**
     (120.7 vs 602.0 tokens/doc). The budget is matched in tokens but not in
     document structure: at `seq_len` 512, Arm A's documents pack roughly four to
     a sequence while Arm C's span sequences, so any difference in long-range
     coherence is ambiguous between the arm and the packing geometry.
4. **Judges are not native speakers.** Two frontier models and an assistant, all
   validated against scrambled-text controls but all under-sensitive to
   Indonesian substitution. No native-speaker evaluation has been run.
5. **Single seed for most size-sweep cells.** Only `real_only`, `real_only_4x`
   and `mix_300M_real4x` have three seeds; the 125.6M and 182.2M cells are n=1.
6. **The 182.2M dip is unreplicated.** The interior optimum at 125.6M rests on
   one run per cell.
7. **Models remain far below human text** (2.73 vs 4.21 fluency). None of these
   is a usable Balinese generator yet.

---

## 5a. Cirebonese: the harder case, now measurable

Cirebonese is the language this programme exists for — **987,223 real tokens**,
13.7× less than Balinese. Two things had to be solved before it could be run at
all, and both turned out to be findings rather than plumbing.

**An out-of-distribution evaluation had to be built, because none exists.**
NusaX has no `cbn` and a Hugging Face Hub search returns no public Cirebonese
benchmark of any kind. `phase20_build_cbn_eval.py` constructs one by
decontamination — keep only documents with zero 10-gram overlap against
training — giving `dataset/eval/cbn_ood_clean`: **673 documents, 166,759
tokens**, 12.7× larger in tokens than the Balinese NusaX set.

The obvious candidate could not be used. `cbn_expanded_v4_val`, the standard
validation split, is **76.02%** contaminated: 353 of its 399 documents share
10-grams with training. Using it would have reproduced precisely the in-domain
mistake documented in §2, on the language where the temptation is strongest
because data is scarcest. The usable pool was `cbn_valid_hq_1000`, a different
source mix (653 tok/doc against training's 282), contributing 627 clean
documents.

*Caveat carried into every Cirebonese number:* documents are selected ON
DISSIMILARITY to training, so the set ranks checkpoints but its absolute
perplexities are not comparable to the Balinese figures.

**The baseline shows the scale of the problem:**

| checkpoint (33.5M) | training tokens | OOD | in-dist |
|---|---:|---:|---:|
| Cirebonese real ×4 | 3.7M | **2095.47** | 557.62 |
| Balinese real ×4 | 52M | 328.9 | 37.4 |

**Synthetic data is worth roughly six times more here than on Balinese.** At
33.5M parameters, adding 100M Arm C tokens to the real corpus moves
out-of-distribution perplexity from 2095.47 to **284.80** — a 7.4× reduction,
and 5.2× against the best real-only configuration. The identical intervention on
Balinese, where 13.7× more real text exists, buys 1.22× (328.9 → 269.2).

| recipe (33.5M) | train tokens | real share | in-dist | OOD | OOD/in-dist |
|---|---:|---:|---:|---:|---:|
| real ×4 | 3.7M | 100% | 557.62 | 2095.47 | 3.8 |
| real ×16 | 14.1M | 100% | 47.17 | 1484.05 | 31.5 |
| real ×4 + Arm C 100M | 101.5M | 3.7% | 86.51 | **284.80** | **3.3** |

Two things are worth drawing out. First, the mixture is not trading in-domain
fit for out-of-domain fit — it improves on real ×4 along *both* axes at once,
and its generalisation ratio of 3.3 is the lowest of any model trained in this
study. Second, the winning model is **96.3% synthetic**: 3,507 real documents
repeated four times against 154,736 generated ones. A model trained almost
entirely on machine-translated text generalises five times better than one
trained on every real Cirebonese token available. At this end of the resource
curve, "train on the real corpus" is not the strong baseline it is usually
assumed to be.

This is the first direct measurement of the premise the programme was built on —
that the value of synthetic data scales inversely with real-data availability —
and the effect is large enough that it should be measured on a third language
before it is trusted as a trend rather than two points.

**Parameters only pay when there is data to spend them on.** Repeating the grid
at 125.6M parameters (out-of-distribution perplexity):

| recipe | 33.5M | 125.6M | effect of 3.75× params |
|---|---:|---:|---|
| real ×4 | 2095.47 | 1938.45 | −7.5% |
| real ×16 | 1484.05 | 3081.05 | **+108%** |
| real ×4 + Arm C 100M | 284.80 | **232.87** | **−18.2%** |

Scaling on the real corpus returns 7.5% at four epochs and *doubles* OOD
perplexity at sixteen; scaling on the mixture returns 18.2%, the only reliably
positive return in the grid. This is the §3.2 Balinese result reproduced under
harsher scarcity, and it sharpens the claim: synthetic data is not merely a
perplexity improvement, it is the precondition for model scale to help at all.
The best Cirebonese model in this study is `gpt2/mixC_100M` at OOD 232.87 —
8.3× better than the same architecture trained on real data alone, and 13.2×
better than the real-only configuration that looks best in-distribution.

Taken with the repetition grid below, the summary is that repetition and
parameters are not substitutes for tokens. Both improve the in-distribution
number and worsen the model. Only genuinely new text moved the two together.

**A real high-resource neighbour beats the synthetic corpus.** Substituting all
of `jav_clean_v3` for the synthetic tokens, at 33.5M parameters:

| auxiliary data | train tokens | Cirebonese share | in-dist | OOD |
|---|---:|---:|---:|---:|
| none (real ×4) | 3.7M | 100% | 557.62 | 2095.47 |
| Arm C synthetic, 100M | 101.5M | 3.7% | 86.51 | 284.80 |
| real Javanese, all of it | 47.7M | 7.8% | **74.39** | **267.58** |

The ordering holds at 125.6M, where the Javanese mixture produces the best model
in the study — OOD **218.22** against 232.87 for the synthetic mixture and
1938.45 for real data alone.

Real Javanese wins on both axes, at both model sizes, using 2.1× fewer tokens.
This is the strongest baseline the synthetic arms have faced and they do not
clear it. As practical guidance the implication is direct: where a high-resource
neighbour exists, exhaust it before generating anything.

The result does not refute the programme, for a reason worth stating precisely
rather than defensively. The arms are restricted to target-language data in
order to *separate* the language effect from multilingual transfer (§1); mixJav
is transfer, and 92% of its tokens are Javanese, so it is in large part a
Javanese model that scores well on Cirebonese. Read as engineering the
comparison is fair and synthetic loses; read as science the two answer different
questions. Nothing tested here combines them, and real-neighbour-plus-synthetic
is the obvious untested cell.

**The corpus needed a post-hoc filter, and building it produced a finding of its
own.** Reading the generated text showed two defects the generation-time LID
check cannot see, since that check only asks whether the top label is in the
Javanese–Sundanese family. First, **76.4% of sun-labelled documents carry no
Javanese function words at all** — they are Sundanese, not Cirebonese. Second,
sun-labelled text has a median out-of-vocabulary rate of 0.256 against real
Javanese-family text, where held-out real Cirebonese sits at 0.125: a quarter of
its content words do not occur in real text of the family.

Both rules are lexical, so they need no language ID and apply identically to
Arm A and Arm C — necessary, because a matched-budget comparison in which only
one arm is filtered trades quality for tokens rather than holding both fixed.
The marker lists were derived from the corpus by document-frequency ratio rather
than written by hand, and the procedure recovered the correct function words
unprompted (`lan, uga, nanging, kuwi, padha` against `nu, jeung, ku, dina,
éta`), which is the reason to trust them. The filter keeps 73.8% of documents,
giving Arm A a budget of 88,889,226 tokens.

The methodological point generalises beyond this corpus: for a language with no
ISO code, **the language-ID label is not a quality signal, it is a family
membership test**, and the distance between "in the family" and "is the target
language" is where most of the corpus quality lives.

What no lexical rule reaches is semantic garbling in text whose words all exist
— `gula tengah` for "Jawa Tengah", `Kaler Sumatera` for "Sumatera Utara". This
was initially written up here as affecting the median document, which the
control refuted: generated jav-labelled text has a *lower* OOV rate than real
Cirebonese, and the surviving claim concerns only the sun-labelled half.
Quantifying the garbling rate requires a native speaker or a fluency model.

*This row is pending a validity check that could caveat the whole section.* If a
model that is 92% Javanese reaches 218.22 on `cbn_ood_clean`, it is reasonable
to ask whether that evaluation separates Cirebonese from Javanese at all. A
Javanese-only run containing zero Cirebonese documents is queued against the
same eval; a score near 267 would mean the eval measures the Javanese family
rather than Cirebonese, and every §5a figure would need re-reading in that
light.

**The repetition limit is set by capacity, not by the corpus.** Data-constrained
scaling work (Muennighoff et al., 2023) reports that repeated epochs stay
roughly as valuable as fresh tokens up to about four, after which returns decay.
On Cirebonese the four-cell grid over `{33.5M, 125.6M} × {×4, ×16}` — the same
883K-token corpus throughout — shows the sign of that effect depending on model
size:

| params | epochs | tok/param | in-dist | OOD | OOD/in-dist |
|---|---:|---:|---:|---:|---:|
| 33.5M | ×4 | 0.11 | 557.62 | 2095.47 | 3.8 |
| 33.5M | ×16 | 0.42 | 47.17 | **1484.05** | 31.5 |
| 125.6M | ×4 | 0.03 | 484.20 | 1938.45 | 4.0 |
| 125.6M | ×16 | 0.11 | **11.87** | 3081.05 | **259.6** |

Sixteen epochs *improve* out-of-distribution perplexity by 29% at 33.5M and
*degrade* it by 59% at 125.6M, on byte-identical data. The useful statement is
therefore not "four epochs" but a tokens-per-parameter ratio: at 0.42 the extra
passes still buy generalisable structure, at 0.11 they buy memorisation.

The grid also gives the clearest instance of the §2 measurement failure in this
study. At matched tokens, quadrupling parameters improves in-distribution
perplexity fourfold (47.17 → 11.87) while doubling OOD perplexity (1484 →
3081). Ranked in-distribution, the 125.6M ×16 run is the best of the four by a
wide margin; ranked out-of-distribution it is the worst. A practitioner holding
out a split of their own scarce corpus — the natural thing to do when no
benchmark exists — would select exactly the wrong checkpoint.

**The generator cannot reliably stay in the target language.** Balinese
generation passed the quality filter at 99.4%; Cirebonese passes at ~67%. The
rejected documents are not low-quality Cirebonese — they are a different
language, dominated by **Sundanese at 76% of all rejections**, which alone
consumes about a third of every request. This has no analogue in the Balinese
run and is a real limit on using a general-purpose LLM this far down the
resource curve.

**Gap-latent guidance beats translation on Cirebonese, where on Balinese it only
tied.** At 33.5M parameters, on budgets matched to 187 tokens out of 88.9
million:

| recipe (33.5M) | synth tokens | in-dist | OOD |
|---|---:|---:|---:|
| real ×4 | 0 | 557.62 | 2095.47 |
| + Arm C, exactly matched | 88,889,039 | 84.80 | 293.47 |
| + Arm C, +9.4% over budget | 101.6M | 87.65 | 288.04 |
| + real Javanese | 47.7M real | 74.39 | 267.58 |
| + Arm A, exactly matched | 88,889,226 | **69.77** | **250.31** |

Arm A wins by 43.2 perplexity out of distribution and by 14.75 in distribution.
The three Arm C builds form a monotone dose-response in token count — 293.47,
288.04, 284.80 at 88.9M, 101.6M and 101.5M respectively — so Arm C improves with
more data and still does not approach Arm A when given 14% more of it. The
Balinese
version of this comparison was a tie — 18.21 against 18.41, on a metric whose
five-seed standard deviation is 3.13–7.82. The difference between the two
languages is 13.7× in real-data availability, which makes this the first direct
evidence that **coverage-gap guidance earns its keep specifically under
scarcity**: where enough real text exists to make translation adequate, the
mechanism is redundant; where it does not, the mechanism separates.

The number survives the obvious objections. The over-budget Arm C build lands
within 3.2 ppl of the independently constructed `mixC_100M` at comparable token
counts, so two separate corpus builds agree. The post-hoc filter cannot be the
explanation, since it removed 30 of 160,000 Arm C documents against 26% of Arm
A's — it repaired a defect specific to free generation rather than advantaging
it. What remains open is replication: one seed per arm, one model size, with the
125.6M pair still training and the Balinese arms known to converge there.

**Sundanese was subsequently admitted, and that decision tripled the corpus.**
Cirebon sits on the Javanese–Sundanese border and Cirebonese draws on both, so a
`sun_Latn` prediction can be correct rather than a failure — a judgement made by
a native speaker and supported by the LID-independent lexicon signal
(sun-labelled median `s_lexicon` 0.333 against 0.444 for accepted jav-labelled
output, both far above the 0.15 floor). With the threshold change, the keep rate
went 67% → 93.2%, or roughly 40M → 120M target-tokens at the same $40 spend.
The corpus tripled from filter decisions alone, with no change to the generator,
which is worth stating plainly: for a language with no ISO code, *how the
language is defined at filter time* moves the data budget more than any
generation-side optimisation available here. It is also the study's largest
unverified assumption — the filter can no longer separate Cirebonese with
Sundanese features from plain Sundanese drift, and native-speaker spot-checking
is outstanding.

**A LID threshold had to be reconsidered, and the reasoning generalises.**
Cirebonese has no ISO code, so GlotLID can only reach it through a *proxy* label
(Javanese). A confidence bar tuned for true Javanese therefore penalises exactly
the target language. Measured over 800 generated documents: accepted text sits at
median jav-probability **0.999** — near-certain *standard* Javanese — while the
rejected jav-labelled band sits at **0.36–0.68**, which is what
Javanese-family-but-not-Javanese should look like. The accepted band may be the
*less* Cirebonese half. The threshold was lowered 0.7 → 0.5; because
`evaluate_text` checks label and probability independently, this admits only
already-jav-labelled text and leaves Sundanese rejected at any threshold.

---

## 6. Next steps

**Immediate.** Finish `phase03c` and `phase11`; run the matched-budget arm
comparison (§4).

**The most informative remaining experiment** is `mix_full`: 920M synthetic
tokens against the current 302M, at 125.6M parameters. §3.2 argues the ceiling
is token supply; this tests it directly. If more synthetic tokens push the 182.2M
point below 238.1, the recipe scales and the flagship should be larger.

**Cirebonese** needs, in order: an OOD evaluation, then a comparison of
*Javanese as real auxiliary data* against synthetic Cirebonese. Javanese is
typologically close and human-written; it has been used here only to fit a
tokenizer, never as training data. Given 987K real tokens, auxiliary data is the
entire problem rather than a refinement.

**Flagship.** Real ×4 + synthetic at ~125.6M parameters, evaluated
out-of-distribution, with generation quality reported alongside.

---

## 7. Claims retracted during this study

Kept visible because the corrections are part of the result.

| claim | status |
|---|---|
| "Repetition beats synthetic" | **Retracted.** True in-domain, false out-of-distribution |
| "Repetition past ×4 buys nothing" | **Retracted, then restored.** An underpowered single-judge pilot suggested otherwise; full data put the peak back at ×4 |
| "Arm A is a settled negative" | **Under re-test** — decided in-domain only |
| "NusaX contamination needs disclosure" | **Retracted.** Train split only; test is clean |
| "Synthetic data is worthless at any scale" | **Retracted.** It is what makes scale usable |

---

## References

- Winata et al. (2023), *NusaX*, ACL. [arXiv:2205.15960](https://arxiv.org/abs/2205.15960)
- Muennighoff et al. (2023), *Scaling Data-Constrained Language Models*.
- Doddapaneni et al. (2024), *Pretraining Language Models Using Translationese*, EMNLP. [arXiv:2403.13638](https://arxiv.org/abs/2403.13638)
- Zhu et al. (2024), *How to Synthesize Text Data without Model Collapse?* [arXiv:2412.14689](https://arxiv.org/abs/2412.14689)
- Gerstgrasser et al. (2024), *Is Model Collapse Inevitable?* [arXiv:2404.01413](https://arxiv.org/abs/2404.01413)
- Chen et al. (2024), *On the Diversity of Synthetic Data*. [arXiv:2410.15226](https://arxiv.org/abs/2410.15226)
- *Demystifying Synthetic Data in LLM Pre-training*. [arXiv:2510.01631](https://arxiv.org/abs/2510.01631)
