# Arm A post-mortem: why gap-latent guidance failed, and what would fix it

Status: diagnosis complete; two proposed fixes queued as experiments.
Date: 2026-08-16. Language: Balinese (`ban`).

---

## 1. What Arm A was, and what it actually did

Arm A selected in-context exemplars for synthetic generation by targeting **gap
latents**: directions in a sparse autoencoder over LaBSE embeddings that
Indonesian activates and Balinese does not. The premise was that these mark
knowledge the high-resource neighbour has and the low-resource target lacks, so
generating text that covers them should fill the gap.

It did exactly what it claimed, intrinsically, and still lost:

| | Arm A | Arm B (random exemplars) |
|---|---|---|
| gap-latent coverage | **0.490** fired | 0.240 fired |
| downstream PPL, clean `ban_clean_v6_val`, 5 seeds | **33.090** ±0.201 | **32.130** ±0.040 |
| bits per byte | 1.2401 | 1.2296 |

Coverage went up 2.04×, replicated on two independent generators. Downstream
went **down**, Cohen's *d* = 6.61, ranges non-overlapping. Decontaminating the
eval widened the gap rather than closing it. Arm B is also 5× more seed-stable.

That is a dissociation: the mechanism works and the objective is wrong.

---

## 2. The obvious explanation is wrong

The natural hypothesis — the one I tested first, and the one that matches the
intuition that "the latents are limited to what the high-resource data provides"
— is that the SAE dictionary simply cannot represent Balinese. It is trained on
pooled embeddings, and the pool is overwhelmingly Indonesian:

```python
# priority13_full_scale_gap_discovery.py:176
X = np.concatenate([e_neighbor_d, e_ban_d, e_cbn_d], axis=0)
```

| | rows | share of SAE training set |
|---|---:|---:|
| Indonesian (neighbour) | 2,784,231 | **90.86%** |
| Balinese | 265,215 | 8.66% |
| Cirebonese | 14,803 | 0.48% |

A dictionary shaped 91% by Indonesian ought to starve Balinese of atoms. **It
does not.** Measured over 120,000 stratified rows per language (`phase03a`):

| | atoms ever firing | % of 6,144 dictionary | atoms holding 90% of mass |
|---|---:|---:|---:|
| Indonesian | 1,517 | 24.69% | 676 |
| Balinese | 1,515 | 24.66% | **502** |
| Cirebonese | 1,471 | 23.94% | 483 |

Balinese uses just as much of the dictionary as Indonesian, and concentrates its
mass in *fewer* atoms. Capacity is not the problem. This hypothesis is refuted,
and it is worth stating plainly because it is the one everyone reaches for.

---

## 3. The actual defect: the gap was defined in the wrong direction

A gap latent is selected by `r_f = balinese_mass / indonesian_mass < 0.1`. That
picks atoms which are maximally *un*-Balinese by construction. The question is
how much of anything those atoms carry. They carry almost nothing:

| | count | share of Indonesian mass | share of **Balinese** mass |
|---|---:|---:|---:|
| forward gap (Arm A's targets) | 151 | 2.44% | **0.13%** |
| reverse gap (Balinese owns, Indonesian lacks) | 97 | 0.41% | **13.70%** |

The 151 latents Arm A steered toward account for **0.13% of Balinese activation
mass**, and only 2.4% even in the source language. They sit at the 76th
percentile of active atoms ranked by Indonesian mass — a peripheral sliver of
*both* languages, not the core of either.

So Arm A spent its entire generation budget optimising coverage of nearly-empty
semantic space. Raising coverage of that space 2× is easy, which is why the
intrinsic metric moved; it also makes the corpus less representative of anything
a Balinese speaker writes, which is why the downstream number moved the other
way. The dissociation is not mysterious once the mass is measured.

**The symmetric set is 105× larger in the target language.** If gap steering is
retried at all, the reverse gap — what Balinese has that Indonesian lacks — is
the set to aim at. Its top exemplars are exactly the culturally-specific content
the programme wants:

> `merupa bebaosan ngenenin indik pedarma suakan` (religious offering)
> `Tetujon iraga mabanyu pinaruh wantah nyuciang raga turin nyupat sekancan letehe.` (ritual purification)

---

## 4. …but the corpus underneath it is contaminated

Reading more reverse-gap exemplars stops that plan cold:

> latent 746: `set in a ring ringPaymaster ringPAmasto ringPaymaster`
> latent 2592: `concave ring cz ring women heart ring set fashion jewelry princess ring…`

The "Balinese" corpus gap discovery ran on is partly English e-commerce spam.
Audited over 60,000 chunks (`phase03d`):

| label | share | share of *classifiable* |
|---|---:|---:|
| Balinese | 39.03% | 76.8% |
| unknown (mostly short chunks) | 50.38% | — |
| **English** | **6.88%** | **17.6%** |
| Indonesian | 2.69% | 5.7% |

**Entry vector, confirmed:** `ring` is a high-frequency Balinese preposition
("in/at"). 45.5% of chunks contain it, and **22.88% of those are English
jewellery listings**. Of every chunk carrying English retail vocabulary, 98.9%
also contains `ring`. A filter keying on Balinese function words admitted English
SEO text wholesale through a single homograph.

This is not cosmetic. Contamination inside the *target* side **manufactures**
gap latents: to the `r_f` test, a cluster of English spam is a direction Balinese
fires and Indonesian does not — a perfect reverse-gap latent made of junk. Eight
of the 97 reverse-gap latents are predominantly English. Discounting them:

| reverse gap | latents | share of Balinese mass |
|---|---:|---:|
| as measured | 97 | 13.70% |
| **contamination removed** | **35** | **6.07%** |

6.07% is still **47× the forward gap's 0.13%**, so the redirect remains the right
call — but it must run on cleaned text, and the headline 13.7% should never be
quoted.

### Scope: this is a gap-artifact problem, not a programme-wide one

The corpora we actually train and evaluate on are clean. Same audit:

| corpus | English | jewellery docs | `ring` docs |
|---|---:|---:|---:|
| gap-discovery corpus (pre-v6) | **6.88%** | ~10% | 45.5% |
| `ban_clean_v6_train` | **0.44%** | 0.23% | 57.1% |
| `ban_clean_v6_val` | **0.30%** | 0.06% | 62.2% |

~16× less English. `priority13` simply ran before the v6 rebuild, so the SAE,
the 151-latent index and the exemplar pools inherit contamination that the
mixing curve, the Arm A/B training runs and every eval do not. Nothing in
phase02o / phase02v / phase02t needs revisiting on this account.

Worth noting that `ring` appears in **57% of clean v6 Balinese documents** —
it is genuinely ubiquitous vocabulary. That is exactly why a filter keying on it
leaked: the signal is real, it just is not exclusive.

---

## 5. Issue 1 — the source distribution is not the target distribution

This is the deeper problem and it is not specific to Arm A.

Arm C is translation: Indonesian source → Balinese output. However faithful the
translation, the corpus can only ever be *about what the Indonesian source was
about*. If Indonesian text and real Balinese text discuss different things, no
translation quality closes that gap. Arm A has the same defect one level up: its
targets are defined against the Indonesian side, so the content it steers toward
is Indonesian-shaped by construction.

The measurement is unusually clean here because **LaBSE is cross-lingual** — a
Balinese sentence and an Indonesian sentence with the same meaning land in the
same neighbourhood. So embedding the Indonesian source and real Balinese into
one space and asking how separable they are isolates a *content* gap from a
*language* gap. ### Measured, and the answer is about as stark as it can be

`phase03b`, 3,000 documents per corpus, 5-fold cross-validated logistic
regression on LaBSE embeddings. ROC-AUC 0.5 = indistinguishable from real
Balinese, 1.0 = trivially separable:

| corpus | ROC-AUC vs real Balinese | shuffled-label null |
|---|---:|---:|
| **Arm C's Indonesian source** | **1.0000** ±0.0000 | 0.5093 |
| **Arm C Balinese output** | **0.9999** ±0.0000 | 0.5149 |
| Arm A | 0.8498 ±0.0052 | 0.5024 |
| Arm B | 0.8148 ±0.0155 | 0.4940 |

The Indonesian source is **perfectly separable** from real Balinese in a
cross-lingual space — so this is a *content* gap, not a language gap. And
translating it moved the corpus from **1.0000 to 0.9999**. Arm C inherited the
source's content distribution essentially untouched; the translation step did
not close the gap at all, because closing it was never something translation
could do.

Diversity tells the same story, and shows the collapse is inherited:

| corpus | effective rank /768 | mean pairwise cos. distance | centroid distance to real |
|---|---:|---:|---:|
| real Balinese | 131.3 | **0.8523** | — |
| Arm C output | 118.5 | **0.5382** | 0.3321 |
| Arm C source (Indonesian) | 118.4 | **0.5018** | 0.3826 |
| Arm A | 126.4 | 0.8276 | 0.1367 |
| Arm B | 147.3 | 0.8490 | 0.0822 |

Arm C documents are far more similar to each other (0.538) than real Balinese
documents are (0.852) — and the source is equally collapsed (0.502). Arms A and
B, whose exemplars come from Balinese text, sit right next to real on both
measures; Arm B is actually *more* diverse than real by effective rank.

Lexically, Arm C shows the classic translationese fingerprint:

| corpus | type-token ratio | mean words/doc | OOV tokens vs real | Indonesian-source leak |
|---|---:|---:|---:|---:|
| real Balinese | 0.1896 | 51.5 | — | — |
| **Arm C** | **0.0532** | 159.3 | 26.8% | **12.87%** |
| Arm A | 0.1639 | 40.3 | 21.0% | 3.81% |
| Arm B | 0.1877 | 38.4 | 22.0% | 4.19% |

(real Balinese is 0 on the last two columns by construction — the vocabulary is
defined from it — so the comparison that matters is Arm C against Arms A/B.)
Arm C's lexical diversity is **3.6× lower** than real, and it leaks Indonesian
vocabulary absent from real Balinese at **~3× the rate** of the other arms.

And the structural tell: the Balinese/Indonesian **length ratio per pair** is
median 0.937, p10 0.751, p90 0.998 — tightly packed just under 1.0. The output
tracks its source clause for clause.

**Reading.** Arm A and Arm B are close to real Balinese and reasonably diverse;
their problem is the targeting objective (§3). Arm C is a different and larger
problem: it is a faithful translation of the wrong distribution. No filter on
Arm C output can fix that, because the defect is in what the source is *about*,
and every candidate fix below that operates on Arm C — perplexity filtering,
round-trip consistency — filters within a distribution that is already wrong.
Only changing what gets generated, or starting from real Balinese text, addresses
it.

Relevant prior work:

- **Doddapaneni et al., "Pretraining Language Models Using Translationese"
  (EMNLP 2024, [2403.13638](https://arxiv.org/abs/2403.13638))** — the closest
  match to our setting. Translationese carries source-language structure and
  degrades pretraining; their fix is a *filter*, not a better generator.
- **Zhu et al., "How to Synthesize Text Data without Model Collapse?"
  ([2412.14689](https://arxiv.org/abs/2412.14689))** — synthetic corpora suffer
  "coverage narrowing": generated text piles into the lower quartile of the human
  perplexity range and misses the long tail. Also identifies *non-iterative*
  collapse — mixing fresh synthetic with human data degrades performance without
  any recursive retraining.
- **Gerstgrasser et al. ([2404.01413](https://arxiv.org/abs/2404.01413))** —
  accumulate, do not replace: test error is bounded when synthetic is added
  alongside real, unbounded when it substitutes. Consistent with our curve, where
  pure synthetic never works at any scale (937M tokens → PPL 1985.9) but mixtures
  do.
- **Chen et al. ([2410.15226](https://arxiv.org/abs/2410.15226))** — synthetic
  data diversity, measured with an LLM cluster-agent metric, correlates with
  downstream performance; more unique topics and richer prompt templates help,
  and over-generating per topic hurts.

---

## 6. Issue 2 — nothing in the pipeline enforces linguistic quality

There is no grammar, naturalness, or fluency check anywhere in Arm A, B, or C.
Generation is accepted as produced. The literature's standard answer is a
model-based filter, and we are unusually well placed to apply it because we
already have the right model.

**The filter model already exists.** `phase02o`'s `real_only` checkpoint is 33.5M
parameters trained from scratch on 13.0M tokens of real Balinese and nothing
else — it has never seen a synthetic token. That is precisely Doddapaneni et
al.'s TinyLM (they used 28M and 85M parameter variants on clean monolingual
data).

`phase03c` therefore holds everything at the programme's best configuration
(real ×4 + a 300M-token synthetic budget) and changes only *which* 300M tokens
are selected out of the 937M-token Arm C corpus:

| arm | selection rule | real PPL |
|---|---|---|
| `mix_300M_real4x` | random | **40.02** (measured) |
| `mix300_real4x_pplbest` | lowest real-LM perplexity | queued |
| `mix300_real4x_pplworst` | highest real-LM perplexity | queued |

The worst-tail arm is the point of the design. A two-point comparison can be
explained away by any incidental property of the kept subset; a three-point
**ordering** — worst < random < best — is what a real quality axis looks like.
If it does not appear, real-LM perplexity is not measuring quality here and the
filter should be abandoned rather than tuned.

**The two papers make opposite predictions**, which is why this is worth running:

- Doddapaneni et al. predict **best > random**: the defect is unnaturalness, and
  low real-LM perplexity selects against exactly that.
- Zhu et al. predict **best ≤ random**: if Arm C is already coverage-narrowed,
  keeping its lowest-perplexity tail narrows it further, trading diversity for
  typicality at a loss.

`phase03c` also scores real Balinese with the same model and reports both
perplexity distributions, so coverage narrowing is measured rather than assumed
in either direction, and reports lexical diversity plus val 8-gram overlap for
each selection so a perplexity win bought with a diversity crash is visible.

---

## 7. Proposed fixes, ranked

**1. Real-LM perplexity filtering** — queued as `phase03c`. Cheapest, strongest
literature support, directly targets issue 2, and the three-point ordering makes
it falsifiable. No new generation required.

**2. Clean the corpus, then re-run gap discovery** — screen the `ring` homograph
and English retail vocabulary, add per-segment language scoring (already open as
task #35). Required before any reverse-gap work, and it retroactively improves
every SAE-derived artifact.

**3. Redirect gap steering to the reverse gap** — target the 35 clean latents
Balinese owns (6.07% of its mass) instead of the 151 it does not (0.13%). Only
worth doing after fix 2, since 8 of 97 reverse-gap latents are contamination
artifacts. This flips Arm A's sign rather than tuning it.

**4. ToEdit-style semi-synthetic expansion** — a proposed fourth arm, not yet
queued. Instead of generating or translating, *edit* real Balinese: use an LM to
resample only very-high-confidence tokens (p ≥ 0.99), leaving the rest intact.
The output starts inside the real distribution rather than trying to reach it,
which addresses issue 1 at its root. Zhu et al. prove the test error stays
bounded and report consistent if modest gains (OLMo-1B from-scratch 32.75 →
33.11; continual pretraining 36.63 → 40.89). This is especially attractive
given our strongest result to date is that **repeating real data 4× is the
dominant lever** — ToEdit is that same lever with variation instead of verbatim
repetition.

**5. Round-trip consistency filtering** — for Arm C specifically, back-translate
the Balinese output to Indonesian and keep pairs whose round trip stays close to
the source (chrF++). Established in low-resource NMT. Cheaper to justify than a
new generator, but it filters *translation fidelity*, which is not the failure
mode we have evidence for — the failure is content distribution, and a faithful
translation of the wrong content still misses. Lowest priority of the five.

---

## 8. What this means for the programme

Arm A is a settled negative and should be written up as a dissociation, not
retried as specified. The honest framing is stronger than a null result: an
intrinsic metric can move 2× in the intended direction while the downstream
objective moves the other way, because the metric was defined over 0.13% of the
target language's semantic mass. That is a cautionary result about
latent-coverage objectives generally, and it contradicts FAC / "Less is Enough"
([2602.10388](https://arxiv.org/abs/2602.10388)) — whose activation-threshold
rejection rule was, when tested here, the worst of four rules: 5.71× cost with
union gap coverage collapsing from 53 to 36 of 151.

Meanwhile the programme's centre of gravity has moved twice in two days, and the
second move is the one that matters.

`phase02o` looked like a mixing result: real data upweighted 4× inside a
synthetic-heavy mixture reached PPL 40.0, against 189.6 for real alone and
1985.9 for synthetic alone. `phase02v`'s first run — the control `phase02o`
never ran — takes that apart:

| run | tokens | synthetic | real PPL | bpb |
|---|---:|---|---:|---:|
| real_only (×1) | 13.0M | none | 189.64 | 1.7007 |
| **real_only_4x** | **51.3M** | **none** | **37.70** | **1.1769** |
| mix_300M_real4x | 359M | 302M | 40.02 | 1.1962 |

**Repeating the real corpus four times, with no synthetic data at all, beats the
best mixture — on 7× less compute.** The gain phase02o attributed to mixing was
the real-data repetition inside it. Adding 302M synthetic tokens on top made
the result slightly worse.

Both numbers are single seeds and the 37.70/40.02 difference is 6%, plausibly
inside seed noise; replicates are running. But 189.6 → 37.7 from repetition
alone is a 5× effect, far outside any noise band, so the repetition finding is
not in doubt even if the sign of the synthetic contribution is.

### Why repetition helps this much, and why that strengthens the negative result

A 5× gain from four epochs is not what Muennighoff et al. describe — their
result is that repeating real data is roughly *as good as* fresh data up to ~4
epochs, not five times better than one. The resolution is that the ×1 baseline
was never a fair baseline. Tokens per parameter, against a Chinchilla-optimal
~20:

| run | tokens | tokens/param | PPL |
|---|---:|---:|---:|
| real_only (×1) | 13.0M | **0.39** | 189.6 |
| real_only_4x | 51.3M | 1.53 | 37.7 |
| mix_100M | 114M | 3.40 | 86.4 |
| mix_300M_real4x | 359M | 10.72 | 40.0 |
| real_only_28x *(queued)* | 365M | 10.9 | — |

`real_only` at 0.39 tokens/param is roughly **50× under-trained**. Its 189.6 does
not measure "what real Balinese data can do"; it measures what 0.39 tokens/param
can do. So a good part of phase02o's apparent mixing gain was simply more tokens
beating fewer tokens, and a good part of the repetition gain is fixing a starved
run rather than any special property of repeating.

The consequence for the synthetic arms is the uncomfortable one. A 33.5M-parameter
model wants ~670M tokens; we have 13.0M real. That is a large amount of unused
capacity, and it is precisely the regime where adding synthetic tokens *should*
pay — there is nothing for the extra data to crowd out. Synthetic data was given
the most favourable possible setting and still failed to beat repeating the same
13M real tokens four times.

It also means almost every point on this curve is under-trained, `real_only_28x`
included at 10.9 tokens/param. The comparison it makes is still the right one —
it is matched to `mix_300M_real4x`'s 10.72 — but neither is near convergence, and
the write-up should say so rather than imply these are converged models.

**The one exception is the decisive one.** `synth_full` is the only run in the
programme *above* Chinchilla-optimal, at 27.97 tokens/param on 937M synthetic
tokens. It is not starved of data in any sense. It scores **PPL 1985.9**.

| run | tokens/param | vs Chinchilla | PPL |
|---|---:|---|---:|
| **synth_full** | **27.97** | **above optimal** | **1985.9** |
| real_only_4x | 1.53 | 13× under-trained | **37.2** |

A fully-trained model on pure synthetic text is **53× worse** than a 13×
under-trained model on the same 13M real tokens seen four times. Token count does
not order these runs; data composition does. That disposes of the "we just need
more synthetic data" reading at any scale — the defect is distributional, and
§5's AUC of 0.9999 says exactly which distribution it is.

### Two budgets that must be kept apart

That reframes every arm in this document. The question was "which synthetic
generation strategy best supplements real data"; the evidence now says the
honest prior question is **whether synthetic data supplements it at all**. Two
distinct budgets separate:

- **fixed data** — you have 13.0M real tokens and want the best model. Repeat
  them. Synthetic is not currently earning its place.
- **fixed compute** — you have ~359M tokens of training budget. Muennighoff et
  al. put the end of useful real-data repetition near 4 epochs, so 28 epochs of
  real should degrade badly and synthetic could still win the extra budget.
  `real_only_28x` (365M tokens, compute-matched to `mix_300M_real4x`) is queued
  and decides this.

### Correction: perplexity was the wrong headline (2026-08-16, phase06)

The claim immediately above was drafted from perplexity alone and does not
survive contact with a generation audit. Measured across the repeat curve:

| repeats | PPL | grammar (minimal pairs) | verbatim 10-gram | distinct-2 |
|---:|---:|---:|---:|---:|
| human held-out | — | — | 0.5536 | 0.769 |
| ×1 | 189.6 | 0.9350 | 0.0675 | 0.654 |
| **×4** | 37.7 | **0.9735** | 0.0929 | 0.792 |
| ×8 | 20.2 | 0.9705 | 0.0973 | 0.830 |
| ×16 | **17.3** | 0.9720 | — | — |
| mix_300M_real4x | 40.0 | 0.9605 | **0.0000** | **0.844** |

Three corrections follow.

1. **Repetition is not memorising.** Verbatim 10-gram overlap plateaus near 0.09,
   five times *below* the 0.5536 rate at which held-out human Balinese overlaps
   the same corpus, and generation diversity rises monotonically with repeats,
   passing human text by ×8. The models produce novel word sequences.

2. **But repetition past ×4 buys nothing real.** Perplexity improves 2.2× from
   ×4 to ×16 while grammatical competence peaks at ×4 (0.9735) and stays flat
   (0.9705, 0.9720). Muennighoff et al.'s ~4-epoch boundary is exactly where
   they place it — it is simply invisible in perplexity, which keeps rewarding
   tighter corpus fit. The train/eval gap widening 0.22 → 0.68 over the same
   range describes the same thing.

3. **Synthetic data has a real advantage that perplexity punishes.**
   `mix_300M_real4x` generates Balinese about social media, flooding and water
   quality — with *zero* 10-gram overlap with the real corpus and the highest
   diversity measured — while the real-only models recite Wikisource catalogue
   entries. §5 showed Arm C sits in a different content distribution from real
   Balinese; in generation that same fact reads as topical breadth the real
   corpus cannot supply. Against an in-distribution val split, breadth is
   penalised. Against the programme's stated objective — plausible text on any
   topic — it is the point.

So the defensible claim is narrower still, and split in two: *repeating a small
real corpus up to about four epochs is worth more than anything we generated;
beyond four epochs it buys perplexity and nothing else; and whether synthetic
data helps cannot be settled on this evaluation, because the evaluation rewards
staying inside the corpus.*

### That last clause turned out to be the whole story (phase10, 2026-08-16)

The evaluation was replaced and the conclusion inverted. Scoring every
checkpoint on the 400 NusaX test items — verified by phase08c to have zero
overlap with our train or val splits, so unseen by construction rather than by
filtering:

| checkpoint | **OOD ppl** | in-dist ppl | ratio |
|---|---:|---:|---:|
| **mix_300M_real4x** | **269.2** | 39.8 | 7.1 |
| real_only_4x | 328.9 | 37.4 | 8.9 |
| mix_100M | 367.5 | 79.0 | 4.7 |
| mix_300M | 411.6 | 99.3 | 4.2 |
| real_only_8x | 427.5 | 20.8 | 20.6 |
| real_only_2x | 518.7 | 84.3 | 6.2 |
| real_only ×1 | 812.4 | 180.1 | 4.5 |
| synth_full | 1291.3 | 1836.0 | 0.7 |
| real_only_16x | 1371.5 | **18.7** | **73.4** |
| real_only_28x | 5242.5 | 25.4 | **206.5** |

**Real + synthetic is the best recipe.** `mix_300M_real4x` beats pure repetition
at every repeat count on text the models never saw, and generalises better
besides (7.1 vs 8.9). The synthetic corpus this document spends its length
criticising is, at the level of the mixture, doing real work.

**And repetition past ×4 is severe memorisation.** `real_only_16x` has the best
in-distribution perplexity in the entire programme (18.7) and is nearly the
worst model on unseen Balinese (1371.5) — a 73× generalisation gap. `×28`
reaches 206×. None of this is visible in-distribution, where the same two
checkpoints look like the best models available.

With three seeds on each contender the dissociation is exact: in-distribution
real_only_4x wins 37.39 ±0.60 against 39.82 ±0.23; out-of-distribution the
mixture wins 269.2 against 328.9. The same two recipes swap rank on the choice
of evaluation.

**What this means for the arms.** Arm A's failure (§3) stands — targeting 0.13%
of Balinese activation mass was the wrong objective regardless of eval. But the
programme-level verdict on synthetic data is reversed: it was never that
generation is worthless, it was that we were measuring corpus fit and calling it
Balinese. §5's finding that Arm C occupies a different content distribution
(AUC 0.9999) reads differently now too — that distance is not purely a defect,
it is also the topical breadth the real corpus cannot supply, and out of
distribution it pays.

### Fluency, judged blind by three judges (phase09)

The caveat above — that nothing had judged fluency — is now closed. 362 passages
were graded blind by `google/gemini-3.7-flash`, `openai/gpt-5.6-luna-pro` and
Claude, with real held-out Balinese in the same unlabelled pool as a ceiling.
Every judge first passed a control gate separating real Balinese from
word-scrambled Balinese, and they agree on ranking at Spearman 0.71–0.81.
Total cost $0.4417.

| model | gemini | luna-pro | claude | **pooled** |
|---|---:|---:|---:|---:|
| **human Balinese** | 4.70 | 3.75 | 4.33 | **4.21** |
| **real ×4** | 2.75 | 2.64 | 3.14 | **2.73** |
| real ×8 | 2.27 | 2.44 | 3.33 | 2.46 |
| mix_300M_real4x | 2.33 | 2.29 | 3.20 | 2.37 |
| real ×2 | 2.18 | 2.33 | 2.80 | 2.29 |
| mix_100M | 2.16 | 2.16 | 2.83 | 2.20 |
| real ×1 | 1.89 | 1.98 | 2.44 | 1.99 |

Judges disagree on absolute calibration (Gemini scores human Balinese a point
higher than luna-pro does), which is why rank correlation rather than mean
agreement is the statistic that licenses pooling.

**This makes the perplexity indictment complete.** The optimum sits at ×4 on
*both* quality metrics — minimal-pair grammar (0.9735) and blind fluency (2.73)
— while perplexity keeps improving to ×16 (17.31). Perplexity is the outlier,
and it is the metric the programme had been led by.

**And every model is roughly 1.5 points below human Balinese.** At 33.5M
parameters nothing here writes text a native reader would accept, whatever the
perplexity says. Repetition also beats the mixtures on fluency (2.73 vs 2.37),
so the negative result on synthetic data is not a perplexity artifact at this
size.

One limitation to carry: all three judges under-penalise Indonesian substitution
(real minus Indonesian-swapped is only 0.31–1.03 points), so Indonesian leakage
is systematically under-detected — which matters, because Arm C leaks Indonesian
vocabulary at 12.87%.

The remaining caveat stands: every number is at 33.5M parameters, a size
inherited from the scaling curve and never revisited. At the ~175M scale
intended for a shipped model, 13M real tokens cannot be repeated far enough to
suffice, which is precisely where synthetic data should become necessary
(task #45).
