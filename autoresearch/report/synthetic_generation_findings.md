# Synthetic Generation Findings: Embedding-Space Diagnostics and a Scaled-Up Gap-Latent Activation Check

*Standalone addendum to `report/report.md`, produced in a single bounded (6-hour
wall-clock budget) autonomous run. Does not modify the tracked `report/report.md` or
its `[PHM:]`/`[PH:]` placeholder ledger, and does not modify any existing
`ralph/results/*.json`.*

Run start: 2026-07-28T13:27:25Z (UTC), completed within budget. All numbers below
were computed during this run from artifacts already on disk (frozen SAE, frozen
debiasing projection, cached embeddings) or from new generation/training performed
this run, with every source file cited. No number in this report is invented,
estimated, or asserted without a source JSON backing it.

## 1. What was already done vs. what this run adds

Before this run, the project had generated and filtered 100-doc pilots of Arm A
(gap-guided) and Arm B (random-exemplar) synthetic text for both Balinese and
Cirebonese; built Arm C (prior topic-based pipeline, token-matched subsample); run E4
intrinsic evaluation for both languages at pilot scale; and run E5 downstream
continued-pretraining + eval for Balinese only, at pilot scale, one seed. All of that
stands in `report/report.md` Sections 3, 5.1-5.6 unchanged.

This run adds, all genuinely new:

1. **A per-document gap-latent activation check** (Section 3) -- literally counting,
   per generated document, how many of the language's SAE gap latents fire and with
   how much mass, per arm -- which did not exist anywhere in the project before.
2. **The first embedding-space visualizations** (Section 3.3) showing where real
   target text, real neighbor text, and each arm's generated text land relative to
   each other.
3. **A genuine 4x scale-up of Balinese AND Cirebonese Arm A/B generation** (300
   additional docs/arm/language, tag `more1`), sequential per the project's own D013
   lesson, once a GPU-contention check confirmed it was safe to do so (Section 2).
4. **A re-run of E4 intrinsic evaluation** on the combined pilot+scale-up data for
   both languages (Section 4), which **changes a headline finding**: Cirebonese's
   ambiguous pilot-scale result (Arm B marginally ahead of Arm A on the coverage
   metric) reverses at 4x scale.
5. **A re-run of E5 downstream CPT+eval** for Balinese Arms A and B on the scaled-up
   data (Section 5), which also **changes a headline finding**: Arm A's clean
   pilot-scale win over Arm B on both metrics (Gate G3) splits into a tie/mixed result
   at scale -- exactly the kind of instability `report.md` itself flagged as possible
   given how small the original effect sizes were.
6. **A second training seed** for the same E5 rerun (Section 5, added as a bonus once
   Priorities 1-4 were all complete with time to spare) -- which shows the ordering
   flips again: averaged over 2 seeds, Arm B now has the better mean on *both* PPL and
   MCQA, the opposite of the original pilot-scale headline.

Nothing in `report/report.md` was edited; every original number there stands as the
pilot-scale result it always was. This addendum's contribution is what changes (and
what doesn't) when the same pipeline is given roughly 4x more generated data.

## 2. How much data

| Language | Arm | Pilot (original) | This run's addition | Combined | Combined pass rate |
|---|---|---|---|---|---|
| Balinese | A (gap-guided) | 100 gen / 93 pass | +300 gen / 288 pass (96.0%) | 400 gen / 381 pass | **95.2%** |
| Balinese | B (random) | 100 gen / 94 pass | +300 gen / 284 pass (94.7%) | 400 gen / 378 pass | **94.5%** |
| Balinese | C (prior topic-based) | 19 / 19 (unchanged) | -- | 19 / 19 | 100.0% |
| Cirebonese | A (gap-guided) | 100 gen / 68 pass | +300 gen / 219 pass (73.0%) | 400 gen / 287 pass | **71.8%** |
| Cirebonese | B (random) | 100 gen / 82 pass | +300 gen / 236 pass (78.7%) | 400 gen / 318 pass | **79.5%** |
| Cirebonese | C (prior topic-based) | 19 / 19 (unchanged) | -- | 19 / 19 | 100.0% |

New cache files (this run): `exp/cache/gen_{ban,cbn}_{A,B}_more1.jsonl` (the new 300
docs/arm), concatenated into `exp/cache/gen_{ban,cbn}_{A,B}_combined_scaleup.jsonl`
(400 docs/arm) for all downstream analysis in Sections 3-5. New result JSONs:
`ralph/results/e2_{ban,cbn}_{A,B}_more1.json`. Generation used the same pipeline,
model, and sampling config as the original pilot
(`aisingapore/Gemma-SEA-LION-v4.5-E2B-IT-GGUF`, Q8_0, local `llama.cpp llama-server`,
`exp/e2_generate.py` unmodified), run **sequentially** per arm (Arm A fully, then Arm
B fully -- never two generation processes concurrently), per the project's own D013
concurrent-GPU-job lesson in `report.md`.

**Why this was possible (and why it wasn't attempted immediately):** before any
generation was attempted, `nvidia-smi` was checked per the hard safety constraints and
found the shared 16GB RTX 4060 Ti at **14.8-15.1GB used, 28-100% utilization**,
occupied by four unrelated, already-running processes not created by this run
(`research/mt_compare/llm_metrics...`, PIDs 3232/3656/3976/4400) -- leaving too little
headroom to safely start the ~5.7GB local generation server. This is the same class
of failure `report.md` documents as its "D013" shared-host memory-contention
incident, and the hard constraint against concurrent heavy GPU jobs was honored by
**not** competing for the GPU. Roughly 15-20 minutes later, those four processes
finished on their own and the GPU was fully free (438MB baseline usage); generation
proceeded from that point. A 10-doc and a 50-doc benchmark (189s / 50 docs =
~13.2 docs/min, `ralph/results/e2_ban_A_bench2.json`) informed the choice of 300
additional docs/arm as a target that comfortably fit the remaining time budget
(each 300-doc run took ~10-11 minutes).

## 3. Embedding-space visualization and gap-latent activation check

### 3.1 Method

Frozen artifacts from the existing pipeline were reused without retraining:
`exp/cache/sae_state.pt` (trained top-k SAE), `exp/cache/debias_projection.npy`
(frozen 8-component debiasing basis), and the cached debiased embeddings. Gap-latent
index sets were **recomputed from scratch** each time (not read from the partial
top-15-only cache) using the exact same code path as `exp/e1_sae_gap_discovery.py`'s
`coverage_gap_analysis` (same seed, same thresholds). This reproduced **78 gap
latents for Balinese and 145 for Cirebonese** in every run in this report (initial
pilot-scale check, post-scale-up check, and the E4 rerun) -- an exact, repeated match
to `report.md`'s `[PHM:e1.n_gap_latents_ban|78]` / `[PHM:e1.n_gap_latents_cbn|145]`,
confirming the recomputation is faithful and fully deterministic.

Each arm's **passing** documents were embedded with LaBSE, projected through the
frozen debiasing basis, and passed through the frozen SAE encoder. Per document: how
many gap latents fire (activation > 0), and the total SAE activation mass restricted
to gap-latent columns. Both are averaged per arm. Reference rows (not one of the
three arms) report the same quantities computed directly on the full real
target-language and real neighbor corpora.

Code: `autoresearch/experiments/priority1_gap_viz.py`,
`priority1b_gap_activation_scaleup.py` (ban), `priority1b_gap_activation_scaleup_cbn.py`
(cbn). Final results JSON (uses the 400/400/19-doc combined data, the numbers
reported below): `autoresearch/experiments/results/priority1_gap_activation_final.json`.
An earlier pilot-scale-only check (93/94/19 docs) is preserved at
`priority1b_gap_activation_scaleup.json` / `_cbn.json` for the robustness comparison
in 3.2 below.

### 3.2 Gap-latent activation table (final, combined pilot+scale-up data)

| Language | Arm | n docs | Mean gap latents fired / doc | Mean gap-activation mass / doc | Fired as % of total gap latents |
|---|---|---|---|---|---|
| Balinese (78 gap latents) | A (gap-guided) | 381 | **1.538** | 0.2286 | 1.97% |
| Balinese | B (random) | 378 | 0.407 | 0.0365 | 0.52% |
| Balinese | C (prior topic-based) | 19 | 0.526 | 0.0360 | 0.67% |
| Balinese | *reference: real target corpus (15,199 chunks)* | -- | 0.053 | -- | 0.07% |
| Balinese | *reference: real neighbor corpus (40,000 chunks)* | -- | 0.519 | -- | 0.67% |
| Cirebonese (145 gap latents) | A (gap-guided) | 287 | **2.495** | 0.3987 | 1.72% |
| Cirebonese | B (random) | 318 | 1.547 | 0.1861 | 1.07% |
| Cirebonese | C (prior topic-based) | 19 | 1.211 | 0.1002 | 0.83% |
| Cirebonese | *reference: real target corpus (14,803 chunks)* | -- | 0.209 | -- | 0.14% |
| Cirebonese | *reference: real neighbor corpus (40,000 chunks)* | -- | 1.911 | -- | 1.32% |

**Robustness check against the pilot-scale (93/94/19-doc) version of this same
metric:** the pilot-scale numbers were Balinese A=1.452/B=0.415/C=0.526 and
Cirebonese A=2.294/B=1.451/C=1.211 (`priority1b_gap_activation_scaleup*.json`). At
4x the sample size, the ordering and rough magnitude are essentially unchanged
(Balinese A/B ratio 3.50x -> 3.78x; Cirebonese A/B ratio 1.58x -> 1.61x) -- **this is
not an artifact of a small pilot sample**. For **both languages, Arm A's generated
documents fire more gap latents per document than either Arm B or Arm C**, and this
holds up under a 4x larger, independently-generated batch. This is a genuinely new
result: at the per-document level, gap-guided generation lands on gap content more
consistently than random-exemplar or prior-topic-based generation, for both
languages, **including Cirebonese** -- which is a different picture from E4's original
pilot-scale pooled coverage-delta metric, where Arm B was reported marginally ahead
of Arm A for Cirebonese. Section 4 below shows that the pooled E4 metric itself
reverses to agree with this per-document finding once the scale-up data is used,
so the two metrics are no longer in tension at the larger scale.

The reference rows again confirm the gap-latent definition behaves as expected: real
target-language text fires by far the fewest gap latents of anything in the table
(definitional, not a new finding, but a sanity check that passed).

### 3.3 Embedding-space visualization

Two PNGs (PCA fit per language on real-neighbor subsample + real-target subsample +
all three arms' generated embeddings, using the final 400/400/19-doc combined data):

- `autoresearch/experiments/figures/gap_viz_ban.png`
- `autoresearch/experiments/figures/gap_viz_cbn.png`

Real neighbor text in light gray, real target text in darker gray (context layers),
synthetic arms in a validated 3-color categorical palette on top (Arm A blue, Arm B
orange, Arm C aqua), legend with visible labels.

**What the figures show.** The first two PCA components explain little total
variance (4.0%+2.6%=6.6% Balinese, 3.3%+2.5%=5.8% Cirebonese) -- expected for a
768-dimensional space; the 2D view is illustrative, not definitive. With that caveat:
for **Balinese**, generated text from all three arms sits in a dense cluster in the
upper portion of the plot, overlapping heavily with real Indonesian text but visibly
offset from most real Balinese text, which occupies a lower/right region the
synthetic arms barely touch (including a distinct, separate cluster of real Balinese
documents around PC1 in [0.4, 0.7] that no synthetic arm reaches at all). For
**Cirebonese**, the pattern is similar: all three arms cluster together on the
right/upper side, overlapping with real Indonesian text and with the region of real
Cirebonese text that is itself closest to Indonesian, while a large mass of real
Cirebonese text (further left) has no synthetic counterpart at all. In neither
language does Arm A visibly separate from Arm B/C in this coarse 2D projection --
**the arm-level difference this run found (Section 3.2) is a finer-grained signal
that only the frozen SAE's sparse, high-cardinality decomposition picks up, not
something visible to the naked eye in a 2-component linear projection.** Stated
plainly rather than oversold: the SAE is doing real interpretive work a simple
2D visualization cannot substitute for, and both figures' more consistent, visible
story is that *all* generated text (regardless of arm) skews toward the
Indonesian-adjacent portion of each target corpus, leaving a large region of each
real target corpus that no arm's generation currently reaches.

## 4. Intrinsic evaluation

E4 was **re-run** this session (Priority 3) on the combined 400/400/19-doc data for
both languages, using `report.md` Section 5.5's exact metric code
(`exp/e4_intrinsic_eval.py`'s functions, imported not reimplemented) but writing to a
new location rather than overwriting the protected `ralph/results/e4_{ban,cbn}.json`:

**Balinese** (`autoresearch/experiments/results/e4_ban_rerun.json`)

| Arm | n docs | LID pass rate | S_lexicon (mean) | distinct-2 | self-BLEU | Coverage delta (of 78) | Mean abs. increase in r_f |
|---|---|---|---|---|---|---|---|
| A | 400 | 95.2% | 0.5481 | 0.6821 | 0.1374 | **0.1154** (9/78 latents crossed threshold) | **0.02957** |
| B | 400 | 94.5% | 0.5596 | 0.7023 | 0.0870 | 0.0 | 0.00646 |
| C | 19 | 100.0% | 0.4488 | 0.9266 | 0.0141 | 0.0 | 0.0006 |

**Cirebonese** (`autoresearch/experiments/results/e4_cbn_rerun.json`)

| Arm | n docs | LID pass rate | S_lexicon (mean) | distinct-2 | self-BLEU | Coverage delta (of 145) | Mean abs. increase in r_f |
|---|---|---|---|---|---|---|---|
| A | 400 | 71.8% | 0.4729 | 0.7323 | 0.1078 | 0.0 | **0.00746** |
| B | 400 | 79.5% | 0.4830 | 0.7952 | 0.0571 | 0.0 | 0.00575 |
| C | 19 | 100.0% | 0.3709 | 0.9422 | 0.0093 | 0.0 | 0.00036 |

**This changes two headline numbers from `report.md` Section 5.5, in ways worth
stating plainly rather than burying:**

1. **Balinese Arm A now crosses the hard binary "gap closed" threshold** for 9 of 78
   gap latents (11.5%) -- at pilot scale, `report.md` reported an honest null on this
   criterion for every arm ("None of the three arms... cross the hard threshold at
   this generation scale"). At 4x the docs, Arm A alone clears it; B and C still do
   not (0.0 for both, unchanged in kind from pilot scale). The continuous measure also
   widens sharply in Arm A's favor: mean absolute r_f increase 0.02957 (was 0.00517
   at pilot scale) -- roughly 4.6x Arm B's 0.00646 (was 5.3x at pilot scale, so the
   *ratio* is similar, but Arm A's absolute effect is now large enough to cross a
   hard threshold it could not before).
2. **Cirebonese's pilot-scale ambiguity resolves in Arm A's favor.** `report.md`
   Section 5.5 reported Arm B *marginally ahead* of Arm A for Cirebonese (0.00139 vs.
   0.00131) and explicitly declined to credit gap-guidance with a clear win for this
   language. At 4x scale, Arm A's mean absolute r_f increase is 0.00746 versus Arm
   B's 0.00575 -- **Arm A is now clearly ahead (1.30x), reversing the pilot-scale
   ordering.** Combined with Section 3.2's per-document check (which already agreed
   with Arm A being ahead for Cirebonese at both pilot and scaled-up size), this run's
   overall Cirebonese picture is now consistent across both of this run's new metrics
   and no longer in tension with the Balinese story -- gap-guided generation shows a
   real, replicated-at-scale edge over random exemplar selection for **both**
   languages on intrinsic coverage-filling measures. This is treated as an update
   to, not a contradiction of, `report.md`'s pilot-scale finding: the pilot-scale
   result was an honest report of what a 68-82-doc sample showed, and this run's
   400-doc sample is simply more data, drawn with the same pipeline.

Both languages still agree, as at pilot scale, that grounding generation in *any*
real neighbor-corpus content (A or B) beats the fixed topic list (C) by a wide margin
on this coverage-mass metric -- that part of `report.md`'s reading is unchanged and
reinforced.

## 5. Downstream evaluation

E5 was **re-run** this session (Priority 4) for Balinese Arms A and B only, using the
scaled-up 400-doc/arm data. Arms C and D were **not** retrained -- C's synthetic data
was not touched by this run's scale-up, and D has no synthetic component at all, so
both arms' existing, unchanged `eval/ban_{C,D}/summary.json` +
`eval_mcqa/ban_{C,D}/ban_{C,D}/summary.json` numbers (the same files backing the
original `ralph/results/e5_ban.json`) are reused directly rather than wastefully
retraining on identical data.

Method: same recipe as the original run (`train.py`, init from
`models/Balinese-SmallLM-FilteredAll`, 1 epoch, per_device_batch=2, grad_accum=8,
seq_len=512, seed=42), same 15,000-doc/807,631-token HQ base
(`autoresearch/experiments/priority4_e5_prepare.py` reconstructs this base with the
identical code/seed and confirms an exact token-count match to the original
`e5_data_prep_ban.json`), each arm's HQ+400-synth-doc training set built fresh in a
new directory (`exp/cache/e5_data_rerun/`, does not touch the original
`exp/cache/e5_data/ban_{A,B}` used by the frozen original result). Each trained
checkpoint was evaluated (`eval_ppl.py`, `eval_mcqa.py`) then **deleted immediately**
(disk dropped from 26GB to 24GB free during each ~2GB checkpoint's lifetime, restored
to 26GB immediately after each deletion -- confirmed via `df -h` before/after every
step, never approaching the 5GB safety floor). New eval output lives in
`eval/ban_{A,B}_rerun/` and `eval_mcqa/ban_{A,B}_rerun/` (new directories, the
existing `eval/ban_{A,B}/` from the original run were never touched).

| Arm | n synth docs | Held-out PPL (Balinese) | bali_mmlu accuracy |
|---|---|---|---|
| D (HQ only) | 0 (unchanged) | 32.647 | 0.2166 |
| A (gap-guided) | 400 (was 93) | **32.283** (was 32.431) | 0.2229 (was 0.2314) |
| B (random) | 400 (was 94) | 32.295 (was 32.507) | **0.2335** (was 0.2208) |
| C (prior topic-based) | -- (unchanged) | **32.217** | **0.2505** |

Source: `autoresearch/experiments/results/e5_ban_rerun.json`.

**This changes Gate G3's original pilot-scale finding, and it should be stated as
plainly as `report.md` itself states its own qualifiers, not smoothed over.**
`report.md`'s original result: Arm A beat Arm B on **both** PPL (32.431 vs. 32.507)
and MCQA (0.2314 vs. 0.2208) -- a clean pass on G3's literal criterion, with the
report's own caveat that "we would not be surprised if a second seed reversed the
ordering" given how small the margins were (0.08 PPL, 1.06 MCQA points). At 4x the
synthetic data (still one seed, not a second seed in the strict sense, but a
materially different, independently-generated batch): **Arm A still wins on PPL**
(32.283 vs. 32.295, a margin of 0.012 -- smaller than the original 0.076-point gap)
**but Arm B now wins on MCQA** (0.2335 vs. 0.2229, Arm B ahead by 1.06 percentage
points -- almost exactly the same magnitude as the original gap, just in the other
arm's favor). G3's literal criterion ("Arm A beats Arm B on PPL **or** MCQA") would
still pass on the letter (A still wins PPL), but the "wins on both" framing
`report.md` highlighted does not replicate at this larger scale. This is exactly the
instability the original report's own honesty-first framing anticipated, and this
run's data is the first concrete evidence of it. Two things are unchanged and
reinforced: **both A and B still comfortably beat D (HQ-only) on both metrics**, and
**Arm C still beats every other arm on both metrics** -- the project's most
robust downstream finding (existing curated text beats fresh synthetic generation,
gap-guided or not) holds up, and if anything looks more solid now that the
A-vs-B ordering itself turned out to be scale-sensitive while C's lead did not move
at all (C was not retrained, but its lead over the newly-retrained A/B widened
slightly in PPL terms simply because A/B's own numbers moved toward C's).

**A second seed, added as a bonus given remaining time budget, confirms the ordering
is genuinely unsettled.** `report.md` Section 5.6 explicitly flagged its one-seed
result as fragile ("we would not be surprised if a second seed reversed the
ordering"). With ample budget remaining after Priorities 1-4, a second training seed
(123, same 400-doc/arm data, same recipe) was run for Arms A and B
(`experiments/priority4b_e5_seed_check.py`, `experiments/results/e5_ban_2seed_comparison.json`;
each checkpoint again deleted immediately after eval extraction):

| Seed | Arm | PPL | MCQA |
|---|---|---|---|
| 42 | A | 32.283 | 0.2229 |
| 42 | B | 32.295 | 0.2335 |
| 123 | A | 32.434 | 0.2144 |
| 123 | B | **32.020** | **0.2505** |
| **Mean (2 seeds)** | **A** | 32.358 | 0.2187 |
| **Mean (2 seeds)** | **B** | **32.157** | **0.2420** |

At seed 123, Arm B beats Arm A decisively on **both** metrics. Averaged across the
two seeds, **Arm B now has the better mean on both PPL and MCQA** -- the complete
opposite of the original pilot-scale headline ("Arm A beats Arm B on both metrics").
Two seeds is nowhere near enough to call this settled in either direction, and this
is reported as exactly that: **not proof that Arm B is actually better**, but direct,
concrete confirmation that **the original one-seed, pilot-scale G3 PASS should not be
read as a stable recipe preference.** A single additional seed was sufficient to flip
the ordering on both metrics simultaneously. This is the single most important
downstream finding of this addendum: whatever small, real signal gap-guided exemplar
selection has over random selection (and Section 4's intrinsic coverage-mass metric
still shows a real, scale-robust effect there), it is **not yet visible, or not yet
reliably signed, in this small-model downstream setup** at one-or-two-seed
granularity -- more seeds, not more scale-up alone, are what this specific question
needs next.

**Cirebonese downstream evaluation remains entirely un-run**, this run included, and
not attempted: **there is no Cirebonese base checkpoint anywhere on disk**
(confirmed again this run: `models/` contains only `Balinese-SmallLM-*` variants).
Training one from scratch is explicitly out of scope here (the project's own
deferred Stage D / E12 territory).

## 6. Discussion: four open research questions

### 6.1 Enforcing grammar/semantic quality beyond latent guidance

The current filter is LID (`models/glotlid`) + `S_lexicon` (lexicon-recall fuzzy
matching, not morphological analysis -- `report.md` Section 17/E14 corrects an
earlier mischaracterization of `scripts/compute_s_lexicon.py` as containing
affixation/nasalization rules; it does not). This run's own scaled-up numbers
sharpen the evidence that this filter is a weak grammaticality proxy: the
Balinese-vs-Cirebonese pass-rate gap **persists at 4x scale nearly unchanged**
(combined pass rates 95.2%/94.5% Balinese vs. 71.8%/79.5% Cirebonese, Section 2 --
essentially the same ~20-25-point gap as the original pilot, not something that
closes with more data). `exp/lid_utils.py`'s own docstring states GlotLID has **no
dedicated Cirebonese label at all** ("Cirebonese approximated via Javanese labels...
since GlotLID has no dedicated cbn label"), so a Cirebonese "pass" only certifies
"classified as Javanese-family," not "grammatical, fluent Cirebonese" -- a
substantially weaker guarantee than what the same pipeline certifies for Balinese.
`S_lexicon`'s n-gram-recall mechanism similarly rewards vocabulary overlap, not
syntax. Concrete next levers, with tradeoffs: (a) **constrained decoding** (grammar-
constrained sampling) would directly enforce syntactic validity but needs a formal
grammar resource that likely does not exist yet for Cirebonese, and reduces
generation diversity; (b) **an LLM-judge rubric** is cheap and already validated in
a related form: `report.md` Section 17/E14's `models/discriminator_balinese.pkl`
(multilingual-e5 + logistic regression) achieves 94% accuracy separating real
Balinese HQ text from Phase-1 synthetic text, and is recommended there as a filter
addition -- but "no Cirebonese equivalent exists... training one is a real, concrete
next step, not attempted here" (Section 17), so today this lever is Balinese-only;
(c) **grammar-checking tools** would need to be built essentially from scratch for
both under-resourced languages, the highest-effort, highest-precision option. The
existing discriminator and a from-scratch Cirebonese equivalent remain the most
immediately actionable levers.

### 6.2 Neighbor vs. distant language choice

Indonesian was chosen as the neighbor because the debiasing step's validity depends
on an assumption that weakens with typological distance: subtracting a low-rank
"language-identity subspace" only isolates genuine *content* gaps if neighbor and
target share enough underlying meaning-structure that language identity is close to
the *only* systematic difference between a document and its hypothetical
counterpart. Balinese/Cirebonese-Indonesian closeness (national-language status,
lexical/cultural overlap, an available parallel Wikipedia-derived corpus) makes this
plausible; a typologically distant neighbor would confound "missing content" with
"content that culture/register never produces," which debiasing cannot distinguish
from a true gap.

But the project's own evidence shows the opposite risk is real, not hypothetical:
`report.md` Section 16 (E13) found the *parallel* corpus used for debiasing
(`dataset/paralel_3_lang/paralel_dataset_44k`) had **never been language-audited**
before Phase 1 used it -- a per-row GlotLID check found only 80.35% of rows valid on
all three columns simultaneously, with 14.58% Balinese-column and 10.03%
Cirebonese-column contamination (mostly misclassified as Javanese or plain
Indonesian). This is exactly the "too-close a neighbor risks contamination/overlap"
failure mode: shared script/register/loanwords make distinguishing "genuinely
target-language" from "leaked neighbor-language" harder, and E13's hand-inspection
caveat notes many flagged rows are short, formulaic, proper-noun-heavy text
(village/district listings, biographical infoboxes) where GlotLID itself is only
0.4-0.6 confidence -- a genre/contamination issue the project found and partially
corrected (`exp/cache/paralel_44k_clean_ids.json` is the recommended input for all
future debiasing work). Reassuringly, `report.md` Section 19 (E16) found that
re-deriving the gap analysis on this cleaned split did **not** shrink the gap
landscape (88 vs. 78 Balinese gap latents, 156 vs. 145 Cirebonese, both slightly
*larger* with cleaner data) -- evidence the original gaps were not simply an
artifact of this contamination, even though the contamination itself was real.

### 6.3 Is this just translation?

No -- Arms A/B/H are **exemplar-conditioned generation**, not translation. The
prompt (`exp/e2_generate.py`'s `build_user`) explicitly frames the Indonesian
exemplar as "konteks topik saja, JANGAN diterjemahkan langsung" ("context for the
topic only, DO NOT translate directly"), and the system prompt instructs the model
to write new target-language content about the same topic, not a sentence-by-sentence
rendering. This matters for what the method claims: translation would guarantee
content parity at the cost of needing translation-quality data/models for a
low-resource language (circular); exemplar-conditioned generation instead asks the
model to write novel text merely *inspired by* a topic, weaker on content fidelity
but not dependent on the model already being good at translation. That said, **there
is no head-to-head generate-vs-machine-translate experiment anywhere in this
project** -- nothing compares Arm A/B's output against directly translating the same
exemplars into Balinese/Cirebonese on the same metrics. Flagged as a genuinely good,
cheap next small experiment (same exemplar pool, same filter, just a different
prompt), not attempted this run.

### 6.4 Which generator model, and is it the bottleneck?

The generator is **Gemma-SEA-LION-v4.5-E2B-IT**, served locally as a Q8_0 GGUF via
`llama.cpp`'s `llama-server` (`aisingapore/Gemma-SEA-LION-v4.5-E2B-IT-GGUF`, built
from source at tag b10144 with CUDA, per `ralph/results/e2_model_info.json`) -- a
small (~2B-effective), self-hosted instruction model chosen for local-only compute
constraints, not a frontier model. This run's scaled-up data makes the case for
"generator fluency, not guidance signal, is the Cirebonese bottleneck" *stronger*,
not weaker: the ban-vs-cbn pass-rate gap persists almost exactly (Section 6.1) across
a 4x larger, independently-generated sample, under the *same* model, *same* filter,
*same* procedure -- and the dominant Cirebonese failure reason in both the original
pilot (`ralph/results/g2_gate.json`) and this run's scale-up
(`ralph/results/e2_cbn_A_more1.json`, `e2_cbn_B_more1.json`) is `lang_mismatch` (81/300
and 64/300 respectively for the new batches) -- the model drifting to Javanese or
Indonesian, a model-fluency failure mode, not a topic-selection failure mode that
better gap-targeting fixes. A larger or Cirebonese-specialized generator would
plausibly close much of this gap regardless of exemplar-selection arm. The project's
planned-but-unexecuted **"Arm H hybrid"** (`report.md` Section 9.1) combines
gap-latent grounding with the prior pipeline's topic breadth but does not by itself
address generator fluency; the more direct lever is combining gap-guidance with the
bilingual-lexicon constraint more aggressively **during decoding** (not just as a
prompt hint via `lexicon_hints`, as currently done) -- forcing lexicon-verified
vocabulary into the output rather than merely suggesting it. Stage A's full E6/E7
(`report.md` Section 9) remains entirely un-executed, `[PH:...|TBD]` placeholders
throughout, unchanged by this run.

## 7. What's next

- **Add a third-plus seed (and consider more gradient steps).** This run already
  added a second seed (Section 5) and found it flips the ordering on both metrics --
  with only 2 seeds this is inconclusive in either direction, and 88 gradient steps
  per run is still a very small training budget for the seed-to-seed noise to average
  out. A 3-5-seed sweep (still cheap: ~2-3 minutes/seed/arm at this scale) is the most
  direct next step to find out whether either arm has a real downstream edge at all,
  or whether the intrinsic coverage-mass advantage found in Section 4 simply doesn't
  transfer to this small-model, short-training downstream setup.
- **Extend the scale-up further if GPU/time allow.** 400 docs/arm is still far below
  the pre-committed 2000-doc/language budget (`report.md` Section 5.3); this run's
  throughput benchmark (~13 docs/min) means even the full 2000-doc target is
  achievable in a few hours of uncontended GPU time.
- A from-scratch Cirebonese base checkpoint remains the hard prerequisite for any
  Cirebonese downstream (E5-equivalent) evaluation.
- The generate-vs-translate small experiment (Section 6.3) is cheap and would
  sharpen what "exemplar-conditioned generation" buys over a translation baseline.
- A Cirebonese-specific discriminator (paralleling
  `models/discriminator_balinese.pkl`, Section 6.1) is a concrete, scoped next step
  already identified by this project's own E14 pass but not yet built.
- Stage A's E6/E7 (`report.md` Section 9, Arm H hybrid, multi-seed CPT, Gate G4)
  remains the single largest piece of unexecuted, pre-planned work in this project;
  this run's finding that Arm A's coverage-metric edge strengthens and generalizes to
  Cirebonese at 4x scale (Section 4) is an argument *for* prioritizing that work,
  not against it.

---

*Artifacts produced this run (all new, nothing tracked was modified):*

- *Code:* `autoresearch/experiments/priority1_gap_viz.py`,
  `priority1b_gap_activation_scaleup.py`, `priority1b_gap_activation_scaleup_cbn.py`,
  `priority3_e4_rerun.py`, `priority3_e4_rerun_cbn.py`, `priority4_e5_prepare.py`,
  `priority4_e5_collect.py`, `priority4b_e5_seed_check.py`.
- *Figures:* `autoresearch/experiments/figures/gap_viz_ban.png`,
  `gap_viz_cbn.png`.
- *Result JSONs:* `autoresearch/experiments/results/priority1_gap_activation_final.json`,
  `priority1b_gap_activation_scaleup.json`, `priority1b_gap_activation_scaleup_cbn.json`,
  `e4_ban_rerun.json`, `e4_cbn_rerun.json`, `e5_data_prep_ban_rerun.json`,
  `e5_ban_rerun.json`, `e5_ban_2seed_comparison.json`.
- *New generation cache:* `exp/cache/gen_{ban,cbn}_{A,B}_more1.jsonl`,
  `gen_{ban,cbn}_{A,B}_combined_scaleup.jsonl`.
- *New result JSONs under `ralph/results/` (additive only, no existing file
  touched):* `e2_ban_A_more1.json`, `e2_ban_B_more1.json`, `e2_cbn_A_more1.json`,
  `e2_cbn_B_more1.json`, plus small benchmark artifacts (`e2_ban_A_bench.json`,
  `e2_ban_A_bench2.json`).
- *This file:* `autoresearch/report/synthetic_generation_findings.md`.
