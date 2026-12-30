# Phase 3 Plan — What a 19–28 GPU Fleet Changes

Supersedes PLAN2.md's compute assumptions. Two inputs from 2026-08-19 force a
revision, and they pull in the same direction:

1. **Generator model**: move off gpt-oss-120b (per-token bill) and off the
   SEA-LION assumption, toward Qwen-family models chosen by measurement.
2. **Hardware**: 19× RTX 2080 Ti available now, 28 in the best case, plus the
   existing RTX 4060 Ti. Continuous multi-day runs are acceptable.

PLAN2 was written against one 4060 Ti at "~15M raw tokens/day", and stated:
*"1B tokens is explicitly OUT of scope for this phase (~70+ days locally)."*
**That sentence is now obsolete.** The rest of this document is what follows.

---

## 0. REVISION, 2026-08-24: the fleet premise below is wrong, and the fixes are free

Everything from §1 onward assumes **compute is the binding constraint** and that a
19–28 GPU fleet is what unlocks Arm A. Six results since have refuted that. Read this
section before acting on anything below it.

**Arm C already won, at every scale that matters.** The full corpus trained to OOD
155.24 at 125.6M params — 76.67 ppl below Arm A's 231.91 ceiling — and it wins on
blind fluency at 284.8M too (2.75 vs 2.34, d=0.46). Arm A only wins at 33.5M params.
The five-point power-law fit (β = 0.6386) says a further 10× of tokens still buys
+15.33 ppl, so scaling synthetic data is defensible — but it is Arm C's data that
scales. (§6c, #66)

**More generation cannot lift Arm A, so the fleet cannot either.** Holding tokens
fixed and shrinking distinct documents costs 42.96 ppl at just 2.5× repetition —
twice Arm A's entire matched-budget win. More GPUs generating from a fixed pool
produce more tokens drawn from the *same documents*, which moves Arm A **down** that
curve, not along it. (§8h, #62)

**Arm A's real limits were three prompt/pipeline artefacts, all fixable for cents:**

| clamp | what it was | fix | result |
|---|---|---|---|
| length | `"SATU paragraf pendek (4-8 kalimat)"` hard-coded | swap one clause | CV 0.22 → 0.91, max 120 → 678 words |
| register | prompt never mentioned speech level | add one clause | register score 0.219 → 0.805, pass rate **rose** |
| donor | exemplars stored as `chunk[:300]` | use the source document | **r(donor→output) 0.003 → 0.744** |

That last number is the one that matters: with a document donor, Arm A tracks its
source *better than Arm C does* (0.589), and output length goes from 38 to 355 words
at a higher pass rate. Arm A's "ceiling" was a 300-character fragment. Total spend to
establish all three: **under $0.06**. (§8j, #68, #74, phases 34/37/40/41)

**The quality gate we were filtering on does not measure quality.** `s_lexicon`
correlates with human judgement at r ≈ 0.12–0.17, and on Balinese GlotLID passes 81%
of BAD text against 77% of GOOD. The dominant real error is **speech level**
(ngoko vs krama), which a lexicon-coverage metric structurally cannot see. (§8k, #25,
#72)

**Consequences for this plan.**

- **Stage F0/F1/F2 (sm_75 gate, generator bake-off, equivalence) are deprioritised.**
  They pick a faster generator to scale the arm that is losing, and they would run
  inside the clamped regime that was the actual problem. Revisit only if an
  unclamped, document-seeded Arm A becomes competitive.
- **Stage F3 (diversity scaling) is the surviving idea, but its lever changed** — the
  lever is exemplar *breadth* and donor *length*, not GPU count.
- **What to spend effort on instead:** real Javanese as auxiliary data (the most
  token-efficient data measured anywhere here — OOD 218.22 on 47.7M tokens, beating
  both synthetic arms at half the budget, #69); seed replication of the n=1 rungs
  (#70); and a validated quality instrument, which exists for Balinese but **failed
  its transfer check on Cirebonese** (#25) and so does not yet exist for the target
  language.
- **Do not treat in-distribution perplexity as quality.** It is a memorisation
  readout: `real_16x` scores the programme's best in-dist (11.87) and its worst OOD
  (3081.05). (§6c, phase 33)

The capacity arithmetic in §1 is still *arithmetically* correct. It is simply no
longer the question.

---

## 1. The capacity arithmetic

Decode is memory-bandwidth-bound, and on that axis the fleet cards are *better*
than the box every existing local throughput figure was measured on:

| card | bus | bandwidth | vs 4060 Ti |
|---|---|---:|---:|
| RTX 2080 Ti | 352-bit GDDR6 @14 | **616 GB/s** | 2.14× |
| GTX 1080 Ti | 352-bit GDDR5X @11 | 484 GB/s | 1.68× |
| RTX 4060 Ti | 128-bit GDDR6 @18 | 288 GB/s | 1.00× |

Bandwidth-derived per-card ceiling on one 2080 Ti, at 45% MBU:

| model | fp16 GB | steps/s | tok/s @ batch 16 / 32 / 64 |
|---|---:|---:|---:|
| Qwen3-1.7B | 3.4 | 181 | 1,304 / 2,609 / 5,218 |
| Qwen3.5-2B | 4.4 | 140 | 1,008 / 2,016 / 4,032 |
| Qwen3-8B (AWQ4) | 5.5 | 112 | 806 / 1,613 / 3,226 |
| Qwen3-4B-2507 | 8.0 | 77 | 554 / 1,109 / 2,218 |
| Qwen3.5-4B | 8.5 | 72 | 522 / 1,044 / 2,087 |

These are ceilings, not measurements — phase26 exists to replace them. But even
the pessimistic end reframes the programme. Wall-clock days to a Chinchilla-
optimal **training**-token budget (generator tokens converted at 0.641, the
gpt-oss ratio, which must itself be re-measured per generator):

| usable gen tok/s/card | fleet | 125.6M @20 | 284.8M @20 | 1.0B @20 |
|---:|---:|---:|---:|---:|
| 300 | 19 | 8.0 d | 18.0 d | 63.4 d |
| 600 | 19 | 4.0 d | 9.0 d | 31.7 d |
| 600 | 28 | 2.7 d | 6.1 d | 21.5 d |
| 1200 | 19 | 2.0 d | 4.5 d | 15.8 d |
| 1200 | 28 | 1.4 d | 3.1 d | 10.8 d |

**Read: 284.8M at Chinchilla is a one-week fleet run, not a fantasy. 1B params
becomes a two-to-three-week run rather than out of scope.** PLAN2's 100M-token
target is now roughly *two hours* of fleet time.

## 2. The bottleneck moves, and this is the real plan change

Token supply stops being the constraint. What binds instead is **exemplar
diversity**, and the numbers are stark. Against the existing Arm A pools:

| pool | exemplars | latents | reuse @125.6M | @284.8M | @1.0B |
|---|---:|---:|---:|---:|---:|
| Balinese `_filtered` | 625,432 | 131 | 36.9× | **83.6×** | 293× |
| Cirebonese `_filtered` | 840,254 | 167 | 27.4× | **62.2×** | 218× |

Every exemplar would have to be prompted 60–90 times to fill a 284.8M-param
Chinchilla budget. Past a handful of reuses the marginal document is a
near-duplicate, so **Chinchilla arithmetic on token count stops describing what
the model receives.** This is the data-constrained scaling regime (repeated data
with decaying marginal value), and the programme now sits squarely in it.

That is a *better* research question than "can we afford more tokens", and it is
the one Phase 3 should be built around:

> **Q1. Where is the ceiling — token supply, or exemplar diversity?**
> Now directly answerable, because we can overshoot supply at will.

This also retires the framing in task #21/#41. `mix_full` was the most
informative remaining experiment *because* tokens were scarce. With tokens
abundant, the informative experiment is the **repetition-vs-diversity curve**:
hold total tokens fixed, vary how many distinct exemplars produced them.

## 3. Revised stage plan

### Stage F0 — Turing feasibility (hours, 1 card, blocking)
Settle what the fleet can actually run before committing anything. sm_75 is
above vLLM's 7.0 floor but three things do not follow from "supported":

- **No bfloat16.** Every Qwen config declares bf16; serve `--dtype float16`.
- **No FlashAttention** (needs sm_80); falls back to xformers/FlashInfer.
- **Linear-attention kernels are the open question.** Qwen3.5 is a hybrid
  architecture — `full_attention_interval: 4`, only 8 of 32 layers keep a KV
  cache. Gated-DeltaNet/chunked-scan Triton kernels are typically written for
  sm_80+. If they don't compile on sm_75, **the entire Qwen3.5 column is
  unavailable** and the dense Qwen3 column is the answer.

FP8 needs sm_89 — out on both cards. AWQ/GPTQ int4 runs on sm_75 but the Marlin
fast path needs sm_80, so quantised is *not* automatically faster here; on cards
this bandwidth-rich, fp16 may win wherever it fits.

The 1080 Ti (sm_61) is below vLLM's floor entirely and stays a llama.cpp box. It
cannot run the hybrid at all — so if the fleet standardises on one model, the
dense column is what keeps every card usable.

**Gate F0:** one `vllm serve` per candidate, five minutes each. Output is which
half of the candidate matrix is reachable.

### Stage F1 — Generator bake-off (~1 GPU-day)
`phase26_generator_bench.py`, already written, on each survivor. The metric is
**usable tok/s = completion tok/s × pass rate** against the real G2 filter, so
speed and language quality are fused into one number rather than traded off by
hand. Reference points already measured:

| generator | balinese | cirebonese |
|---|---:|---:|
| gpt-oss-120b | 99.4% | 92.4% |
| SEA-LION E2B | 96.0% | **73.0%** |

Cirebonese is the discriminating case — E2B's failures were 81/300
`lang_mismatch`, drift into Javanese/Indonesian. Candidates: `Qwen3-1.7B`,
`Qwen3-4B-Instruct-2507`, `Qwen3-8B` (AWQ), `Qwen3.5-2B`, `Qwen3.5-4B` if F0
allows, plus `Llama-SEA-LION-v3-8B-IT` as the explicit-`jv`/`su` control.

Also measure, per candidate, the **training-tokens-per-generator-token ratio**.
Qwen3.5 carries a 248,320-entry vocabulary against Qwen3's 151,936; a generator
that emits fewer of its own tokens per unit of training text is cheaper per
training token even at identical raw tok/s. The 0.641 constant is a gpt-oss
measurement and is wrong for all of these.

**Gate F1 (pre-committed):** pick the highest usable tok/s per card whose
Cirebonese pass rate is ≥90%. If nothing clears 90%, pick the highest pass rate
and treat throughput as secondary — a fast generator that drifts is not cheap.

### Stage F2 — Quality equivalence, before any server-week (~1 GPU-day)
**This gate was already agreed and it does not relax because compute got
cheaper.** Generate a matched-budget Arm A corpus with the chosen model and run
it through phase21 against the gpt-oss corpus at *identical token count*. If the
new generator's corpus trains a materially worse model, the fleet is
manufacturing volume, not value.

**Gate F2:** OOD ppl within seed noise of the gpt-oss corpus at 125.6M (the
phase24 seed spread gives the noise floor: sd ≈ 4–11 ppl).

### Stage F3 — Diversity scaling, the new headline experiment
Fix total training tokens; vary distinct-exemplar count across ~4 points
(e.g. 50K / 200K / 625K exemplars, reuse compensating). Measure OOD ppl and
blind fluency. This yields the repeat-value decay curve for *synthetic* data in
a genuinely low-resource language, which is the transferable result — it tells
anyone else with a small seed corpus how far generation can be pushed before it
stops buying anything.

If decay is steep, the follow-on is pool expansion (more SAE latents, wider
source sweep, Aksara Bali recovery from task #33's 20,911 rejected pages) rather
than more GPU-hours. **Note the 131-of-131 latent fix is already verified but
not yet applied to any generated corpus** (FINDINGS §6a), so any new run gets
full latent coverage for free where the old Balinese corpus had 60 of 131.

### Stage F4 — Scale-up and language expansion
Only after F2 passes. Priority order:
1. Cirebonese to 284.8M Chinchilla (the arm comparison lives here).
2. Balinese regeneration at full latent coverage — the run the user parked on
   2026-08-19 for cost reasons. **On owned hardware that cost is now hours, not
   $11–22 of API spend, so it should be re-proposed.**
3. New languages. The pipeline is language-agnostic given a seed corpus and a
   lexicon; Sundanese (`su`), Madurese (`mad`), Minangkabau (`min`), Buginese
   (`bug`) are the natural next set. Each needs its own SAE gap analysis.

## 4. Architecture note: how to run 19–28 cards

Run **one single-GPU vLLM server per card against a shared work queue**, not one
tensor-parallel job. Reasons: the workload is embarrassingly parallel
(independent prompts, no cross-card communication); TP across cards without
NVLink is bandwidth-starved; and a per-card server means one dead card costs
1/19th of throughput rather than the run. This also makes the linear fleet
scaling in §1 an honest assumption rather than a hope.

D013 (no concurrent heavy GPU jobs) was a *shared-host memory contention*
lesson, learned on one box running training and generation together. It governs
the 4060 Ti development box; it does not forbid 19 independent generation
servers on dedicated hardware. **Keep the 4060 Ti strictly serial and reserved
for training** — that is where D013 still binds.

## 4a. REVISION, 2026-08-19 evening: the metric problem outranks the compute problem

Everything above sizes a **volume** problem. The same evening's results say the
binding constraint is **quality**, and that the metric this programme has
optimised against does not measure it.

phase28 validated the blind judges (gate +3.53 and +2.23, real vs scrambled) and
then produced a ranking that contradicts perplexity on the only language where
both axes exist:

| | perplexity | fluency (human ceiling 4.39) |
|---|---|---|
| Balinese Arm A vs Arm C | **tie**, 282.38 vs 280.94 | **Arm A last**, 1.75 vs 2.33 |
| any synthetic mixture vs real-only | synthetic helps | **none beats real-only**, 2.81 |
| repetition of real data | helps ppl | **degrades fluency**, 4×=2.74 → 28×=1.66 |

Every Cirebonese conclusion — including phase24's replicated d=4.25 and d=3.42 —
rests on perplexity alone. Consequences for this plan:

**A. Cirebonese fluency measurement is now a PRECONDITION for fleet scale-up,
not a follow-up.** (task #67, ~$0.15 for the control gate.) If Arm A loses on
Cirebonese fluency the way it lost on Balinese fluency, scaling Arm A generation
is scaling the wrong artefact — and the fleet would deliver that answer after
server-weeks instead of before.

**B. Gate F2 as written is insufficient.** "OOD ppl within seed noise of the
gpt-oss corpus" is exactly the equivalence phase28 showed can hold while quality
diverges. F2 must additionally require the new generator's corpus to train a
checkpoint whose blind fluency is within noise of the gpt-oss-trained one.

**C. Gate F1 should score fluency, not only pass rate.** `usable_tok_s =
completion_tok_s × pass_rate` treats the G2 filter as the quality bar. G2 checks
language identity and lexical profile; it does not check whether the text is
*good*. Add a fluency sample of each candidate's output to the bake-off.

**D. The fleet's purpose changes from more tokens to better tokens.** The
capacity arithmetic in §1 stands, but "9 days to Chinchilla" only matters if
more tokens buy quality. On present evidence they may not. Spending fleet
capacity on a better generator, better prompting, and longer documents is more
defensible than spending it on volume at the current recipe.

**E. Reading (d), document length, is the live mechanism.** phase29 refuted the
diversity explanation (Arm A is *less* repetitive: 2× vocabulary, zero
near-duplicates) and surfaced a 4.5× document-length gap — Arm A 67 words, Arm C
304. That ordering matches the fluency ordering. If fluency tracks document
length, one variable explains the phase28 ranking, the 284.8M convergence, and
Arm A's ceiling; and the fix is a generation-prompt change, not more GPUs.

**Revised order.** #67 (Cirebonese fluency gate) → the phase27/30 ladders already
in flight → F0/F1 with the revised criteria → F2 with the fluency requirement →
scale-up. The sm_75 gate stays cheap and worth settling in parallel, since it
costs five minutes and blocks nothing else.

## 5. What does not change

- Filtered/clean synthetic data only in mixtures, never raw.
- Cost-incurring external API actions still need explicit go-ahead. Fleet
  generation is *not* one of those — it spends owned hardware and electricity.
- Generation quality as a primary metric (task #47) becomes *more* important,
  not less: when volume is free, quality is the only axis left.
- Human/native validation (tasks #25, #30) is unaffected by compute and remains
  the binding constraint on claims about authenticity.
