# Phase 2 Plan — Scale to 100M Tokens and Ship a Model

Continues the completed Phase 1 run (see PLAN.md, report/report_final.md). User goals,
in priority order: (1) settle which generation recipe actually wins downstream,
(2) widen the discoverable gap frontier, (3) generate ~100M filtered synthetic tokens
locally, (4) produce a model that generates valid, good Balinese and Cirebonese —
primary: fine-tune an existing multilingual model that currently fails both languages;
secondary: from-scratch small LM as a controlled comparison.

**Hard constraints:** local-only compute (RTX 4060 Ti 16GB, measured ~15M raw
tokens/day at 8 slots; sequential GPU jobs — the D013 memory-contention lesson stands).
No API generation spend. All Phase 1 honesty/verification rules unchanged; the living
paper is report/report.md (Phase 1 numbers stay; Phase 2 extends it — new placeholder
namespaces, e.g. a2.*, e6.*-e9.*). 1B tokens is explicitly OUT of scope for this phase
(~70+ days locally); the plan targets 100M with architecture that could resume toward
more.

## Stage A — Recipe settlement (target ~1-2 days)

- **E6:** Generate 2,000 docs/language for arms A (gap-guided), B (random exemplar),
  and new arm **H (hybrid)**: exemplar+topic prompting — gap-region exemplars crossed
  with the prior pipeline's topic list, so breadth and coverage combine. Arm C reuses
  existing prior-pipeline data (subsample to matched tokens). Sequential generation,
  one language/arm at a time. Filter all arms identically (LID + S_lexicon + dedup).
- **E7:** Balinese CPT across D/A/B/C/H, **3 seeds**, matched token budget; Cirebonese
  CPT 1 seed, arms D/A/B/C (H if budget allows). Reuse the E5 recipe.
- **Gate G4 (recipe pick):** winner = best mean rank across (held-out PPL, MCQA) over
  seeds. Pre-committed: if A/B/C/H differences are within seed noise (winner's mean
  inside runner-up's seed range on both metrics), default to **H**. If C wins
  decisively again at this scale, scale C and demote gap-guidance to a supplementary
  stream (report says so plainly).

## Stage B — Widen the gap frontier

- **E8a:** Broaden the neighbor corpus: add Javanese and Sundanese (secondary
  neighbors; pull from HF — Wikipedia/CulturaX/NusaX-class sources, HF_TOKEN available)
  and, if disk allows, additional diverse Indonesian domains beyond id_hq. Document
  exact sources/sizes in a results JSON.
- **E8b:** Retrain the SAE wider: dictionary 16k-32k latents, dead-latent resampling
  (Phase 1 dead rate was 55% — target <20%), same debiasing pipeline (re-fit with new
  languages included; re-check held-out parallel retrieval). Gap definition extends to
  *underrepresented* latents (low but nonzero coverage ratio), tiered by severity.
- **Gate G5:** artifact check on a 15-latent sample per language (Phase 1 G1
  procedure). Must pass ≥60% topical or the widened SAE is rolled back to Phase 1
  settings with resampling only.

## Stage C0 — Inference throughput optimization (BEFORE any mass generation)

- **E9-pre:** Timeboxed (~half a day of benchmarking) optimization of end-to-end
  generation throughput, measured as **filtered tokens/day** (raw throughput x filter
  yield), on a clean uncontended GPU. Benchmark matrix (each config on the same fixed
  200-prompt workload from the winning recipe):
  1. llama.cpp tuning of the current setup: slot count sweep (-np 8/16/24), batch
     sizes (-b/-ub), KV cache quant levels, prompt-cache reuse of the shared
     lexicon/system prefix across requests.
  2. Multi-doc amortization: k documents per completion (k=1/2/4) — amortizes the
     long exemplar+lexicon prompt; check quality doesn't degrade with position.
  3. vLLM with the safetensors model (bf16, and FP8 if it works on Ada/SM89) in a
     SEPARATE venv (never touch .venv): automatic prefix caching + continuous
     batching often beats llama.cpp on exactly this many-concurrent-short-jobs
     workload. Skip if Gemma 3n support fails within ~1 hour (5-attempt rule).
- **Quality parity guard:** the winning config must match the incumbent's G2-style
  pass rate on a 100-doc sample (within 5 points absolute); a faster config that
  degrades validity loses. Sampling params stay fixed across configs.
- **Deliverable:** results JSON with the full benchmark table (tokens/s, docs/hour,
  projected filtered tokens/day per config) + a decision naming the production
  config. Stage A generation may start on the incumbent config in parallel with C0
  benchmarking prep, but Stage C mass generation MUST use the C0 winner.

## Stage C — Mass generation (100M-token target, local, resumable)

- **E9:** Winning recipe from G4 at scale. Requirements:
  - Checkpointed, resumable generation loop with a manifest (doc id → gap
    region/topic seed → status); survives interruption, never regenerates done work.
  - Streaming filter pipeline: LID + S_lexicon threshold + MinHash dedup +
    repetition/length heuristics. Track yield rate.
  - Diversity monitoring per ~1M-token batch: distinct-n, self-BLEU; coverage-closure
    curve (fraction of gap latents closed vs tokens generated).
  - **Milestone probes with pre-committed abort gate G6:** at ~10M and ~30M filtered
    tokens, run a quick small-LM CPT probe (1 seed). If the 30M probe is not better
    than the 10M probe on held-out PPL, PAUSE generation and diagnose (collapse,
    saturation, filter drift) before continuing to 100M. Never burn the full week
    blind.
  - Allocation: Balinese-heavy (bigger eval surface), Cirebonese proportionally
    (mind its 68% yield); log the split as a decision.

## Stage D — Target models

- **E10 (baseline failure demo):** pick 1-2 existing small multilingual models
  trainable on 16GB via unsloth (candidates: Qwen3-1.7B, Gemma-3-1B/4B). Demonstrate
  quantitatively that they currently fail Balinese and Cirebonese generation (LID pass
  rate on prompted generations, S_lexicon, held-out PPL). This is the "before"
  snapshot.
- **E11 (primary):** CPT + light SFT on synthetic+HQ mix; ablate data mix if time
  (HQ-only vs HQ+synth vs synth-only echoes Phase 1 arms). Evals: held-out PPL,
  bali_mmlu, generation panel (LID pass, S_lexicon, distinct-n), and chrF against
  held-out parallel references for id→ban / id→cbn prompted translation.
- **E12 (secondary):** from-scratch ~50-150M param LM on the same mix (reuse workspace
  SmallLM recipes/tokenizer scripts); compare against the existing
  Balinese-SmallLM-* baselines in models/.
- **Gate G7 (end-goal):** the fine-tuned model produces valid target-language text:
  LID pass ≥90% (ban) / ≥75% (cbn), S_lexicon at or above the HQ-corpus median, clear
  improvement over the E10 "before" snapshot on every metric. Ship a qualitative
  sample sheet (20 generations/language) for the user's own reading.

## Cadence, escalation, stop

- Multi-day run. Keep STATUS.md current enough that any cold agent could resume from
  it alone; long jobs background + checkpointed; message "main" only for: hardware
  failure, disk exhaustion, G6 abort trigger, or G4/G7 outcomes (user wants to hear
  those).
- Stop condition: G4, G6 milestones, and G7 all resolved; ≥100M filtered tokens (or a
  G6-triggered documented stop at lower scale); report extended through Phase 2 with
  audit green; models + sample sheets on disk with paths in STATUS.md.
