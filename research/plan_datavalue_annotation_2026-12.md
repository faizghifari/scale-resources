# Plan: predicting the training value of synthetic data, with a small annotation budget
(written 2026-12-29; companion to plan_S4_distance_gradient_2026-12.md, whose E1 grid becomes the large-model validation set here)

## One-sentence goal
Given a large pool of generated text for a low-resource language, a little real text and a related high-resource language, predict which documents and which mixture will train the best model, using small proxy models plus a few hundred native-speaker judgments, and measure how much each judgment is worth.

## Why this is a paper
- 2.4B filtered synthetic tokens across 5 Indonesian regional languages (Cirebonese has no other public data, F13): a resource contribution on its own.
- We already have evidence that cheap quality scores do NOT track training value:
  - F88: corpus vocabulary coverage rose 0.53 -> 0.64 with no perplexity gain.
  - F74: filter strictness moved perplexity <1 point; the generator moved it 4.
  - F11/Arm A: the same corpora swap rank between eval sets.
  The paper makes this systematic and offers what does work.
- Annotation economics for low-resource languages (few annotators, small budgets) is under-studied; "how much model gain per label, and which labels" is a practical question every such project has.

## Claims to test
- C1. Intrinsic scores (language-ID confidence, s_disc / neighbour score, vocabulary coverage, length, repetition) rank documents poorly by training value.
- C2. Small proxy models trained on data buckets predict the value at 125M scale. A regression over mixture weights (RegMix-style) finds a better mix than the defaults (all synthetic, random, uniform). Stretch goal: it transfers to a held-out language.
- C3. A few hundred native judgments, sampled well, train a quality model whose selections beat automatic-only selection. We report the gain per 100 labels, the best sampling strategy and the most informative question design.

## Ground rules
- Each language's test floor is split into eval_dev and eval_test (per source, by hash).
  All selection, mixing and tuning use eval_dev; eval_test is scored once, for the paper.
- Proxy model: about 20M parameters (384d / 6 layers), the language's own 16k tokenizer, seq 512, 1 epoch.
  Proxy recipe: real x1 + 25M selected synthetic, so min's 114M of real x4 does not dominate run time.
- Proxy ranking is checked against 125M ranking on the E1 grid cells before it is trusted.
- Bootstrap CIs over eval documents; differences smaller than the seed spread are reported as ties.

## D0. Per-document features for the whole pool (with E0, ~1 day, taco CPU/GPU)
- Corpus and host; exemplar source (old Wikipedia-heavy pool vs FineWeb).
- SAE gap latent; s_disc / neighbour score; length; repetition.
- "Glued segments": a sentence end with no space ("...parusaoan.Saat"), a sign of topic jumps.
- Language-ID probability.
- Perplexity under a real-only proxy LM; Moore-Lewis score = real-LM loss minus synthetic-LM loss.
- Cheap cluster id (char n-gram TF-IDF + k-means, k = 16).

## D1. Is there anything to select? Heterogeneity gate (~3 h of GPU)
- Per language: real x1 + 25M from top tercile vs bottom tercile of 3 scores, plus random x2.
- About 40 proxy runs in total.
- GATE: if top ~ bottom ~ random for every score and language, document selection is moot.
  Then the paper pivots to mixing (real repeats / synthetic / neighbour proportions, D3), and annotation becomes diagnosis rather than selection.

## D2. Bucket values (~4 h)
- About 10 buckets per language (feature quantiles x clusters); real x1 + 10M from each bucket.
- Output: value per bucket; which features explain it (C1); which buckets to sample for annotation.

## D3. Mixture predictor (~6 h)
- Components: real repeats (1-8), synthetic quality groups (3-4, from D2), neighbour amount.
- About 24 random mixtures per language at proxy scale.
- Fit a regression to log-perplexity on eval_dev and predict the best mix.
- Validate the top-3 predicted mixes plus baselines at 125M (3 seeds), on eval_test.
- Leave-one-language-out: fit on 4 languages, predict the 5th. Use the distance measures from S4 E0 as features.

## D4. Annotation: design
- Unit: one passage of at most ~100 words (a single segment of a doc; doc id recorded).
- Questions, about 45 s per item:
  - Q1 Language: natural <lang> / <lang> mixed with Indonesian / mostly Indonesian, Javanese or other / unreadable
  - Q2 Fluency 1-4: "could a native speaker have written this?"
  - Q3 Makes sense: yes / partly / no
  - Optional one-click flags: instruction text, repeated phrases, obviously false, offensive
- Hidden controls:
  - 15% real <lang> passages (from the real train split, never the floors): calibration, and the human-vs-synthetic gap.
  - 10% repeats: self-consistency.
  - 20% overlap between two annotators where a language has two: agreement.
- Record time per item: the cost model.
- Design ablation if annotators have time: 100 pairwise "which is more natural" items vs the absolute scale, as information per minute.

## D4. Annotation: sampling
- Round 1, ~300 synthetic items per language: stratified over D2 buckets x automatic-score quantiles, so labels cover the space.
- Round 2, optional, ~100 items: where the round-1 quality model is uncertain, and buckets whose value varies most.
- Strategy comparison by pool-based simulation inside the labelled set:
  random vs stratified vs uncertainty vs diversity, at 25/50/100/200/all labels.
  Measured as quality-model accuracy on held-out labels (cheap at every budget), plus selection gain in training at 2-3 budgets.

## D5. Applying the annotations
1. Direct: drop buckets judged bad.
2. Learned: a quality model (logistic / gradient boosting on D0 features + char n-grams) scores every document; select the top 25M; proxy runs, then 125M runs.
3. Into D3: bucket-mean human quality as a mixture-predictor feature. Does it beat automatic-only prediction, and by how much per label?

## Timeline (assumes a mid-January deadline; confirm the exact date)
- Dec 29-30: E0 (decontaminate, token counts, dev/test split); D0 features; proxy harness smoke test; annotation sheets ready.
- Dec 31: annotation round 1 out. D1 gate runs.
- Jan 1-3: D2, D3 proxy runs; S4 E1 grid, 1 seed, overnight.
- Jan 4-6: annotations back -> quality model, D5 runs, optional round 2.
- Jan 7-9: 125M validation of predicted mixes and selections, 3 seeds; E1 seeds 2-3 if GPU time allows.
- Jan 10-14: writing.
- GPU: proxies ~50 GPU-h, E1 1 seed ~45, validation ~40 -> ~17 h of all 8 GPUs, plus E1 extra seeds.

## Risks
- The Balinese synthetic curve was flat (F88) and Cirebonese filter tiers barely mattered (F74): selection gains may be small. D1 is placed first to find out in hours, not days.
- Proxy-to-125M rank transfer may fail. It is checked on E1 cells before use.
- Annotation turnaround over New Year is the critical path.
- Floors are small (about 50K chars for min/ace; halves for dev/test): rely on bootstrap CIs and seeds.
