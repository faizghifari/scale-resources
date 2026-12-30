# Cuttings

Material removed from report.md when a gate resolved and a branch was decided. Kept
for the record; never restored into the paper.

## G1 (resolved PASS, cycle 1, 2026-07-27)

G1 PASSED (ban 66.7%, cbn 73.3% topical gap latents, both >=60%), so the following two
pre-drafted fallback branches were cut from Section 5.2:

<!-- G1 FAIL (artifacts) branch, Pivot P1a: --> Gap latents are predominantly
orthographic or length artifacts rather than topical content (<60%). We therefore
operate at the cluster level for the remainder of the pipeline (k-means gap clusters
replace SAE gap latents as the generation signal), and reframe the SAE as a negative
ablation: it does not add usable structure over clustering at this scale.

<!-- G1 FAIL (no gaps) branch, Pivot P1b: --> No latents pass the permutation-test gap
criterion at all. We reframe the SAE's role as diversity steering: sampling generation
exemplars to maximize latent entropy rather than to fill a specific coverage gap, and
compare that against random sampling in E2/E3 instead of a gap-vs-random comparison.

## Introduction G1-fail alternate framings (resolved PASS, never used)

<!-- if G1 fails as "gaps are artifacts": Introduction reframes around embedding
coverage gaps at the cluster level (Pivot P1a), SAE demoted to an ablation that failed
to add value over k-means. -->
<!-- if G1 fails as "no gaps at all": Introduction reframes around SAE features as a
diversity-steering mechanism (Pivot P1b) rather than gap-filling. -->

## E0 debiasing-hurts alternate framing (resolved: debiasing helped/neutral, never used)

<!-- if debiasing hurts retrieval accuracy materially: report it plainly as a negative
result for the debiasing step and fall back to raw embeddings for E1, noting the
implication that the "gap" signal downstream may be more contaminated by language
identity. -->
