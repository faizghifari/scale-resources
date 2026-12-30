# RUN 2 STATUS (this "priority*" workstream, separate from ralph/ Phase 1-2)

Started 2026-08-12, per user direction after reviewing the debiasing/quality/translation
concerns raised on the deck. User is away; proceed autonomously, only escalate on real
problems (job crash, disk/GPU failure, a finding that changes the plan).

## Background jobs in flight

1. **1M-token/arm/lang scale-up generation** (`experiments/priority6_scaleup_1m.py`,
   launched via nohup+disown, PID logged at launch ~5530, log:
   `experiments/priority6_scaleup_1m.log`, progress:
   `experiments/results/priority6_scaleup_1m_status.json` updated after every batch).
   - Extends existing 400-doc/arm base (pilot+more1) ADDITIVELY to ~1,000,000 passing
     synthetic tokens/arm/language for ban/cbn x A/B (Arm C/D untouched -- no script
     changed them). Rationale: at 400 docs, synthetic tokens were only ~5.6% of the
     807,631-token HQ CPT mix (`experiments/results/e5_data_prep_ban_rerun.json`) --
     too small to see a clean training signal, per user's explicit ask to scale to
     ~1M tokens instead of the originally-planned 2000 docs/arm.
   - llama-server concurrency was properly swept clean (idle GPU, back-to-back n=200
     benchmarks, same tag convention `cleanbench_np{16,24,32}`) after the user asked
     directly whether GPU use had been maximized -- the first pass had NOT been
     rigorous (an np=32 attempt silently failed to start and was abandoned without
     debugging). Clean results: np=16 = 38.6 docs/min, **np=24 = 42.7 docs/min (best)**,
     np=32 = 39.9 docs/min (WORSE than np=24, and a new `repetition_ratio` failure mode
     appeared, likely from np=32's tighter 2048-token n_ctx_slot vs np=24's ~2730).
     Production now runs at `-np 24` / `E2_MAX_WORKERS=24` (both
     `exp/e2_generate.py`'s env-driven MAX_WORKERS and `priority6_scaleup_1m.py`'s
     `run_batch()` env dict were updated). This is a genuine, verified throughput
     ceiling for this model/GPU combination, not a guess.
   - exp/e2_generate.py was edited: `MAX_WORKERS` and the recorded `-np` label in its
     output JSON are now `E2_MAX_WORKERS`/`E2_NP_LABEL` env-overridable (default still
     8, unchanged for any other caller). This is the only change to existing pipeline
     code this run.
   - Estimated total wall-clock at current throughput: ~19h across all 4 (lang,arm)
     combos (~38k total requests needed, sequential, one combo at a time: ban/A ->
     ban/B -> cbn/A -> cbn/B). Arm A batches are capped at the exemplar-pool size per
     invocation (661 ban / 1303 cbn, gap_exemplar_pool_{lang}.json) so needs many
     tagged sub-batches (scale1m_01, 02, ...); Arm B pool is 40,000, needs 1-2 batches.
   - **On resume**: check `ps aux | grep priority6_scaleup_1m` and
     `experiments/results/priority6_scaleup_1m_status.json` (has `"done": true` per arm
     once finished, `running_total_tokens` while in progress). The script is
     resumable-by-rerun in principle (it recomputes existing totals from disk) but was
     NOT built to gracefully resume mid-arm if killed -- if the process died, just
     rerun `experiments/priority6_scaleup_1m.py` (it will recount already-written
     batch files in `st["batches"]`... actually NO, batches list is only in the status
     JSON in memory per run; if the process is killed, the safest resume is to inspect
     which `gen_{lang}_{arm}_scale1m_*.jsonl` files exist on disk, recompute the
     running total by hand, and either let a fresh run continue from a NEW batch number
     or accept what's already generated as "close enough" to 1M and move to data prep.
     A Monitor is watching `experiments/priority6_scaleup_1m.log` for `^\[|DONE|FAILED`
     lines -- if this session is still alive, progress/failure notifications arrive
     automatically, no need to poll.
   - **COMPLETE as of 2026-08-12 23:20 KST** (~14.5h wall-clock from the 08:47 launch,
     in line with the projected ~14.3h once np=24 was locked in). Final corpora:
     `exp/cache/gen_ban_A_1m.jsonl` (8,024 docs/1,024,995 tok),
     `gen_ban_B_1m.jsonl` (9,764/1,232,660), `gen_cbn_A_1m.jsonl` (9,192/1,076,133),
     `gen_cbn_B_1m.jsonl` (8,587/1,018,412) -- grand total 4,352,200 synthetic tokens,
     up from the original 166,473 (400-doc base, all 4 arms combined). B arms overshot
     the 1M target by ~2-23% (the driver's single-batch sizing formula used a
     conservative default pass-rate estimate for arms with no prior batches yet) --
     harmless, just somewhat more data than the strict minimum.
   - **Next step (NOT yet done, tracked as task #8):** rerun
     `priority4_e5_prepare.py`-equivalent data prep + CPT training + eval at this new
     scale (existing rerun scripts assume the 400-doc `_combined_scaleup` filenames,
     need a small edit to point at the new `_1m` files) -- this is the actual "does
     more synthetic data change the PPL/MCQA picture" experiment the user wants;
     generation alone doesn't answer it. Also do the 3-5 seed sweep here (findings.md
     Section 7's own recommendation) since with synthetic data now ~54-60% of the
     training mix (vs 1M/(1M+808K)) instead of 5.6%, single-seed noise matters even
     more, not less.

2. **Cirebonese discriminator via Javanese grammar proxy** -- DONE this turn.
   `experiments/priority7_train_discriminator_cirebonese.py` trained
   `models/discriminator_cirebonese.pkl` (intfloat/multilingual-e5-base +
   LogisticRegression), human class = Javanese HQ (`dataset/cpt/jav_cpt`, 729,250 rows,
   already LID-verified) + native Cirebonese HQ (`dataset/cpt/cbn_hq_2k`, 2,105 rows),
   synthetic class = the prior/legacy pipeline's Cirebonese data (same recipe merge.sh
   had already sketched but never run). Results:
   `experiments/results/priority7_discriminator_cirebonese.json` --
   in-distribution held-out mean_group_accuracy=0.9625; generalization to THIS
   project's actual Arm A/B Cirebonese synthetic docs (n=605, a distribution never
   seen in training) mean_group_accuracy=0.8844 -- real, usable, comparable to the
   Balinese discriminator's 0.94 (E14). Per explicit user direction, NO LLM-judge
   approach was built or considered.
   - **Not yet done**: actually wiring this into exp/e2_generate.py's filter (it
     currently only checks LID + S_lexicon). That's a small follow-up if the user
     wants it folded into future generation runs.

3. **Debiasing ablation -- DONE, strong positive finding.**
   `experiments/priority8_debias_ablation.py` /
   `experiments/results/priority8_debias_ablation_{ban,cbn}.json`. Confirms the user's
   concern quantitatively: existing parallel-diff-PCA debiasing closes 78-90% of
   target-vs-neighbor centroid distance on PARALLEL held-out pairs (the only regime
   it's validated against) but only 6-28% on genuinely NON-PARALLEL held-out data (the
   regime gap discovery actually runs on). A new unsupervised alternative (single
   corpus-centroid mean-difference direction, no parallel data needed) closes 88-91%
   of non-parallel distance at near-identical parallel retrieval accuracy (99.3-99.5%
   vs 99.4-99.6%).

4. **Full gap-rediscovery under corpus-centroid debiasing -- DONE, follow-through on
   #3.** `experiments/priority9_debias_c_gap_rediscovery.py` /
   `experiments/results/priority9_gap_rediscovery_corpus_centroid.json`. Fresh SAE
   (same hyperparams as exp/e1_sae_gap_discovery.py, dead-latent rate 0.61 vs original
   0.55, recon MSE 0.00021 vs original 0.00020 -- comparably healthy, not degenerate)
   trained on the FULL pools under the new debiasing method. Result: Balinese finds
   106 gap latents (vs original 78, +36%) with only 4.2% top-exemplar-text Jaccard
   overlap with the original set; Cirebonese finds 130 (vs 145, -10%) with 19.4%
   overlap. **The debiasing method choice is not cosmetic -- it substantially changes
   WHICH content gets flagged as a coverage gap, not just centroid geometry.** Neither
   set has been topicality-validated yet (that needs an LLM-labeling pass like the
   original G1 gate used, which needs llama-server -- deferred to avoid competing with
   job #1's generation for GPU/server time). This is the single most consequential
   open question from this run: the project's "we found N gaps about X" claims are
   currently debiasing-method-dependent, not settled.

## Background jobs in flight (cont'd)

5. **Task #8: CPT retrain + PPL/MCQA eval at 1M-token scale -- IN PROGRESS.**
   - `experiments/priority10_e5_prepare_1m.py` -- DONE (ran synchronously, ~seconds).
     Rebuilt Balinese Arm A/B CPT training sets from priority6's `gen_ban_{A,B}_1m.jsonl`.
     HQ base identical to every prior run (15000 docs, seed=42, 807631 tokens --
     assert-checked). Arm A: 23024 docs / 1,832,626 tokens (55.9% synthetic). Arm B:
     24764 docs / 2,040,291 tokens (60.4% synthetic). Written to
     `exp/cache/e5_data_1m/ban_{A,B}_1m/`, counts in
     `experiments/results/priority10_e5_data_prep_1m.json`. Val set reused unchanged
     from `exp/cache/e5_data/ban_val` (never rebuilt).
   - `experiments/priority11_e5_train_seed_sweep.py` -- LAUNCHED (nohup+disown), log
     `experiments/priority11_e5_train_seed_sweep.log`, progress
     `experiments/results/priority11_e5_1m_seed_sweep.json` (updated after every
     (arm, seed) completes). Trains Balinese Arms A and B from
     `models/Balinese-SmallLM-FilteredAll` at 5 seeds each (42, 123, 7, 2024, 99) --
     same frozen recipe as `exp/e5_run_cpt.sh` (seq_len=512, per_device_batch=2,
     grad_accum=8, 1 epoch). Each checkpoint is deleted immediately after PPL+MCQA
     eval numbers are extracted (disk-safety practice from priority4/4b). Script is
     resumable-by-rerun (skips any (arm,seed) already recorded with both ppl+mmlu in
     the status JSON) -- if killed, just rerun it. A persistent Monitor (task
     `bbevemynd`) is watching the log for DONE/FAILED/ALL RUNS COMPLETE/errors.
   - Arms C/D are NOT retrained (same rationale as priority4: C's data untouched,
     D has no synthetic component) -- existing eval/ban_{C,D} (small-scale) results
     remain the reference points, not a like-for-like comparison at this new scale.
   - Cirebonese is BLOCKED -- no base checkpoint exists on disk for CPT continuation
     (findings.md Section 5). Not attempted.
   - **COMPLETE.** All 10 (arm, seed) runs finished cleanly, no failures, GPU/disk
     back to baseline (952MB GPU, 365GB disk free). Full results + a `significance`
     block (Welch t-test) in `experiments/results/priority11_e5_1m_seed_sweep.json`.
     **Headline finding (reverses the prior small-scale result):**
     - PPL: Arm A mean=34.147 (range 34.044-34.352) vs Arm B mean=33.305 (range
       33.061-33.508) -- **B beats A in all 5/5 seeds, non-overlapping ranges**,
       Welch t-test p=1.55e-5.
     - MMLU: Arm A mean=0.228 (range 0.2229-0.2335) vs Arm B mean=0.2505 (range
       0.2293-0.2845) -- **B beats A in 4/5 seeds** (B_seed7=0.2293 falls into A's
       range), Welch t-test p~0.051 (borderline, driven by that one low B seed).
     - At the old 400-doc/arm scale, priority4b's 2-seed check found the A-vs-B
       ordering itself flipped between seeds (seed-fragile, inconclusive). At this
       1M-token/arm scale with 5 seeds each, the result is now a consistent,
       statistically credible **B > A** finding on both metrics -- i.e. random-
       exemplar generation (Arm B) outperforms gap-guided generation (Arm A) for
       downstream CPT quality, the opposite of what gap-guided targeting was
       hypothesized to deliver. This does NOT mean gap-latent coverage itself is
       wrong/useless (Arm A's exemplar pool is much smaller -- 661 unique ban
       exemplars vs Arm B's 40,000 -- so Arm A likely paid a real diversity/
       repetition cost to stay gap-targeted at this scale); it means the current
       gap-guided generation RECIPE does not yet translate coverage-gap-filling
       into better downstream models at this scale, which is itself an important,
       reportable result -- not a wash.

6. **Task #5: Generate-vs-translate small experiment -- DONE.**
   `experiments/priority12_generate_vs_translate.py` /
   `experiments/results/priority12_generate_vs_translate.json`. Feasibility check
   (facebookresearch/flores FLORES-200 language table, checked directly): Balinese
   (ban_Latn) IS covered by NLLB-200 -- a usable free/local MT path exists. Cirebonese
   is NOT in FLORES-200/NLLB-200 at all -- no dedicated local/free MT path exists for
   it, full stop (consistent with why priority7's discriminator had to use Javanese as
   a grammar proxy). So the experiment ran for Balinese only, CPU-only (avoided GPU
   contention with priority11).
   - Matched design: 150 Arm-B (random-exemplar) generated docs vs. direct NLLB-200
     translation of the EXACT SAME Indonesian source text each was conditioned on.
   - Result: GENERATE pass_rate=100% vs TRANSLATE pass_rate=65.3% (translate failures:
     17 too_short, 32 lang_mismatch, 2 repetition_ratio -- NLLB's Balinese direction is
     itself low-resource and unreliable). Among texts that DO pass, TRANSLATE scores
     higher on the discriminator "human-likeness" proxy (0.3744 vs 0.2548, both far
     below the ~0.92 real-HQ baseline) and distinct-2 (0.9131 vs 0.7952); GENERATE
     nudges SAE-gap coverage slightly more per doc (mean_absolute_increase 0.00148 vs
     0.00106, though both are near-zero at this small N=150, consistent with e4's own
     documented small-N floor effect). Net picture: exemplar-conditioned generation is
     far more RELIABLE (never fails to produce valid, on-language, lexicon-covered
     text) while direct translation, on the minority of inputs where NLLB succeeds at
     all, may read as marginally more natural -- a real reliability-vs-naturalness
     trade-off, not a clean win for either side.

7. **Full-scale gap discovery -- IN PROGRESS, launched in response to the seed-sweep
   result.** Root cause of Arm B beating Arm A (Section 5 above): Arm A's 661-exemplar
   pool got reused ~12.6x per doc across 8,332 generations, vs Arm B's 40,000-exemplar
   pool at ~0.24x -- traced to `exp/e1_embed_cache.py`'s caps
   (CAP_NEIGHBOR_DOCS=15000/605,224 available=2.5%, CAP_BAN_DOCS=15000/262,601=5.7%)
   starving both gap discovery and exemplar sourcing of available data. Real corpus
   sizes checked this run: Indonesian neighbor ~342.5M tokens / 2,784,231 possible
   paragraph chunks; Balinese ~15.3M tokens / 265,215 chunks; Cirebonese ~1.43M tokens
   / 14,803 chunks (already fully used, hard ceiling, corpus is tiny).
   `experiments/priority13_full_scale_gap_discovery.py` -- launched (nohup+disown),
   log `experiments/priority13_full_scale_gap_discovery.log`, progress via a
   persistent Monitor (task `bj6bgpv3w`). Re-embeds ALL 3.06M chunks (no caps) via
   LaBSE (benchmarked ~386 chunks/sec at batch_size=256 on this GPU -- larger batches
   are SLOWER due to padding overhead on variable-length paragraph chunks, do not
   increase batch size further), applies corpus-centroid debiasing (priority8/9's
   method, validated to generalize far better to non-parallel bulk data than the
   original parallel-PCA basis), retrains a fresh SAE (same hyperparams as
   `exp/e1_sae_gap_discovery.py`), reruns gap analysis, and dumps a MUCH larger
   deduped exemplar pool (all gap latents, not just top-15;
   N_EXEMPLARS_PER_LATENT_FULL=30 vs the original pipeline's 10). ETA ~2.2-3h total
   (embedding is the bottleneck; SAE training/gap analysis are fast by comparison).
   Writes `experiments/results/priority13_full_scale_gap_discovery.json` with the key
   number: new exemplar pool sizes for ban/cbn, directly comparable to the current
   661/1303 ceiling.

   **UPDATE: the original script (`priority13_full_scale_gap_discovery.py`) was
   OOM-killed** after ~127 min, right as SAE training began (confirmed via `dmesg`:
   23.6GB RSS on this 23GB-RAM box). Two stacked causes: (1) it held RAW and DEBIASED
   copies of all three embedding arrays simultaneously (~18GB) before even
   concatenating for training; (2) more fundamentally, computing dense SAE activations
   for the full 2,784,231-chunk neighbor pool would have needed a
   (2,784,231 x 6144) float32 array = **~68GB** -- impossible on this box regardless
   of fix (1), since TopKSAE activations are only 32/6144 nonzero per row and were
   being stored densely. The expensive part (chunking + embedding + corpus-centroid
   debiasing, ~2h) had ALREADY completed and saved to disk before the crash --
   confirmed present and correctly sized:
   `exp/cache/emb_{neighbor_ind,target_ban,target_cbn}_full.npy`,
   `exp/cache/chunks_{neighbor_ind,target_ban,target_cbn}_full.json`. No need to
   re-embed.

   Wrote `experiments/priority13b_resume_sae_streaming.py` to resume from those
   cached files: streams the neighbor pool through the SAE in batches (never
   materializes it densely), accumulating only (a) running mass/dead-latent stats and
   (b) a matched_n-sized random subsample per target language for the permutation
   test (same subsampling convention `coverage_gap_analysis` already used
   internally -- just pre-computed instead of implicit), then a second streaming pass
   to pull full-corpus top exemplars for the identified gap latents only (~100-400
   columns, not all 6144) via a per-latent top-K heap. Balinese/Cirebonese targets
   stayed small enough (265,215 / 14,803 chunks) to activate densely without issue --
   only the neighbor pool needed this treatment. Launched (nohup+disown), log
   `experiments/priority13b_resume_sae_streaming.log`, Monitor task `bry4988kp`
   (superseded/stopped the original script's monitor `bj6bgpv3w`, whose log will
   receive no further lines).

   **COMPLETE (after a second OOM recovery).** `priority13b`'s resume also crashed
   (dmesg-confirmed, PID 6685) -- this time inside `coverage_gap_analysis()`'s own
   internals (fancy-index copies `acts_target[t_idx]`/`acts_neighbor[n_idx]` + a
   concatenation, fine at the original 40k-row scale but exploding once Balinese's
   target matrix itself is 265,215 rows dense). Wrote
   `experiments/priority13c_resume_gap_analysis.py`: reused the already-trained/saved
   SAE (`sae_state_full.pt`, no retraining needed) and capped the permutation test's
   null-distribution sample at 40,000 rows/side (same scale the original method
   always used) -- a disclosed statistical-power/memory tradeoff on the significance
   test only, not on what trains the SAE or what counts toward gap-latent ranking
   (neighbor_mass_all/fires still used the full 2,784,231-chunk stream). Completed
   cleanly this time, ~5 min total. Final results in
   `experiments/results/priority13_full_scale_gap_discovery.json`:
   - **Balinese: 151 gap latents** (vs. 78 original small-scale, 106 priority9
     small-scale corpus-centroid) -- **exemplar pool 3,376** (vs. 661, **5.1x**).
   - **Cirebonese: 182 gap latents** (vs. 145 original, 130 priority9 small-scale)
     -- **exemplar pool 4,203** (vs. 1,303, **3.2x**).
   - `dead_latent_rate=0.7378` (up from 0.55 original / 0.61 priority9) -- fixed
     `dict_size=6144` appears increasingly under-utilized as data scale grows; only
     ~1,610 of 6,144 latents are ever alive. Flagged as a real open question, not
     resolved here.
   - Exemplar-text Jaccard overlap vs. both prior small-scale gap-latent sets is
     ~0 (0.0057/0.006 ban, 0/0 cbn) -- expected/mechanical, NOT a red flag: the SAE
     is freshly (differently) trained each time (index identity never transfers, per
     e16/priority9's own established methodology) AND the candidate exemplar pool
     grew ~70x (40k -> 2.78M chunks), so even a stable underlying "gap concept"
     would very likely surface different top-activating source texts. Unlike
     priority9's small-scale-vs-small-scale Jaccard check (which drew from the
     IDENTICAL 40k-chunk pool both times and was therefore a meaningful signal),
     this cross-scale comparison isn't informative about stability one way or the
     other -- don't over-read it.
   - **Reuse-rate implication for Arm A** (the original motivating question): at the
     just-completed 1M-token scale-up, Arm A generated 8,332 docs from a 661-pool
     (~12.6x reuse/exemplar). With the new 3,376-pool, an equally-sized run would
     only need ~2.5x reuse -- a real improvement from EXISTING local data alone, no
     need to source more Indonesian web text yet. Matching Arm B's near-zero-reuse
     regime (~0.24x at 40,000) would need a pool in the ~8,000+ range for a
     similarly-sized generation run -- not yet there, but much closer.

   **On resume (if this one also dies):** check `free -h` for available RAM before
   relaunching, check `ps aux | grep priority13b`, and whether
   `experiments/results/priority13_full_scale_gap_discovery.json` exists (only
   written at the very end). The cached debiased embeddings/chunks on disk (listed
   above) are the expensive, non-reproducible-in-seconds part -- don't delete them.
   If SAE training itself (holds X, ~8.8GB, single materialized array) is still too
   much combined with everything else, the next lever is training on a memory-mapped
   or chunked-epoch version of X rather than a single in-RAM array, or reducing
   BATCH_SIZE (unlikely to be the actual constraint here, X's one-time materialization
   is). Next step once this lands: if the new exemplar pool is large enough to
   support ~1M-token Arm A generation without heavy reuse, regenerate a fresh Arm A
   batch at that scale and compare reuse-rate/diversity/downstream PPL-MMLU against
   this run's Arm B result, closing the loop on whether gap-guided generation can
   actually beat random-exemplar generation once it's no longer diversity-starved. If
   the pool is STILL too small even at full local-corpus scale, that's the signal to
   go source more Indonesian web text, per the user's fallback plan.

8. **Priority 14: fresh Arm A regeneration using the filtered exemplar pools --
   IN PROGRESS.** Closes the loop on the seed-sweep finding (Section 5): with the
   diversity-audited, filtered pools (priority13f: ban=625,432 / cbn=840,254, vs the
   original 661/1,303), does gap-guided generation stop losing to random-exemplar
   generation once it's no longer diversity-starved (~12.6x/~14x reuse -> ~1.9%/1.5%)?
   - `exp/e2_generate.py` was edited: `load_pool()`'s Arm A path now reads
     `gap_exemplar_pool_{lang_code}{E2_ARM_A_POOL_SUFFIX}.json`
     (`E2_ARM_A_POOL_SUFFIX` env var, default `""` = unchanged old behavior for any
     other caller). This run sets it to `_filtered`.
   - llama-server was restarted (it had been stopped for the CPT training run) --
     same production config, `-np 24`, port 8080, log
     `experiments/llama_server_production_restart.log`.
   - `experiments/priority14_generate_arm_a_filtered.py` -- launched (nohup+disown),
     log `experiments/priority14_generate_arm_a_filtered.log`, Monitor task
     `brktsv9am`. Deliberately NOT additive on the old `gen_ban_A_1m.jsonl` base
     (that base was 100% generated from the old undersized pool) -- a clean,
     from-scratch corpus. Single-batch per language (pool sizes now vastly exceed
     any plausible request, no need for priority6's multi-batch pool-cycling).
     Requests: ban=12,000, cbn=13,000 (generous vs. Arm B's final 9,764/8,587 docs,
     accounts for pass-rate attrition). ETA ~9-10h at the established ~42.7 docs/min
     throughput (25,000 total requests).
   - Writes `exp/cache/gen_{ban,cbn}_A_filtered_v1.jsonl` and
     `experiments/results/priority14_generate_arm_a_filtered.json`.
   - **Next step once generation completes:** stop llama-server, adapt
     priority10_e5_prepare_1m.py/priority11_e5_train_seed_sweep.py (or new
     priority15/16 scripts) to build CPT data from the new `gen_ban_A_filtered_v1`
     corpus and run the SAME 5-seed sweep methodology used for the existing
     A-vs-B comparison, to get a final, matched, apples-to-apples verdict.
   - **COMPLETE.** ban/A: 11,603/12,000 passing (96.7%), 1,485,646 tokens. cbn/A:
     10,236/13,000 passing (78.7%), 1,169,937 tokens. Both exceed Arm B's reference
     token scale. Reuse rates: ~1.9%/1.6% (vs. old pool's 18.15x/9.98x) -- the
     diversity-starvation problem is resolved.
   - `priority15_e5_prepare_filtered.py` + `priority16_train_seed_sweep_filtered.py`
     built CPT data and ran the SAME 5-seed sweep as priority11, for Balinese Arm A
     only (Cirebonese CPT still blocked, no base checkpoint). Results in
     `experiments/results/priority16_e5_filtered_seed_sweep.json`.
   - **FINAL RESULT (closes the loop this whole workstream was chasing):**
     | | PPL mean | MMLU mean |
     |---|---|---|
     | Arm A, old undersized pool (661) | 34.147 | 0.2280 |
     | **Arm A, filtered full-scale pool (625,432)** | **33.978** | **0.2471** |
     | Arm B, random exemplar (40,000) | 33.305 | 0.2505 |
     - New Arm A vs old Arm A: MMLU significantly improved (Welch p=0.025); PPL
       improved but borderline (p=0.067). The exemplar-pool fix had a real, mostly-
       MMLU-driven effect.
     - New Arm A vs Arm B: **MMLU gap fully closed** (p=0.77, statistically
       indistinguishable) -- the original seed-sweep's Arm-A-loses-on-MMLU finding
       was indeed a diversity-starvation artifact, not a fundamental flaw in gap-
       guided targeting. **PPL gap persists and is still highly significant**
       (p=0.00013) -- Arm B remains clearly better on PPL even with Arm A's pool
       fixed.
     - **Working hypothesis for the residual PPL gap (not yet tested):** gap-guided
       generation targets content that is BY DESIGN under-represented in existing
       Balinese HQ text -- so its output plausibly has a systematically different
       distribution from the generic HQ validation set PPL is measured against,
       while Arm B's broad random-topic sampling naturally resembles that
       distribution more closely. If true, PPL-vs-generic-HQ-val may simply be the
       wrong lens for judging gap-filling generation quality (MMLU, which tests
       actual knowledge, may be the more relevant metric for this arm) -- flagged
       as the natural next question, not resolved this run.

9. **Priority 17: Balinese "HQ-only, full corpus" baseline -- COMPLETE.**
   **Result: ppl_mean=28.682 (range 28.327-29.118), mmlu_mean=0.2212 (range
   0.2081-0.2505)** -- vs. Arm A filtered (33.978 / 0.2471) and Arm B (33.305 /
   0.2505). PPL differences are HUGE and highly significant (p<1e-7 both
   comparisons, non-overlapping ranges): 13.5x more real data (807,631->~10.9M
   tokens) drops PPL by ~5 points, dwarfing the ~0.7-point spread between synthetic
   arms. Confirms the user's intuition that the synthetic-arm PPL differences are a
   second-order effect next to real-data scale. **BUT MMLU goes the OTHER way** --
   both synthetic arms significantly beat HQ-full-only on MMLU (p=0.027 vs Arm A,
   p=0.045 vs Arm B) despite losing badly on PPL. Genuine divergence between raw
   fluency and knowledge-task performance -- not yet explained, flagged as the
   natural next question (e.g. does synthetic data ON TOP OF the full HQ corpus,
   not instead of the capped 15K subset, get both wins?). Full stats in
   `experiments/results/priority17_e5_hq_full_seed_sweep.json`'s
   `final_comparison` block. Per
   user's request to contextualize whether the ~33-34 PPL range seen across
   Arms A/B/D (all sharing a deliberately-capped 15,000-doc/807,631-token HQ base) is
   meaningfully different or just noise at this scale, and how much headroom more
   REAL data would give vs. synthetic augmentation. Same base checkpoint/recipe as
   every other arm, but trains on the FULL local Balinese HQ corpus (196,404 docs,
   ~10.9-12.6M tokens, `dataset/cpt/bali_hq_no_val`) with NO synthetic data, 5-seed
   sweep for parity with priority11/16. `experiments/priority17_e5_train_hq_only_full.py`,
   log `experiments/priority17_e5_train_hq_only_full.log`, Monitor `bxw1iwso4`.
   Results -> `experiments/results/priority17_e5_hq_full_seed_sweep.json`.

10. **Priority 18: first-ever Cirebonese base checkpoint, from scratch -- QUEUED
    (tokenizer done, training blocked on priority17's GPU use).** Per user's
    explicit suggestion (given no Cirebonese base checkpoint has ever existed in
    this project) to leverage Javanese HQ data as augmentation, since Cirebonese is
    widely considered a Javanese dialect (same rationale priority7's discriminator
    already used). User chose "moderate ~10x" mixing among 3 presented options: full
    Cirebonese HQ (1,605 docs, ~999K tokens) + a 10x Javanese HQ subsample (150,033
    of 729,250 available docs, ~9.99M tokens) -> combined 151,638-doc corpus,
    cbn_share=9.1%. Architecture matches the established recipe (LLaMA, dim=768,
    n_layers=16, n_heads=12, vocab_size=32000). Tokenizer already trained (fresh BPE,
    16s) -> `models/Cirebonese-SmallLM-JavMix10x`. Model training (5 epochs, single
    seed=42 -- exploratory, not a 5-seed sweep given the much higher per-run cost of
    from-scratch training) will launch automatically once priority17 finishes (GPU
    exclusivity, D013 rule). PPL-only eval -- no Cirebonese MCQA/MMLU dataset exists
    anywhere in this project, a real limitation, not worked around.
    `experiments/priority18_cirebonese_from_scratch.py` (stages: prep/tokenizer done;
    `--stage train` then `--stage eval`, or just rerun with `--stage all` which
    skips already-done stages via existence checks). Writes
    `experiments/results/priority18_cirebonese_from_scratch.json`.
    **On resume**: check `models/Cirebonese-SmallLM-JavMix10x/tokenizer.json` exists
    (prep+tokenizer done if so) and whether `train_results.json` exists in that same
    dir (training done if so). If training was interrupted mid-run, rerun with
    `--stage train` (train.py's own checkpoint dirs under the output dir allow
    `--resume_from_checkpoint`, though this driver doesn't pass that flag by
    default -- add it manually if resuming a killed run rather than restarting from
    epoch 0).

## Not started this run (still queued, per findings.md Section 7 + user's priorities)

- Wiring `discriminator_cirebonese.pkl` into the actual generation filter.
- Stage A E6/E7 (PLAN2.md, the largest deferred item, unchanged).

## Environment notes

- llama-server: running at `-np 16`, port 8080, log
  `experiments/llama_server_scaleup.log`. Needs to be stopped before any CPT/training
  step (GPU contention), same standing rule as the rest of this project.
- Disk: 370GB free as of this run's start (was 587G used/1007G total) -- not the
  binding constraint it was in ralph's earlier phases.
- GPU: RTX 4060 Ti 16GB, ~4GB used by llama-server at np=16, plenty of headroom;
  discriminator training and the debiasing ablation both ran/run concurrently with
  generation without issue (small models: e5-base, LaBSE).
