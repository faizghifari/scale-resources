# Experiment plan: S4 distance gradient + synthetic exchange rate (written 2026-12-29)

## Objective
Find out, for five Indonesian regional languages, **when synthetic text in the target language helps a small language model, and how much it is worth compared with real text in a related "neighbour" language** (Indonesian; Javanese for Cirebonese).

## Why now
- ~2.4B filtered synthetic tokens exist (ban 469M, cbn 521M, min 486M, ace 452M, bug 488M est.), none trained on for min/ace/bug.
- What is known comes from two languages, with different recipes:
  - Balinese CPT (F88, S120): real + synthetic beats repeating real; flat from 6.7M to 100M synthetic.
  - Cirebonese from-scratch (F86, S119): synthetic 595 -> 67 ppl, + Javanese -> 59; they stack.
- F1 ("a neighbour token is worth ~42 synthetic tokens") was measured with Javanese-language "synthetic"; F86 says it must be re-measured.
- S4 (4 languages x 4 cells) is the registry's next runnable task and it gates papers W1 and the S6 tracks.

## Research questions
- Q1. Does the neighbour-language gain shrink as the language gets further from Indonesian? Pre-registered order of gain: min > cbn > ban > bug > ace.
- Q2. Does synthetic target-language data help every language, and is the gain largest where real data is scarce or the neighbour is far?
- Q3. Do synthetic and neighbour data stack (S119 found they do for cbn), and is a mix better than either alone at the same compute?
- Q4. Exchange rate: how many synthetic tokens equal one neighbour token? Does more than 100M synthetic still help?
- Q5. Are the gaps in Q1-Q2 driven by language distance, or by the 6x difference in real-data size between languages?

## Fixed recipe (all of E1-E4)
- Model: from scratch, GPT-2 size 125.6M (S119 recipe): seq 512, lr 6e-4, cosine, 1 epoch, fp16, early stopping off.
- Tokenizer: per language 16k (tokenizers_v8 min/ace/bug_16k, ban_16k, cbn_only_16k).
- Real data repeated x4 (the measured repetition cap): min_real_v6 28.6M est tok, bug_real_v6 13.4M, ban_clean_v6 14.3M, ace_real_v7 4.8M, cbn_train_disjoint 1.0M.
- Synthetic: dataset/synthetic_clean (leak-filtered) prefixes, nested so every budget is a prefix of the next.
- Neighbour: Indonesian from FineWeb-2 ind_Latn / id_hq_data_dedup_filtered, disjoint from the docs the generators used as exemplars. cbn: jav_cpt (34M, all there is).
- Seeds: 3 (42/43/44) for grid cells, 1 for curve points.
- Token budgets counted in the TRAINING tokenizer (token-budget mismatch lesson), not chars/4.

## Evaluation
- Primary: OOD perplexity on the clean floor per language (ban nusax_test_clean, cbn ood_clean_v2, min ood_clean_v2, ace ood_clean, bug ood_clean).
  Cross-language comparison uses the RELATIVE gain, log(ppl_R4 / ppl_cell), and bits-per-byte, never raw ppl.
- 95% bootstrap CI over eval documents per checkpoint (floors are small: min/ace ~50K chars).
- Per-source breakdown (FLORES+ vs NusaX).
- Secondary, never used to decide: in-distribution val ppl and the OOD/in-dist ratio (memorisation check).
- A difference counts as real if it exceeds 3x the pooled seed sd AND the bootstrap CIs do not overlap.

## E0. Preparation and checks (~1 day, mostly CPU, on taco where possible)
1. Measure real/synthetic/neighbour token counts in each 16k tokenizer.
2. Build mixes from the cleaned corpora (old ban107_mix_* contain leaked docs; do not reuse).
3. Decontaminate synthetic + neighbour against every eval floor by word 10-gram; ALSO drop Indonesian docs that overlap FLORES+ ind and NusaX ind (the floors are translations of these).
4. Confirm the neighbour Indonesian is disjoint from the generator exemplar pools (else +S and +N share content).
5. Distance metrics, frozen before any training:
   (a) bits-per-byte of Indonesian-SmallLM-Reference10M on each floor (primary),
   (b) word-type overlap of each floor with Indonesian,
   (c) Indonesian-over-gold compression ratio of each 16k tokenizer.
6. Upload compressed slices (~1 GB xz; local->taco ~100-130 KB/s, so ~3 h), md5-verify; smoke-test the S119 harness on taco with the new tokenizers.
Answers: are the inputs clean, matched and leak-free; where each language sits on the distance axis.

## E1. Main grid: 5 languages x 4 cells x 3 seeds
Cells (X = 100M added training tokens; cbn X = 34M, its whole Javanese supply):
- R4: real x4 (floor)
- R4+N: + X neighbour
- R4+S: + X synthetic
- R4+S+N: + X synthetic + X neighbour (additive, as in S119)
cbn is rerun on the leak-filtered corpus so all five languages come from one harness.
Answers Q1 (gain of +N by distance), Q2 (gain of +S per language), Q3 (stacking).

## E2. Equal-compute mix: 4 languages x 1 cell x 3 seeds
- R4+(S/2+N/2): 50M synthetic + 50M neighbour, same total tokens as R4+S and R4+N.
Answers Q3 without the compute confound in E1's additive cell: is a mix better than the better single source at equal cost?

## E3. Dose curves and exchange rate: 5 languages, 1 seed
- Synthetic: R4 + {10, 25, 50, 100*, 200}M (100 from E1; cbn {10, 25, 34*, 100, 200}).
- Neighbour: R4 + {10, 25, 100*}M (cbn {10, 25, 34*}).
- Exchange rate = neighbour tokens / synthetic tokens needed for the same ppl, read off the two curves by interpolation.
Answers Q4: the re-measured F1, per language; whether the Balinese "flat after 25M" holds from scratch and beyond 100M (the cost-efficient synthetic budget per language).

## E4. Real-size control: Minangkabau cut to Acehnese size, 4 cells x 3 seeds
- min_real_v6 subsampled to 4.8M (= ace), then the E1 cells.
Answers Q5: if min's gains move toward ace's when its real data shrinks, the E1 pattern is about data size, not distance.

## E5. Conditional: CPT from an Indonesian-knowing base (S6b), after E1-E3
- Real vs real + 25M (or the E3 efficient budget) synthetic, 3 seeds, per language.
- Base is a user decision: Gemma-3-270m / Qwen3-0.6B (LoRA or full FT within 11 GB fp16) / a SEA-LION model.
Answers: does synthetic data still pay once the model already knows Indonesian, the setting most likely to ship.

## Compute (taco, 8x RTX 2080 Ti, ~19k tok/s per GPU measured in S119)
- E1 ~7.7B tok + cbn ~0.5B -> ~120 GPU-h
- E2 ~1.9B -> ~28 GPU-h
- E3 ~2.7B -> ~40 GPU-h
- E4 ~1.4B -> ~21 GPU-h
- Total ~210 GPU-h, ~27 h on all 8 GPUs (+ eval and restarts: plan 2 days). E5 sized later.

## Reading the results
- +N gain falls with distance (order holds, or rank correlation strongly positive, n = 5): neighbour transfer is distance-limited; for far languages synthetic is the main lever. Paper W1 headline.
- +N gain flat across languages: Indonesian helps generically (more tokens of anything nearby); distance is not the story.
- +S beats R4 everywhere: synthetic is a general lever; take E3's efficient budget into every later recipe.
- +S fails for one language: check that corpus (purity, Bible share, leak residue) before blaming the method.
- +S+N > both single sources (and E2 mix beats the best single cell at equal compute): ship mixes.
- Exchange rate near 1 (vs the old 42): F1 was a Javanese-transfer artifact; retire it.
- E4 shows the gap tracks real-data size: report size and distance together, add a size axis before W1.

## Known limits
- One model size, one epoch, one seed on curve points.
- Five languages is a descriptive gradient, not a significance test (the exact pre-registered order of 5 has p = 1/120).
- Cirebonese uses Javanese as neighbour and a smaller X.
- Eval floors are small, and part FLORES (translated) text.
- Leak removal is a lower bound (~0.05% residue).
