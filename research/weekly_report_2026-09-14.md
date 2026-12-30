# Weekly Progress Report — 14 Sep 2026

**Topic:** Scaling synthetic data for low-resource languages (Balinese `ban`, Cirebonese `cbn`)

---

## 1. Key findings

### Synthetic data generation

- **Fine-tuning the generator matters most.** Continued pretraining (CPT) of the generator on target-language text closes about 35% of the vocabulary gap between synthetic and real text. The best decoding setting closes only about 2%.
- **Chosen generator: Llama-SEA-LION-v3-8B, fine-tuned, for both languages.**
  - **Cirebonese:** it beats fine-tuned Qwen3-4B and fine-tuned Gemma-SEA-LION-v4.5. Gemma uses more Cirebonese words, but it also uses 4× more Javanese words, so its output is less pure.
  - **Balinese:** both fine-tuned models reach about 4× the vocabulary coverage of the untuned models. Llama-SEA-LION wins at every data size. It is the first synthetic Balinese data that matches real text on vocabulary coverage of the test set.
- **Decoding settings (top-p, min-p, penalties) do not fix the thin vocabulary.** A frequency penalty does cut broken, repetitive outputs by 5×.
- **Latent-conditioned prompts do not help.** Adding SAE "gap" topics to the prompt hurts Balinese (-73% word types) and has no effect on Cirebonese. What matters is concrete content in the prompt, such as example passages.
- **Prompt setup:** Balinese works best with real passages only, without parallel sentence pairs. Cirebonese keeps 4 parallel pairs.
- **The data holds its quality at scale.** The new Cirebonese 100M-token dataset matches the earlier 25M dataset on vocabulary coverage and language purity.

### Data filtering

- **Filter strictness barely matters.** For Cirebonese, the four filter levels differ by less than 1 perplexity point. Switching the generator (Qwen → Llama-SEA-LION) gains about 4 points.
- **No quality score has yet been shown to pick better training data.** Five scores were tested against real training runs, and none passed. The filter's keep rate should not be read as a quality signal.
- **Language ID is not enough for Cirebonese.** Language ID tools accept fluent Javanese as Cirebonese. We now use a discriminative lexicon score (`s_disc`) to separate Cirebonese from Javanese and Indonesian.

### Training with data mixtures

- **Real + synthetic beats real-only on unseen text, and the gap grows with model size** (Balinese, 3 seeds). Repeating real data 4× is the useful limit. Past that, the model memorises the training data and does worse on unseen text.
- **More synthetic data is not automatically better.** The number of *unique real tokens* the model sees best predicts the result. Adding synthetic data dilutes the real data, and repeating real data does not replace fresh real data.
- **Cirebonese (only 1.05M real tokens):** with a small 2M synthetic budget, no mixture beat real-only (113.1 perplexity).
- **Early result from the new 100M Cirebonese data (seed 42 only):**

  | Mix (1.05M real + synthetic) | Perplexity on unseen text (lower is better) |
  |---|---|
  | Real only | 113.6 |
  | + 2M synthetic | 113.4 |
  | + 6M synthetic | 113.9 |
  | + 20M synthetic | 108.5 |
  | **+ 60M synthetic** | **93.2** |

  The 20M and 60M mixes are the first Cirebonese mixtures to clearly beat real-only, and the gain grows with more synthetic data. This is one seed, and bigger mixes also train for many more steps (60M: 3,489 steps vs 68 for real-only), so treat it as provisional until seeds 43 and 44 finish and we compare at matched steps.

---

## 2. Data status

Sizes are **words** (counted by splitting on spaces) and documents. "Tokens" are the generator's estimate (about 4 characters per token), so 100M tokens is about 52M words.

### Real data (target languages)

| Language | Dataset | Docs | Words | Notes |
|---|---|---|---|---|
| Balinese | `cpt/ban_clean_v6_train` | 145K | 8.2M | main real corpus, ~13–14M training tokens |
| Cirebonese | `cpt/cbn_train_disjoint` | 3.2K | 0.63M | real part of the scaling mixes (1.05M tokens) |
| Cirebonese | Tier A + Tier B (`cbn_clean_v3`, `cbn_tierB`) | 10K | 0.8M | used to fine-tune the generator (2.9M tokens) |
| Minangkabau | `clean/min` | 120K | 10.1M | ready |
| Acehnese | `clean/ace` | 95K | 5.0M | ready |
| Buginese | `clean/bug` | 20K | 1.0M | ready (small) |
| Makassarese | `clean/mak` | 119 | 0.2M | too small, dropped |

### Neighbour / support data

| Dataset | Size | Notes |
|---|---|---|
| Javanese `cpt/jav_clean_v3` | 650K docs, 17.4M words | neighbour for Cirebonese and Balinese |
| Indonesian raw | 58 GB | neighbour for Minangkabau; also used for the language screen |
| Parallel data (`parallel/2lang`, `3lang`) | 6.2 GB | bilingual/trilingual sentence pairs |

### Synthetic data

| Language | Dataset | Generator | Docs (after filter) | Words | Status |
|---|---|---|---|---|---|
| Cirebonese | `cbn_100M_llamasealion` | Llama-SEA-LION-8B, fine-tuned | 278K (of 304K) | 52.3M | **done** (100M tokens) |
| Cirebonese | `cbn_25M_sealion` / `cbn_25M_tuned` | Llama-SEA-LION / Qwen3-4B, fine-tuned | — | — | older 25M runs, superseded |
| Balinese | `ban_100M_real2` | previous untuned generator | 875K | 52.1M | done, but lower vocabulary coverage |
| Balinese | `ban_6p7M_llamatuned` (local) | Llama-SEA-LION-8B, fine-tuned | 17.7K (of 19K) | 3.6M | done |
| Balinese | new 100M run (taco + apple) | Llama-SEA-LION-8B, fine-tuned | — | — | **~2% of the remaining ~98M**, about 30 h left |

### Evaluation sets (unseen text, checked for overlap with training data)

| Language | Dataset | Docs | Words |
|---|---|---|---|
| Balinese | `eval/ban/nusax_test_clean` | 400 | 9.4K |
| Cirebonese | `eval/cbn/ood_clean_v2` | 400 | 40.7K |
| Minangkabau | `eval/min/ood_clean` | 645 | 7.5K |
| Acehnese | `eval/ace/ood_clean` | 653 | 7.9K |
| Buginese | `eval/bug/ood_clean` | 2,173 | 39.3K |

---

## 3. Currently running

| Experiment | Where | Status |
|---|---|---|
| Balinese 100M synthetic generation, split across two servers | taco (4 GPUs) + apple (7 GPUs) | about 2% done, 0 errors, about 30 h left |
| Cirebonese scaling experiment (real + 0/2/6/20/60M synthetic, 3 seeds) | local GPU | seed 42 done; seed 43 running (real-only and 2M done); seed 44 next |

**Infrastructure this week:**
- Set up the new server **apple** (8× RTX 2080 Ti): container, NAS mount, llama.cpp, Python environment. GPU 6 looks faulty and is excluded for now.
- Cleaned up disk space on taco and the NAS.

---

## 4. Next steps

### Short term
1. **Finish the Cirebonese scaling runs** (all 3 seeds). Compare at matched training steps and at best-over-run to confirm whether the 20M result holds.
2. **Merge the Balinese 100M dataset** from both servers, and check that no prompt was generated twice.
3. **Balinese training scaling curve** on the new 100M data: real + {6.7, 25, 50, 100}M synthetic, compared at matched steps.

### More scaling with different data mixtures
- Vary the **real-to-synthetic ratio**, not just the synthetic amount.
- Test **larger models**, where synthetic data is expected to matter more.
- Test **adding neighbour-language data** (e.g. Javanese for Cirebonese). Earlier, one real neighbour token was worth about 42 synthetic tokens.
- Compare **ways of adding data**: simple mixing, staged training, and model merging.

### Language expansion
- **Ready:** Minangkabau (`min`), Acehnese (`ace`) and Buginese (`bug`). Corpora are pulled and cleaned, and test sets are built and checked for overlap with training data.
- **Dropped:** Makassarese (`mak`) has too little data (about 6 MB). Banjarese (`bjn`) is a possible replacement.
- **Planned:** a "language distance" experiment on 4 languages × 4 mixtures (real / + neighbour / + synthetic / + both). It asks how much neighbour-language and synthetic data help as languages become less related.
- Generator fine-tuning and generation for the new languages will reuse the recipe above: CPT the generator, then generate with the chosen prompt setup.
