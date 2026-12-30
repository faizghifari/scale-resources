# Weekly Progress Report — 28 Sep 2026

**Topic:** Scaling synthetic data for low-resource languages (Balinese `ban`, Cirebonese `cbn`)

## 1. Findings this week

**Synthetic data is what makes extra compute usable (F88, Balinese, 1 seed).**
Perplexity on unseen text (`nusax_test_clean`), each cell trained one epoch:

| Recipe | Tokens | Result |
|---|---|---|
| No adaptation (base) | — | 356.9 |
| Real ×1 | 14.3M | 211.0 |
| Real ×2 | 28.7M | 247.0 |
| Real ×4 | 57.4M | 367.3 |
| Real + 6.7M synthetic | 21.1M | 203.7 |
| **Real + 25M synthetic** | 39.4M | **201.3** |
| Real + 50M synthetic | 64.4M | 201.6 |
| Real + 100M synthetic | 114.3M | 203.8 |

- Repeating the real corpus to the same step count **collapses** — real ×4 ends worse than no adaptation. Mixtures do not.
- The curve is **flat from 6.7M to 100M**: quantity barely matters once some synthetic exists. ~25M is the efficient point.
- **Method trap recorded:** each cell ran a cosine schedule over its own step count, so comparing cells mid-run mixes in different learning rates. Only completed runs are comparable.

**Corpus quality does not predict training value (again).** The new Balinese corpus improved eval-vocabulary coverage 0.531 → 0.635 (real: 0.722) yet trained to the same floor. Sixth instrument to fail this test.

**The web-sourced exemplar pool is production-grade (F87, resolved).** 15,000-doc comparison, new vs old pool: coverage identical (+0.0004), keep rate and s_disc slightly better, marker ratio ~9% lower (interval barely excludes zero). Web spam was the one new defect: gambling 6.8% of raw new exemplars vs 0.13% in the Wikipedia-sourced pool — removed by a new filter stage.

## 2. Data status

| Corpus | Prompt source | Docs | Tokens |
|---|---|---|---|
| cbn_277M_llamasealion | SAE gap pool, Wikipedia-ish Indonesian | 769,123 | 254.0M |
| cbn_ext1_llamasealion | SAE gap pool, FineWeb-2 web Indonesian | 816,356 | 269.2M |
| ban_107M_llamatuned | SAE gap pool, Wikipedia-ish | 282,483 | 100.5M |

**Cirebonese: 523M filtered tokens** (1.73M prompts, all consumed, zero reuse verified).
**Balinese: 100.5M**, growing (below). Superseded: `ban_100M_real2` (93.3M, older untuned generator).

## 3. Running now

| Job | Where | Status |
|---|---|---|
| Balinese generation, taco's 68,357 prompts (current pool) | taco, 4 GPUs | **done 22 Sep**: 68,357 docs, 24.3M tokens, 0 errors |
| Balinese generation, taco's share of the NEW pool | taco, 4 GPUs | **running**: 29,500 docs, 10.5M tokens, 17.5% of a 60M target, 1,185 ch/s, 0 errors |
| Balinese generation, remaining 256,339 prompts | apple (7 GPUs) + stew (8 GPUs) | **restarted 28 Sep 11:49 UTC** after a SECOND reboot. apple resumed from 5,000 prompts, stew from zero; 7/7 and 8/8 servers up, 0 errors. Adds ~84M tokens → ~209M total |
| Balinese exemplar-pool extension | this host | **done**: 796,288 new exemplars from FineWeb-2, after web-spam filtering |

**Reboots are recurring, and are now handled automatically.** apple and stew rebooted together twice in eight days — 20 Sep 22:36/22:37 and 28 Sep ~03:23 UTC — while taco (up 22 days) was untouched. These are shared machines running other tenants' containers, so the maintenance window is not ours to control and any multi-day run will be interrupted. A detached `docker exec -d` run does not survive it: the container returns under its restart policy, the run inside does not, and it fails silently.

Two fixes are in place:

* **A keep-alive guard** on apple and stew (`~/bin/faiz-gen-guard.sh`, user crontab, every 10 min) relaunches the run after a reboot or crash and advances it from the current pool to the ext1 pool. Resuming is safe — generation resumes by completed prompt index and counts tokens already on disk toward the target, so nothing is regenerated. It also replaces the old chain script, which was itself a detached process that died the same way.
* **A watcher** that alerts on a progress STALL, not only on failure. Silence is not health: this is what caught the 28 Sep recurrence.

Cost of the two incidents: about a week on the first, ~8 h on the second.

## 4. Next steps

1. **Pull and verify the three Balinese halves** when apple and stew finish, check prompt disjointness, filter, merge.
2. **Generate from the new Balinese pool** (~796K prompts ≈ 265M tokens, ~60 GPU-hours) to bring Balinese level with Cirebonese at ~500M.
3. **Cirebonese mixture grid at 200M and 400M fresh synthetic** — the question the earlier grid could not answer (it had 96M and had to repeat it). Use a fixed `max_steps` shared across cells to avoid the schedule trap.
4. **Language expansion** (min, ace, bug) still queued; note ace/bug corpora are 45–50% Bible text and ~20% of the ace corpus was romanized Korean — both need screening before use.
