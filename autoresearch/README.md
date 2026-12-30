# Autoresearch: SAE Coverage-Gap-Guided Synthetic Data for Low-Resource Languages

Writing-driven autonomous research harness, adapted from
[writing-driven-autoresearch](https://github.com/happyhappy-jun/writing-driven-autoresearch).

**Core principle: write the paper first, then make it true.** The report is drafted
complete on day one with every number wrapped in a placeholder. Experiments exist to
verify claims, not to discover what to claim. The report must be submittable at every
moment, even mid-pivot.

## Layout

```
autoresearch/
  PLAN.md                  # Pre-committed research plan with gates & pivot branches
  writing-guidelines.md    # Placeholder system + integrity + style rules
  prompts/
    master.md              # Role: clock, gates, go/no-go decisions
    experiment.md          # Role: runs experiments, emits result JSONs
    writing.md             # Role: owns report.md, resolves placeholders
  ralph/                   # Shared run state (the write-ahead log)
    STATUS.md              # Current status, updated every cycle
    DECISIONS.md           # Timestamped decisions with reasoning
    PH-LEDGER.md           # Maps every placeholder key -> backing JSON
    results/*.json         # Source of truth for every measured number
  report/
    report.md              # The paper (markdown)
  tools/
    verify_phm.py          # Every [PHM:...] must map to a results JSON key
    audit.sh               # Fails if any [PH:...] survives to "final" status
  exp/                     # Experiment code written during the run
```

## Running / resuming

The run is executed by a Claude agent (Sonnet) given `prompts/master.md` as its brief.
All state lives in `ralph/` and `report/`, so the run is resumable: relaunch the agent
with the same brief and it continues from `STATUS.md` + `DECISIONS.md`.

Environment: repo root `/home/haznitrama/scale-resources`, python via `.venv_new`
(torch 2.6 cu124, CUDA on RTX 4060 Ti 16GB), API keys in `.env`
(OPENAI_API_KEY, OPENROUTER_API_KEY, HF_TOKEN).

## Honesty constraints (do not move)

1. Every number in the report is `[PH:key|guess]` (invented) or `[PHM:key|value]`
   (measured, backed by `ralph/results/*.json`). No naked numbers until final unwrap.
2. `tools/verify_phm.py` must pass before any status is declared "green".
3. Negative results are reported as negative results. Pivots change the narrative,
   never the evidence.
4. User feedback may reshape direction; it may never weaken verification.
