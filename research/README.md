# `research/` — the workspace state

One place to see what exists, what is decided, and what to do next, without
reconstructing it from 166 result files and a 1,773-line findings document.

## The split that makes this work

| | source | who writes it | goes stale? |
|---|---|---|---|
| **facts** | `state.json` | `scan.py`, from disk | no — rescan |
| **judgement** | `registry/*.yaml` | you | yes — `status.py check` catches it |

Row counts, byte sizes, parameter counts, optimizer steps and losses are never
typed by hand. They are read from `state.json`, `config.json`, the safetensors
header and `trainer_state.json`. What a dataset is *for*, why a model was
trained, whether a task is blocked — that is judgement, it lives in YAML, and it
is the part worth writing carefully.

## Daily use

```bash
python research/status.py next        # what can I start right now
python research/status.py board       # everything, grouped by lane
python research/status.py data        # what corpora exist, per language
python research/status.py models      # what was trained, on what mixture
python research/status.py decisions   # what is still undecided
python research/status.py findings    # established / provisional / retracted
python research/status.py check       # where the registry and disk disagree
python research/status.py             # all of the above
```

## After anything changes on disk

```bash
python research/scan.py && python research/build_dashboard.py
```

`scan.py` takes ~2 minutes warm, longer on a cold page cache. It memory-maps
datasets rather than reading them and takes parameter counts from the
safetensors header, so it never reads the 156 GB.

## Editing the registry

Five files, each with one job:

- `tasks.yaml` — the board. `status`, `lane`, `blocked_by`, `evidence`.
  **`lane` is the concurrency unit:** `gpu` and `cpu-net` tasks run at the same
  time; two `gpu` tasks do not. That is what `status.py next` groups by.
  **`evidence` must point at the file that proves a `done`.** A done task with
  no evidence gets re-litigated in three months; `check` fails on it.
- `decisions.yaml` — open questions. `recommended` means a reason is on record
  but nothing is confirmed; treat it as provisional in writing. `decided`
  entries carry `decided_on`, `because`, and often `reverses_if`, so a later
  change of mind is visible rather than silent.
- `findings.yaml` — durable claims with `established` / `provisional` / `open` /
  `retracted`. **Retracted findings are kept on purpose.** Three headline
  conclusions here inverted when the eval ruler changed from in-distribution to
  out-of-distribution perplexity; deleting them is how they get re-derived.
- `datasets.yaml` — rules, not an inventory. Role and language are inferred from
  the path, so a new dataset appears on the board the moment it is written. Add
  an `override` only when a rule is wrong, or when there is something a user
  must know before loading it (`warn:` renders as a red banner).
- `models.yaml` — purpose and **data mixture, in order, with the multiplier**.
  This is the field that is impossible to reconstruct later and the one that
  keeps being reconstructed from memory.

## What `check` catches

Run it after every registry edit; it is what keeps the two halves honest.

- a dataset on disk that no role rule matches
- an override pointing at a path that no longer exists
- a model on disk with no entry in `models.yaml` (and the reverse)
- `blocked_by` naming a task id that does not exist
- an `evidence` path that does not exist
- a task marked `done` with no evidence at all

It found two real errors on its first run: an unannotated two-stage Balinese
model, and the G0 "strong" run being recorded everywhere as **176 steps** when
`trainer_state.json` says 1,408 — 176 is steps *per epoch*, and the run went
eight epochs with eval loss degrading at every boundary. That correction
changes what task S1.1 has to match.

## Known limits, so nobody quotes them wrongly

- **Token counts are estimates.** `est_tokens` is `bytes / 3.6`, measured on
  `ban_16k`, and includes non-text columns. It is a planning aid. Never put one
  in a paper — tokenize properly. (A 32-row sampled estimator was tried first
  and put two datasets with identical bytes-per-row 75% apart; bytes are exact,
  sampling was not.)
- **JSONL row counts are estimated** from mean line length. `synthetic_data/`
  alone is 8,354 files and 84 GB; counting every line meant reading all 84 GB.
- **Tokenizer units differ between stages.** Generation budgets are counted in
  the generator's tokenizer, training budgets in the training tokenizer. The
  0.641 ratio on record is a gpt-oss measurement and is wrong for every other
  generator (finding F8).
