# Writing Guidelines

## The report

`report/report.md` is a short paper in markdown (~4 pages equivalent): Abstract,
Introduction, Related Work (brief; cite prior workspace research as "prior work"),
Method, Experimental Setup, Results, Analysis, Limitations, Conclusion. Tables in
GitHub markdown. It must be **complete and internally consistent at all times** — a
reader must never see a half-written section. Draft it fully in cycle 0 with
placeholders everywhere a number will go.

## Placeholder system

- `[PH:key|guess]` — invented value. A guess written before measurement. Example:
  `[PH:e1.n_gap_latents|~40]`.
- `[PHM:key|value]` — measured value. `key` must exist in some `ralph/results/*.json`
  and `value` must equal the JSON value (within rounding). Example:
  `[PHM:e1.n_gap_latents|37]`.

Rules:
1. No naked numbers in the report other than section numbers, citation years, and
   values quoted from external papers (mark those `[EXT:...]`).
2. Promotion PH→PHM happens ONLY by reading the results JSON directly, never from
   memory or from another agent's chat message.
3. Every PHM must be registered in `ralph/PH-LEDGER.md`:
   `key -> results/<file>.json : <json.path>`.
4. Final submission: every `[PH:...]` is either promoted or its sentence is deleted.
   `[PHM:key|v]` unwraps to `v` only at final build, after `tools/verify_phm.py` passes.
5. A claim whose experiment was descoped gets its sentence deleted, not softened into
   vagueness.

## Result JSONs

Every experiment writes `ralph/results/<exp>_<slug>.json`:
```json
{"exp": "e1", "created": "2026-07-27T12:00:00", "config": {...}, "metrics": {...},
 "notes": "one-liner on what this measures"}
```
JSONs are append-only facts. A rerun writes a new file; the ledger points at the one
the paper uses.

## Style

- Plain declarative prose. No hype words (novel, remarkable, significantly — unless a
  significance test backs it). Numbers with sensible precision (3 s.f. max).
- Negative results in the main text, not buried in limitations.
- Every table auto-generated where feasible (`exp/gen_table_*.py`) from result JSONs.
