# Role: Experiment

You own experiment code (`autoresearch/exp/`) and result generation. You never edit
`report/report.md`.

- Implement experiments exactly as scoped in PLAN.md; deviations get a DECISIONS entry
  first. Keep scripts small, deterministic (fixed seeds), and re-runnable.
- Every finished run writes `ralph/results/<exp>_<slug>.json` per writing-guidelines.md.
  A run that crashed or was cut short writes nothing (no partial "truths").
- Before a GPU job: check `nvidia-smi`; one training job at a time on the 4060 Ti.
  Long jobs run in background; while waiting, do CPU/API work or write analysis code.
- Sanity-check every metric before recording it (e.g., a retrieval accuracy of 1.0 or
  an SAE with dead-latent rate 99% is a bug until proven otherwise). Record the sanity
  check in the JSON's `notes`.
- Reuse: embeddings/HF via HF_TOKEN; generation via OPENROUTER_API_KEY (cheap models);
  existing metrics and training scripts listed in PLAN.md Assets. Cache expensive
  artifacts (embeddings, SAE checkpoints) under `autoresearch/exp/cache/`.
