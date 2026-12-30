#!/usr/bin/env python
"""Derive the research workspace's factual state from disk.

Everything this script writes is DERIVED -- row counts, byte sizes, parameter
counts, training steps. Nothing here is hand-maintained, so it cannot go stale
the way a hand-written inventory does. Judgement (what a dataset is FOR, whether
a task is blocked) lives in research/registry/*.yaml and is joined in by
build_dashboard.py.

    python research/scan.py            # rescan, write research/state.json
    python research/scan.py --quick    # skip per-dataset character sampling

Cost note: datasets are memory-mapped, never read whole. Parameter counts come
from the safetensors header (first few KB), not the weights.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "research" / "state.json"

DATASET_ROOTS = ["dataset", "synthetic_data"]
MODEL_ROOT = "models"
SAMPLE_ROWS = 32          # rows sampled per dataset for character statistics
TEXTY = ("text", "content", "output", "balinese", "cirebonese", "javanese",
         "indonesian", "target", "completion")


# --------------------------------------------------------------------------
# datasets
# --------------------------------------------------------------------------

def _data_bytes(d: Path) -> int:
    """Bytes of the arrow files state.json actually references.

    Deliberately NOT du -sh: these directories are full of `cache-*.arrow`
    map() leftovers that can exceed the real data several times over.
    """
    try:
        state = json.loads((d / "state.json").read_text())
    except Exception:
        return 0
    total = 0
    for f in state.get("_data_files", []):
        p = d / f.get("filename", "")
        if p.exists():
            total += p.stat().st_size
    return total


def scan_dataset(path: Path, quick: bool) -> dict | None:
    from datasets import load_from_disk

    rel = str(path.relative_to(ROOT))
    rec: dict = {"path": rel, "kind": "hf_dataset"}
    try:
        ds = load_from_disk(str(path))
    except Exception as e:                       # corrupt / half-written dirs
        rec.update(rows=None, error=f"{type(e).__name__}: {e}"[:200])
        return rec

    # DatasetDict also exposes .column_names in datasets 4.x, so duck-typing on
    # that attribute silently reports len(dict) == number of splits as the row
    # count. Check the type.
    from datasets import DatasetDict
    if isinstance(ds, DatasetDict):
        rec["splits"] = {k: len(v) for k, v in ds.items()}
        rec["rows"] = sum(rec["splits"].values())
        ds = ds[list(ds.keys())[0]]
    else:
        rec["rows"] = len(ds)

    rec["columns"] = list(ds.column_names)
    nbytes = _data_bytes(path)
    if not nbytes:
        nbytes = sum(f.stat().st_size for f in path.rglob("data-*.arrow"))
    rec["bytes"] = nbytes

    col = next((c for c in TEXTY if c in ds.column_names), None)
    rec["text_column"] = col

    # Token estimate is derived from BYTES, not from sampled rows. A 32-row
    # stratified sample put id_hq_data_prompt_305k at 186M tokens and its
    # near-identical 300k sibling at 106M -- a 75% spread on datasets with the
    # same bytes-per-row, so the sampled estimator is not usable. Bytes are
    # exact. ~3.6 chars/token measured on ban_16k.
    if nbytes:
        rec["est_tokens"] = int(nbytes / 3.6)
        rec["est_tokens_basis"] = "bytes/3.6 (includes non-text columns)"

    if col and not quick and rec["rows"]:
        n = min(SAMPLE_ROWS, rec["rows"])
        step = max(1, len(ds) // n)
        sample = [ds[i][col] for i in range(0, min(step * n, len(ds)), step)][:n]
        sample = [s for s in sample if isinstance(s, str)]
        if sample:
            rec["mean_chars"] = round(sum(len(s) for s in sample) / len(sample), 1)
    rec["mtime"] = datetime.fromtimestamp(
        path.stat().st_mtime, timezone.utc).date().isoformat()
    return rec


def scan_datasets(quick: bool) -> list[dict]:
    seen, out = set(), []
    for r in DATASET_ROOTS:
        base = ROOT / r
        if not base.exists():
            continue
        for state in sorted(base.rglob("state.json")):
            d = state.parent
            # a DatasetDict's children each carry their own state.json
            if (d.parent / "dataset_dict.json").exists():
                d = d.parent
            if d in seen or "/cache/" in str(d):
                continue
            seen.add(d)
            t0 = datetime.now()
            rec = scan_dataset(d, quick)
            if rec:
                out.append(rec)
                dt = (datetime.now() - t0).total_seconds()
                print(f"  [{len(out):3d}] {rec['path'][:64]:64s} "
                      f"{str(rec.get('rows')):>9s} rows  {dt:5.1f}s", flush=True)
    return out


SAMPLE_BYTES = 4 << 20    # bytes read per sampled JSONL file


def _mean_line_bytes(p: Path) -> float | None:
    """Mean line length from the head of a file, without reading the rest."""
    try:
        with open(p, "rb") as f:
            chunk = f.read(SAMPLE_BYTES)
    except OSError:
        return None
    lines = chunk.split(b"\n")[:-1]        # drop the truncated tail
    if not lines:
        return None
    return sum(len(x) + 1 for x in lines) / len(lines)


def scan_jsonl() -> list[dict]:
    """JSONL corpora, aggregated per directory.

    synthetic_data/ alone is 8,354 files and 84 GB; counting every line means
    reading all 84 GB, which took longer than the rest of the scan combined and
    produced 8,354 rows nobody reads. Directories are the unit that matters, so
    rows are ESTIMATED from mean line length sampled in up to `max_sample`
    files per directory. Estimated counts are marked `rows_estimated: true` --
    never quote one as a corpus size in a paper.
    """
    max_sample = 3
    groups: dict[str, dict] = {}
    for pat in ("dataset/**/*.jsonl", "synthetic_data/**/*.jsonl",
                "autoresearch/experiments/results/**/*.jsonl"):
        for p in sorted(ROOT.glob(pat)):
            size = p.stat().st_size
            if size < 4096:
                continue
            key = str(p.parent.relative_to(ROOT))
            g = groups.setdefault(key, {"path": key, "kind": "jsonl_dir",
                                        "files": 0, "bytes": 0,
                                        "_samples": [], "mtime": ""})
            g["files"] += 1
            g["bytes"] += size
            if len(g["_samples"]) < max_sample:
                mlb = _mean_line_bytes(p)
                if mlb:
                    g["_samples"].append(mlb)
            d = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).date().isoformat()
            g["mtime"] = max(g["mtime"], d)

    out = []
    for g in groups.values():
        s = g.pop("_samples")
        if s:
            mlb = sum(s) / len(s)
            g["mean_line_bytes"] = round(mlb, 1)
            g["rows"] = int(g["bytes"] / mlb)
            g["rows_estimated"] = True
        out.append(g)
    return sorted(out, key=lambda x: -x["bytes"])


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------

def safetensors_params(p: Path) -> int | None:
    """Exact parameter count from the safetensors header alone."""
    try:
        with open(p, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            head = json.loads(f.read(n))
    except Exception:
        return None
    total = 0
    for k, v in head.items():
        if k == "__metadata__":
            continue
        shape = v.get("shape") or []
        c = 1
        for s in shape:
            c *= s
        total += c
    return total


def scan_model(d: Path) -> dict:
    rel = str(d.relative_to(ROOT))
    rec: dict = {"path": rel, "name": d.name}

    cfg_p = d / "config.json"
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text())
        rec["arch"] = (cfg.get("architectures") or [None])[0]
        for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                  "vocab_size", "max_position_embeddings", "torch_dtype"):
            if k in cfg:
                rec[k] = cfg[k]

    st = d / "model.safetensors"
    if st.exists():
        rec["params"] = safetensors_params(st)
        rec["bytes"] = st.stat().st_size

    ts_p = d / "trainer_state.json"
    if ts_p.exists():
        ts = json.loads(ts_p.read_text())
        rec["global_step"] = ts.get("global_step")
        rec["epoch"] = round(ts.get("epoch") or 0, 3)
        rec["best_checkpoint"] = (ts.get("best_model_checkpoint") or "").split("/")[-1] or None
        if rec["epoch"]:
            rec["steps_per_epoch"] = int(round((rec["global_step"] or 0) / rec["epoch"]))
        hist = ts.get("log_history") or []
        evals = [h for h in hist if "eval_loss" in h]
        trains = [h for h in hist if "loss" in h and "eval_loss" not in h]
        if evals:
            rec["eval_loss"] = round(evals[-1]["eval_loss"], 4)
            rec["best_eval_loss"] = round(min(h["eval_loss"] for h in evals), 4)
        if trains:
            rec["train_loss"] = round(trains[-1]["loss"], 4)
        if ts.get("train_batch_size"):
            rec["train_batch_size"] = ts["train_batch_size"]

    ckpts = sorted(int(c.name.split("-")[1]) for c in d.glob("checkpoint-*")
                   if c.name.split("-")[-1].isdigit())
    if ckpts:
        rec["checkpoints"] = ckpts
    rec["mtime"] = datetime.fromtimestamp(
        d.stat().st_mtime, timezone.utc).date().isoformat()
    return rec


def scan_models() -> list[dict]:
    base = ROOT / MODEL_ROOT
    out = []
    for d in sorted(base.iterdir()) if base.exists() else []:
        if not d.is_dir() or d.name in ("tokenizers", "tokenizers_v2",
                                        "tokenizers_v3", "glotlid"):
            continue
        if (d / "config.json").exists() or list(d.glob("checkpoint-*")):
            out.append(scan_model(d))
    return out


def scan_tokenizers() -> list[dict]:
    out = []
    for base in sorted((ROOT / MODEL_ROOT).glob("tokenizers*")):
        for d in sorted(base.iterdir()):
            if not d.is_dir():
                continue
            vocab = None
            tj = d / "tokenizer.json"
            if tj.exists():
                try:
                    vocab = len(json.loads(tj.read_text())["model"]["vocab"])
                except Exception:
                    pass
            out.append({"path": str(d.relative_to(ROOT)),
                        "family": base.name, "name": d.name, "vocab": vocab})
    return out


# --------------------------------------------------------------------------
# experiment results
# --------------------------------------------------------------------------

def scan_results() -> list[dict]:
    base = ROOT / "autoresearch/experiments/results"
    out = []
    for p in sorted(base.glob("*.json")) if base.exists() else []:
        out.append({"path": str(p.relative_to(ROOT)), "name": p.stem,
                    "bytes": p.stat().st_size,
                    "mtime": datetime.fromtimestamp(
                        p.stat().st_mtime, timezone.utc).date().isoformat()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="skip character sampling (no est_tokens)")
    a = ap.parse_args()

    print("scanning datasets ...", flush=True)
    datasets_ = scan_datasets(a.quick)
    print(f"  {len(datasets_)} hf datasets", flush=True)
    print("scanning jsonl ...", flush=True)
    jsonl = scan_jsonl()
    print(f"  {len(jsonl)} jsonl files", flush=True)
    print("scanning models ...", flush=True)
    models = scan_models()
    toks = scan_tokenizers()
    results = scan_results()
    print(f"  {len(models)} models, {len(toks)} tokenizers, "
          f"{len(results)} result files", flush=True)

    state = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": str(ROOT),
        "datasets": datasets_,
        "jsonl": jsonl,
        "models": models,
        "tokenizers": toks,
        "results": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(state, indent=1, ensure_ascii=False))
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
