"""Shared helpers for autoresearch/exp scripts. Keep small and dependency-light."""
import os
import re
import random
from pathlib import Path

REPO_ROOT = Path("/home/haznitrama/scale-resources")
AUTORESEARCH_ROOT = REPO_ROOT / "autoresearch"
CACHE_DIR = AUTORESEARCH_ROOT / "exp" / "cache"
RESULTS_DIR = AUTORESEARCH_ROOT / "ralph" / "results"


def load_env():
    """Load KEY=VALUE lines from repo_root/.env into os.environ (no external dep)."""
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_PARA_SPLIT = re.compile(r"\n\s*\n")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def first_paragraph(text: str, max_chars: int = 800) -> str:
    """Return the first non-trivial paragraph of a document, truncated."""
    text = text.strip()
    if not text:
        return ""
    paras = [p.strip() for p in _PARA_SPLIT.split(text) if p.strip()]
    para = paras[0] if paras else text
    return para[:max_chars]


def paragraph_chunks(text: str, min_chars: int = 40, max_chars: int = 1000):
    """Split a document into paragraph-level chunks for SAE/embedding input."""
    text = text.strip()
    if not text:
        return []
    paras = [p.strip() for p in _PARA_SPLIT.split(text) if p.strip()]
    if not paras:
        paras = [text]
    out = []
    for p in paras:
        p = p.replace("\n", " ").strip()
        if len(p) < min_chars:
            continue
        out.append(p[:max_chars])
    return out


def sentence_chunks(text: str, min_chars: int = 20, max_chars: int = 400):
    text = text.strip()
    if not text:
        return []
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    return [s[:max_chars] for s in sents if len(s) >= min_chars]


def seeded_split(n: int, heldout_frac: float, seed: int = 42):
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    n_heldout = max(1, int(n * heldout_frac))
    heldout = sorted(idx[:n_heldout])
    train = sorted(idx[n_heldout:])
    return train, heldout
