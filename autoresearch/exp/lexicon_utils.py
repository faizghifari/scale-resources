"""Lexicon helpers shared by E1 gap-labeling and E2/E3 generation+filtering.

Reuses the same dict/*.json assets as scripts/compute_s_lexicon.py, but with a
simplified in-memory scoring function instead of invoking that script's
multiprocessing/HF-dataset-oriented CLI (logged as a deliberate scope-reduction in
DECISIONS D011: functionally equivalent lexicon-coverage metric, same lexicon assets,
much less code for a few thousand in-memory docs).
"""
import json
import re
from pathlib import Path

DICT_DIR = Path("/home/haznitrama/scale-resources/dict")

_TOKEN_RE = re.compile(r"[a-zA-Z]+")

_cache = {}


def _load(name):
    if name not in _cache:
        _cache[name] = json.loads((DICT_DIR / name).read_text())
    return _cache[name]


def target_lexicon(lang: str) -> dict:
    """lang: 'balinese' or 'cirebonese'. Keys are TARGET-language words."""
    if lang == "balinese":
        return _load("bali_idn.json")
    if lang == "cirebonese":
        return _load("cbn_idn.json")
    raise ValueError(lang)


def idn_to_target(lang: str) -> dict:
    """Keys are INDONESIAN words, values are lists of target-language glosses."""
    if lang == "balinese":
        return _load("idn_bali.json")
    if lang == "cirebonese":
        return _load("idn_cbn.json")
    raise ValueError(lang)


def tokenize(text: str):
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def s_lexicon_score(text: str, lang: str) -> float:
    """Fraction of unique tokens (len>=3) that are keys in the target-language
    lexicon. A simplified proxy for scripts/compute_s_lexicon.py's S_lexicon."""
    lex = target_lexicon(lang)
    toks = [t for t in set(tokenize(text)) if len(t) >= 3]
    if not toks:
        return 0.0
    hits = sum(1 for t in toks if t in lex)
    return hits / len(toks)


def lexicon_hints(indonesian_text: str, lang: str, max_hints: int = 12):
    """Look up content words of an Indonesian exemplar in the idn->target dict and
    return up to max_hints (indonesian_word, target_word) pairs to inject into the
    generation prompt."""
    mapping = idn_to_target(lang)
    seen = set()
    hints = []
    for tok in tokenize(indonesian_text):
        if len(tok) < 4 or tok in seen:
            continue
        seen.add(tok)
        glosses = mapping.get(tok)
        if glosses:
            hints.append((tok, glosses[0]))
        if len(hints) >= max_hints:
            break
    return hints
