"""Drop-in replacement for lexicon_utils.s_lexicon_score (phase59).

NOT wired into anything. Import it explicitly where you want the corrected gate, so
that every number produced before 2026-08-28 stays reproducible with the code that
produced it.

    from weighted_lexicon import weighted_s_lexicon
    weighted_s_lexicon(text, "cirebonese")

Membership scoring ranks real Javanese ABOVE real Cirebonese; this does not. See
experiments/results/phase59_weighted_gate.json for the held-out validation.
"""
import json
import re
from pathlib import Path

DICT = Path("/home/haznitrama/scale-resources/dict_purified")
_TOKEN_RE = re.compile(r"[a-zA-Z]+")
_cache = {}


def _load(lang):
    if lang not in _cache:
        lexf = {"balinese": "bali_idn.json", "cirebonese": "cbn_idn.json"}[lang]
        _cache[lang] = (json.loads((DICT / lexf).read_text()),
                        json.loads((DICT / f"{lang}_weights.json").read_text()))
    return _cache[lang]


def weighted_s_lexicon(text, lang):
    """Mean discriminativeness weight over matched tokens. Range roughly [-1, +1];
    real target text scores positive, neighbour-language text negative."""
    lex, w = _load(lang)
    toks = [t for t in set(_TOKEN_RE.findall((text or "").lower())) if len(t) >= 3]
    if not toks:
        return 0.0
    return sum(w.get(t, 0.0) for t in toks if t in lex) / len(toks)
