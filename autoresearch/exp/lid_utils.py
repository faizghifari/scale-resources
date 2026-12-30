"""LID filtering wrapper reusing scaleres.dataprep.quality_utils's GlotLanguageIdentifier +
LANG_CONFIGS (Balinese = ban/ban_Latn; Cirebonese approximated via Javanese labels
jv/jav/jv_Latn/jav_Latn, per existing workspace convention -- Cirebonese is treated as
a Javanese-family LID target since GlotLID has no dedicated cbn label).

Moved from scripts/quality_utils.py to src/scaleres/dataprep/quality_utils.py in the
2026-09 refactor; sys.path points at src/ so this keeps working without requiring
`pip install -e .` in whatever environment runs the autoresearch harness."""
import sys

sys.path.insert(0, "/home/haznitrama/scale-resources/src")
from scaleres.dataprep.quality_utils import GlotLanguageIdentifier, LANG_CONFIGS, evaluate_text  # noqa: E402

GLOTLID_MODEL = "/home/haznitrama/scale-resources/models/glotlid/model.bin"

_lid_cache = {}


def get_lid():
    if "lid" not in _lid_cache:
        # config passed to constructor is unused for label restriction (loads all
        # labels); acceptance is enforced per-call in evaluate_text via config.
        _lid_cache["lid"] = GlotLanguageIdentifier(GLOTLID_MODEL, LANG_CONFIGS["balinese"])
    return _lid_cache["lid"]


def lang_key(lang: str) -> str:
    return {"balinese": "balinese", "cirebonese": "cirebonese"}[lang]


def check_text(text: str, lang: str):
    """Returns (ok: bool, reason: str|None, lang_label: str|None, lang_prob: float)."""
    lid = get_lid()
    cfg = LANG_CONFIGS[lang_key(lang)]
    res = evaluate_text(text, cfg, lid=lid)
    return res.ok, res.reason, res.lang_label, res.lang_prob
