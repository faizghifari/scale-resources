"""Write run specs for a wave into OUT (then copied into taco's dv/queue).

Names: <prio>_<wave>_<lang>_<cell>_s<seed>.json -- the worker runs them in name order.
"""
import json
import sys
from pathlib import Path

LANGS = ["ban", "cbn", "min", "ace", "bug"]
M = 1_000_000


def spec(prio, wave, lang, cell, comps, seed=0, size="proxy", save=False):
    name = f"{prio}_{wave}_{lang}_{cell}_s{seed}"
    return name, {"name": name, "lang": lang, "size": size, "seed": seed, "save": save,
                  "components": comps}


def wave1():
    """Baselines + the two scoring models per language."""
    out = []
    for lang in LANGS:
        R1 = {"comp": "real", "repeats": 1}
        out.append(spec(10, "w1", lang, "R1", [R1], save=True))
        out.append(spec(10, "w1", lang, "S25", [{"comp": "syn", "tokens": 25 * M}], save=True))
        for s in (0, 1, 2):
            out.append(spec(20, "w1", lang, "R1_S25rand", [R1, {"comp": "syn", "tokens": 25 * M}], seed=s))
        out.append(spec(20, "w1", lang, "R1_N25", [R1, {"comp": "neigh", "tokens": 25 * M}]))
    return out


def e1_base():
    """S4 E1 grid at 125M, seed 0. X = 100M (cbn: 40M, its Javanese supply)."""
    out = []
    for lang in LANGS:
        X = 40 * M if lang == "cbn" else 100 * M
        R4 = {"comp": "real", "repeats": 4}
        S = {"comp": "syn", "idx": f"sel/syn_noleak_{lang}.npy", "tokens": X}   # leak-free, md5 order
        N = {"comp": "neigh", "tokens": X}
        for cell, comps in (("R4", [R4]), ("R4_S", [R4, S]), ("R4_N", [R4, N]), ("R4_SN", [R4, S, N])):
            out.append(spec(50, "e1", lang, cell, comps, size="base"))
    return out


def e1_proxy():
    """Same E1 cells at proxy scale: does the proxy reproduce the 125M ranking?"""
    out = []
    for lang in LANGS:
        X = 40 * M if lang == "cbn" else 100 * M
        R4 = {"comp": "real", "repeats": 4}
        S = {"comp": "syn", "idx": f"sel/syn_noleak_{lang}.npy", "tokens": X}   # leak-free, md5 order
        N = {"comp": "neigh", "tokens": X}
        for cell, comps in (("R4", [R4]), ("R4_S", [R4, S]), ("R4_N", [R4, N]), ("R4_SN", [R4, S, N])):
            out.append(spec(30, "e1p", lang, cell, comps))
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for w in sys.argv[2:]:
        for name, s in globals()[w]():
            (out / f"{name}.json").write_text(json.dumps(s))
            print(name)
