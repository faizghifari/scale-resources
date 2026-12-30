"""Phase 02i: remove Indonesian internet-forum slang from the v3 corpora.

THE LAST CONTAMINATION CLASS, AND WHY IT SURVIVED EVERYTHING ELSE
----------------------------------------------------------------
phase02g's LID gate and Indonesian-dominance filter removed formal Indonesian
and Malay. They do not touch Kaskus-register forum slang, which is 4.65% of the
v3 Balinese training corpus:

    "bikin ane ngakak aja ente"
    "ente aja gan. ane enggak tuh"
    "pas ane colokin langsung bisa nginstall gan..ane pake 3 yang kuota 1GB"
    "zaman skrang tknologi makin canggih aja!!!"

Three independent reasons it slips through every earlier filter:

  1. It is not English, so EN_MARKERS cannot fire.
  2. idn_to_target/target_lexicon are FORMAL dictionaries. "gan", "ente", "smua",
     "kalo", "temen2", "ngakak", "skrang" are in neither, so both the Indonesian
     and the Balinese coverage scores stay low and near-tied and the
     indonesian_dominant delta never reaches 0.20.
  3. Worst of all, "ane" -- the token that most marks this register -- is also a
     genuine colloquial low-register Balinese pronoun, so it scores as a
     Balinese HIT. The signal that should condemn these documents actively
     defends them.

This was found by the subagent building the minimal-pair set, which spot-checked
its own output rather than trusting the upstream filters, and quoted the three
surviving pairs instead of reporting a clean run.

THRESHOLD, CHOSEN AFTER LOOKING (as with every filter in this phase)
    slang_frac 0.13-0.18   "Ini nyang ane demen dr mas iwan", "wahhh tunggu
                           jebolan aja ntr pas konser", "YY:Iya tuh makin gede
                           makin kocak"
    slang_frac 0.18-0.25   "kirara says: ... min ini downloadnya gimane nih min"
    slang_frac 0.25-0.35   "zaman skrang tknologi makin canggih aja!!!"

Every band from 0.13 upward is Indonesian internet text. No legitimate Balinese
document appears in any of them, so a cut at 0.15 is safe rather than merely
tolerable. It removes 4.53% of the Balinese training corpus.

    cut >=0.15  removes 4.53%      <- applied
    cut >=0.20  removes 3.75%
    cut >=0.25  removes 2.91%

This runs as a patch over the v3 datasets rather than as a rebuild, because the
expensive part of phase02g is LID over 691k documents and nothing here depends
on it. The v3 paths are rewritten in place; phase02g's report records the state
before this step, and this script's report records the delta.

Writes: dataset/cpt/ban_clean_v3_{train,val}   (rewritten in place)
        dataset/cpt/cbn_clean_v3_{train,val}   (rewritten in place)
        experiments/results/phase02i_slang_strip.json
"""
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_from_disk, Dataset

sys.path.insert(0, "/home/haznitrama/scale-resources/autoresearch/exp")
from lexicon_utils import tokenize

ROOT = Path("/home/haznitrama/scale-resources")
RESULTS = ROOT / "autoresearch/experiments/results/phase02i_slang_strip.json"

SLANG_MAX = 0.15

# Indonesian internet-forum register. Deliberately NOT a general Indonesian word
# list -- these are tokens absent from the formal dictionaries, which is exactly
# why the lexicon-based filters cannot see them.
SLANG = set(
    "gan ente agan ane nih sih dong deh yak aja aje kalo klo gak ga ngak nggak "
    "udah udh bgt banget temen temen2 smua semua ngakak wkwk hehe haha kaskus "
    "repo postby quote tuh gitu gtu bikin bakal kayak kaya emang emg jd trus mah "
    "kok cuma cuman doang nyari maen pake pke skrang blm belom sist bro min gimane "
    "gimana ntr ampe abis abesss nyantai pda liat kocak demen jebolan pinalty "
    "colokin nginstall tunjukin plokis tethering wedang mabok".split()
)

TARGETS = [
    ("ban_train", "dataset/cpt/ban_clean_v3_train"),
    ("ban_val", "dataset/cpt/ban_clean_v3_val"),
    ("cbn_train", "dataset/cpt/cbn_clean_v3_train"),
    ("cbn_val", "dataset/cpt/cbn_clean_v3_val"),
]


def slang_frac(text):
    w = [a.lower() for a in tokenize(text)]
    if not w:
        return 0.0
    return sum(1 for a in w if a in SLANG) / len(w)


def main():
    t0 = time.time()
    report = {
        "exp": "phase02i_strip_slang",
        "created": datetime.now(timezone.utc).isoformat(),
        "threshold": SLANG_MAX,
        "rationale": ("Kaskus-register Indonesian forum slang evades every phase02g "
                      "filter: not English (EN_MARKERS blind), absent from the formal "
                      "id/ban dictionaries (indonesian_dominant blind), and its marker "
                      "token 'ane' is ALSO a genuine colloquial Balinese pronoun, so it "
                      "scores as a Balinese hit and defends the document."),
        "boundary_check": ("Every slang_frac band from 0.13 upward is Indonesian internet "
                           "text; no legitimate Balinese document appears in any of them."),
        "corpora": {},
    }

    for name, rel in TARGETS:
        p = ROOT / rel
        if not p.exists():
            print(f"  {name}: missing, skipping", flush=True)
            continue
        d = load_from_disk(str(p))
        texts = list(d["text"])
        keep = [t for t in texts if slang_frac(t) < SLANG_MAX]
        removed = len(texts) - len(keep)

        tmp = ROOT / (rel + "__tmp")
        Dataset.from_dict({"text": keep}).save_to_disk(str(tmp))
        shutil.rmtree(str(p))
        tmp.rename(p)

        report["corpora"][name] = {
            "path": rel, "before": len(texts), "after": len(keep),
            "removed": removed, "removed_rate": round(removed / max(1, len(texts)), 4),
        }
        print(f"  {name:10s} {len(texts):>8,} -> {len(keep):>8,}  "
              f"(-{removed:,}, {100*removed/max(1,len(texts)):.2f}%)", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("PHASE02I COMPLETE", flush=True)


if __name__ == "__main__":
    main()
