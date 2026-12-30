#!/usr/bin/env python3
"""Verify every [PHM:key|value] in report/report.md against ralph/results/*.json.

Exit 0 only if every PHM key resolves to a value in some results JSON and the
inline value matches (numeric: within 0.5 of last shown decimal place; else exact
string match). Also prints PH count (informational) and unregistered PHMs.
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report" / "report.md"
RESULTS = ROOT / "ralph" / "results"

PHM_RE = re.compile(r"\[PHM:([^|\]]+)\|([^\]]*)\]")
PH_RE = re.compile(r"\[PH:([^|\]]+)\|([^\]]*)\]")


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}.{i}"))
    else:
        out[prefix] = obj
    return out


def load_facts():
    facts = {}
    for p in sorted(RESULTS.glob("*.json")):
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            print(f"WARN: {p.name} is not valid JSON: {e}")
            continue
        for k, v in flatten(data).items():
            facts[f"{p.stem}:{k}"] = v
            facts.setdefault(k, v)
    return facts


def value_matches(shown: str, actual) -> bool:
    shown = shown.strip()
    if isinstance(actual, (int, float)) and not isinstance(actual, bool):
        try:
            shown_num = float(shown.rstrip("%").replace(",", ""))
        except ValueError:
            return False
        candidates = [float(actual)]
        if shown.endswith("%"):
            candidates.append(float(actual) * 100)
        m = re.search(r"\.(\d+)", shown)
        tol_digits = len(m.group(1)) if m else 0
        tol = 0.5 * 10 ** (-tol_digits)
        return any(math.isclose(shown_num, c, abs_tol=tol + 1e-12) for c in candidates)
    return shown == str(actual)


def main() -> int:
    text = REPORT.read_text()
    facts = load_facts()
    errors = []
    phms = PHM_RE.findall(text)
    for key, shown in phms:
        key = key.strip()
        if key not in facts:
            errors.append(f"PHM key not found in any results JSON: {key}")
        elif not value_matches(shown, facts[key]):
            errors.append(
                f"PHM value mismatch for {key}: report says {shown!r}, "
                f"results say {facts[key]!r}"
            )
    phs = PH_RE.findall(text)
    print(f"PHM: {len(phms)} checked, {len(errors)} errors. PH remaining: {len(phs)}")
    for e in errors:
        print("ERROR:", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
