#!/usr/bin/env python
"""The research workspace, in the terminal.

    python research/status.py            # the whole board
    python research/status.py board      # tasks only, grouped by lane
    python research/status.py next       # what is actually runnable right now
    python research/status.py data       # datasets, grouped by role
    python research/status.py models     # trained models + generator candidates
    python research/status.py decisions  # what is still undecided
    python research/status.py findings   # established / provisional / retracted
    python research/status.py check      # registry vs disk: what has drifted

Facts come from research/state.json (written by scan.py, derived from disk).
Judgement comes from research/registry/*.yaml (hand-maintained).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REG = ROOT / "research" / "registry"
STATE = ROOT / "research" / "state.json"

C = {"r": "\033[0m", "b": "\033[1m", "dim": "\033[2m", "red": "\033[31m",
     "grn": "\033[32m", "yel": "\033[33m", "blu": "\033[34m", "mag": "\033[35m",
     "cyn": "\033[36m"}
if not sys.stdout.isatty():
    C = {k: "" for k in C}

STATUS_COLOR = {"done": "grn", "doing": "cyn", "todo": "yel",
                "blocked": "red", "dropped": "dim", "superseded": "dim"}
MARK = {"done": "[x]", "doing": "[~]", "todo": "[ ]",
        "blocked": "[!]", "dropped": "[-]", "superseded": "[s]"}
# who should do it -- see the header of registry/tasks.yaml
DELEG_COLOR = {"script": "dim", "hermes": "cyn", "lead": "yel"}
LANES = ("gpu", "infra", "cpu-net", "cpu", "analysis", "writing", "decision")


def load(name):
    return yaml.safe_load((REG / f"{name}.yaml").read_text(encoding="utf-8"))


def state():
    if not STATE.exists():
        sys.exit("research/state.json missing -- run: python research/scan.py")
    return json.loads(STATE.read_text(encoding="utf-8"))


def c(s, col):
    return f"{C.get(col, '')}{s}{C['r']}"


def deleg(t):
    """Who should do this task -- script / hermes / lead."""
    d = t.get("delegate")
    return c(f"({d})", DELEG_COLOR[d]) if d else ""


def human(n):
    for u, d in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= d:
            return f"{n / d:.1f}{u}"
    return str(int(n))


def rule(title=""):
    print(f"\n{c('=' * 78, 'dim')}")
    if title:
        print(c(title, "b"))
        print(c("-" * 78, "dim"))


# --------------------------------------------------------------------------

def classify(path, cfg):
    role = stage = None
    best = -1
    for r in cfg["roles"]:
        if path.startswith(r["match"]) and len(r["match"]) > best:
            best, role, stage = len(r["match"]), r["role"], r["stage"]
    lang = None
    low = path.lower()
    for t in cfg["language_tokens"]:
        if t["token"] in low:
            lang = t["lang"]
            break
    return role, stage, lang


def cmd_board(tasks=None):
    reg = tasks or load("tasks")
    ts = reg["tasks"]
    done = sum(1 for t in ts if t["status"] == "done")
    rule(f"BOARD  --  {done}/{len(ts)} done   (updated {reg['meta']['updated']})")
    for lane in LANES:
        rows = [t for t in ts if t.get("lane") == lane]
        if not rows:
            continue
        order = {"doing": 0, "todo": 1, "blocked": 2, "done": 3, "dropped": 4}
        rows.sort(key=lambda t: (order.get(t["status"], 9), t["id"]))
        print(f"\n{c(lane.upper(), 'mag')}  {c('(these run concurrently with other lanes)', 'dim')}")
        for t in rows:
            st = t["status"]
            blk = t.get("blocked_by") or []
            tail = c(f"  <- {', '.join(blk)}", "dim") if blk else ""
            prog = c(f"  {t['progress']}", "dim") if t.get("progress") else ""
            dg = deleg(t)
            pad = " " * max(0, 9 - len(t.get("delegate") or "") - 2)
            print(f"  {c(MARK.get(st, '[?]'), STATUS_COLOR.get(st, 'dim'))} {t['id']:5s} "
                  f"{t['title'][:54]:54s} {dg}{pad} "
                  f"{c(t.get('effort', ''), 'dim'):>6s}{prog}{tail}")


def cmd_next():
    reg = load("tasks")
    ts = {t["id"]: t for t in reg["tasks"]}
    ready = [t for t in reg["tasks"]
             if t["status"] in ("todo", "doing")
             and all(ts.get(b, {}).get("status") == "done" for b in (t.get("blocked_by") or []))]
    rule("RUNNABLE NOW  --  nothing upstream is blocking these")
    if not ready:
        print("  nothing runnable; every open task is waiting on something.")
    by_lane: dict[str, list] = {}
    for t in ready:
        by_lane.setdefault(t.get("lane", "?"), []).append(t)
    for lane, rows in by_lane.items():
        print(f"\n  {c(lane, 'mag')}")
        for t in rows:
            print(f"    {c(MARK[t['status']], STATUS_COLOR[t['status']])} "
                  f"{c(t['id'], 'b'):12s} {t['title']}  {deleg(t)}")
            note = " ".join((t.get("note") or "").split())
            if note:
                print(f"        {c(note[:210], 'dim')}")
    blocked = [t for t in reg["tasks"] if t["status"] == "blocked"]
    if blocked:
        print(f"\n  {c('blocked', 'red')}")
        for t in blocked:
            print(f"    {t['id']:5s} {t['title'][:48]:48s} "
                  f"{c('needs ' + ', '.join(t.get('blocked_by') or ['?']), 'dim')}")


def cmd_data():
    s, cfg = state(), load("datasets")
    ov = cfg.get("overrides") or {}
    groups: dict[str, list] = {}
    for d in s["datasets"]:
        role, stage, lang = classify(d["path"], cfg)
        d["_role"], d["_lang"] = role or "?", lang or "-"
        groups.setdefault(role or "?", []).append(d)

    rule(f"DATASETS  --  {len(s['datasets'])} on disk   "
         f"(scanned {s['generated'][:10]})")
    for role in sorted(groups, key=lambda r: -sum(x.get("bytes") or 0 for x in groups[r])):
        rows = sorted(groups[role], key=lambda x: -(x.get("bytes") or 0))
        tot = sum(x.get("bytes") or 0 for x in rows)
        tok = sum(x.get("est_tokens") or 0 for x in rows)
        print(f"\n{c(role.upper(), 'mag')}  {c(f'{len(rows)} sets · {tot/1e9:.1f} GB · ~{human(tok)} tok', 'dim')}")
        for d in rows[:14]:
            o = ov.get(d["path"], {})
            flag = ""
            if o.get("warn"):
                flag = c(" WARN", "red")
            elif o.get("status") in ("quarantined", "superseded"):
                flag = c(f" {o['status']}", "red")
            print(f"   {d['_lang']:4s} {d['path'][:52]:52s} "
                  f"{d.get('rows') or 0:>9,} rows  {(d.get('bytes') or 0)/1e6:8.1f} MB{flag}")
        if len(rows) > 14:
            print(c(f"   ... {len(rows) - 14} more", "dim"))

    print()
    warns = {p: o for p, o in ov.items() if o.get("warn")}
    if warns:
        print(c("FLAGGED -- read before using:", "red"))
        for p, o in warns.items():
            print(f"  {c(p, 'b')}")
            print(f"    {' '.join(o['warn'].split())}")

    # per-language supply, the number S2 has to move
    print(f"\n{c('BY LANGUAGE (pretrain + raw only)', 'mag')}")
    # JSONL corpora count too -- the expansion languages were pulled as JSONL,
    # and a per-language table that ignores them reports "nothing on disk" for
    # data that is very much on disk.
    per: dict[str, list] = {}
    for d in s["datasets"]:
        if d["_role"] in ("pretrain", "raw"):
            per.setdefault(d["_lang"], []).append(d)
    for j in s.get("jsonl", []):
        role, _stage, lang = classify(j["path"], cfg)
        if role in ("pretrain", "raw"):
            per.setdefault(lang or "-", []).append(j)
    langs = cfg["languages"]
    for lg in sorted(per, key=lambda k: -sum(x.get("bytes") or 0 for x in per[k])):
        b = sum(x.get("bytes") or 0 for x in per[lg])
        meta = langs.get(lg, {})
        print(f"   {lg:4s} {meta.get('name', '?'):14s} {c(meta.get('cell', ''), 'dim'):16s} "
              f"{len(per[lg]):3d} sets  {b/1e6:9.1f} MB")
    missing = [k for k in langs if k not in per and langs[k].get("cell") in ("full", "case-study")]
    if missing:
        print(f"   {c('no data on disk at all: ' + ', '.join(missing) + '  <- this is S2.1', 'red')}")


def cmd_models():
    s, reg = state(), load("models")
    ann = reg["models"]
    rule("TRAINED MODELS")
    for m in s["models"]:
        a = ann.get(m["name"], {})
        head = f"{c(m['name'], 'b')}  {c(a.get('status', 'unannotated'), 'yel')}"
        print(f"\n {head}")
        print(f"   {human(m.get('params') or 0)} params · {m.get('arch')} · "
              f"h{m.get('hidden_size')} L{m.get('num_hidden_layers')} "
              f"v{m.get('vocab_size')} · {m.get('torch_dtype')}")
        step, ep, spe = m.get("global_step"), m.get("epoch"), m.get("steps_per_epoch")
        print(f"   {step} steps · {ep} epochs" + (f" · {spe}/epoch" if spe else "") +
              f" · eval_loss {m.get('eval_loss')}" +
              (f" (best {m.get('best_eval_loss')} @ {m.get('best_checkpoint')})"
               if m.get("best_eval_loss") != m.get("eval_loss") else ""))
        if a.get("mixture"):
            print(f"   {c('mixture:', 'dim')} {a['mixture']}")
        if a.get("hparams"):
            print(f"   {c('hparams:', 'dim')} {a['hparams']}")
        if a.get("result"):
            print(f"   {c('result: ', 'dim')} {a['result']}")
        if a.get("warn"):
            print(f"   {c('WARN:    ' + ' '.join(a['warn'].split()), 'red')}")
        if not a:
            print(c("   not in registry/models.yaml -- add it or it will be a mystery in a month", "red"))

    rule("GENERATOR CANDIDATES")
    for name, g in (reg.get("generators") or {}).items():
        col = {"evaluated": "grn", "queued": "yel", "retired": "dim"}.get(g.get("status"), "r")
        st = g.get("status", "?")
        print(f"  {c(f'{st:9s}', col)} {c(name, 'b')}")
        if g.get("result"):
            print(f"            {g['result']}")
        for k in ("note", "warn"):
            if g.get(k):
                print(f"            {c(' '.join(g[k].split()), 'red' if k == 'warn' else 'dim')}")

    toks = state()["tokenizers"]
    print(f"\n{c('TOKENIZERS', 'mag')}  {len(toks)} across "
          f"{len({t['family'] for t in toks})} families "
          f"{c('(v3 is current)', 'dim')}")


def cmd_decisions():
    reg = load("decisions")
    rule("DECISIONS")
    for d in reg["decisions"]:
        col = {"decided": "grn", "recommended": "yel", "open": "red",
               "superseded": "dim"}.get(d["status"], "r")
        print(f"\n {c(d['id'], 'b')}  {c(d['status'].upper(), col)}  {d['question']}")
        print(f"    {c('->', 'dim')} {d.get('recommendation', '')}")
        print(f"    {c(' '.join((d.get('because') or '').split())[:400], 'dim')}")
        if d.get("reverses_if"):
            print(f"    {c('reverses if: ' + d['reverses_if'], 'yel')}")
        if d.get("blocks"):
            print(f"    {c('blocks: ' + ', '.join(d['blocks']), 'dim')}")


def cmd_findings():
    reg = load("findings")
    rule("FINDINGS")
    order = {"established": 0, "provisional": 1, "open": 2, "retracted": 3}
    for f in sorted(reg["findings"], key=lambda x: (order.get(x["status"], 9), x["id"])):
        # .get, not [], so a status nobody anticipated (e.g. superseded-by-F72)
        # renders plainly instead of crashing the whole board.
        col = {"established": "grn", "provisional": "yel",
               "open": "cyn", "retracted": "red"}.get(f["status"], "dim")
        print(f"\n {c(f['id'], 'b'):8s} {c(f['status'].upper(), col)}  {f['claim']}")
        print(f"    {c(' '.join(f['detail'].split())[:340], 'dim')}")
        print(f"    {c(f['where'], 'blu')}")


def cmd_check():
    """Where the registry and the disk disagree."""
    s, dcfg, mcfg, tcfg = state(), load("datasets"), load("models"), load("tasks")
    problems = []

    # jsonl corpora count as on disk too -- overrides warn about them (e.g. dataset/clean/mak)
    on_disk = {d["path"] for d in s["datasets"]} | {j["path"] for j in s.get("jsonl", [])}
    for p in (dcfg.get("overrides") or {}):
        if p not in on_disk:
            problems.append(("dataset override for a path not on disk", p))
    for d in s["datasets"]:
        if d.get("error"):
            problems.append(("dataset failed to load", f"{d['path']}: {d['error']}"))
        role, _, lang = classify(d["path"], dcfg)
        if role is None:
            problems.append(("no role rule matches", d["path"]))

    named = {m["name"] for m in s["models"]}
    for n in named - set(mcfg["models"]):
        problems.append(("model on disk, not in models.yaml", n))
    for n in set(mcfg["models"]) - named:
        problems.append(("model in models.yaml, not on disk", n))

    ids = {t["id"] for t in tcfg["tasks"]}
    for t in tcfg["tasks"]:
        for b in (t.get("blocked_by") or []):
            if b not in ids:
                problems.append(("task blocked_by an unknown id", f"{t['id']} -> {b}"))
        ev = t.get("evidence")
        if ev and not (ROOT / ev).exists():
            problems.append(("evidence path missing", f"{t['id']} -> {ev}"))
        if t["status"] == "done" and not ev:
            problems.append(("done with no evidence", t["id"]))

    rule("CHECK  --  registry vs disk")
    if not problems:
        print(c("  clean.", "grn"))
    for kind, detail in problems:
        print(f"  {c(kind, 'red')}: {detail}")
    print(f"\n  {len(problems)} issue(s). state.json generated {s['generated']}")
    return 1 if problems else 0


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "all":
        cmd_board(); cmd_next(); cmd_decisions(); cmd_data(); cmd_models()
        cmd_findings(); return cmd_check()
    fn = {"board": cmd_board, "next": cmd_next, "data": cmd_data,
          "models": cmd_models, "decisions": cmd_decisions,
          "findings": cmd_findings, "check": cmd_check}.get(cmd)
    if not fn:
        sys.exit(__doc__)
    return fn() or 0


if __name__ == "__main__":
    sys.exit(main())
