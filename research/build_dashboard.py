#!/usr/bin/env python
"""Render research/dashboard.html from the registry plus the disk scan.

    python research/scan.py && python research/build_dashboard.py

The page is a pure function of research/state.json and research/registry/*.yaml.
Nothing is written by hand into the HTML, so regenerating after any change is
always safe and always correct.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REG = ROOT / "research" / "registry"
OUT = ROOT / "research" / "dashboard.html"

MARK = {"done": "done", "doing": "running", "todo": "ready",
        "blocked": "blocked", "dropped": "dropped", "superseded": "superseded"}


def load(n):
    return yaml.safe_load((REG / f"{n}.yaml").read_text(encoding="utf-8"))


def e(s):
    return html.escape(str(s if s is not None else ""))


def tidy(s):
    return e(" ".join(str(s or "").split()))


def human(n):
    for u, d in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= d:
            return f"{n / d:.1f}{u}"
    return str(int(n))


def mb(n):
    return f"{n / 1e6:,.1f} MB" if n < 1e9 else f"{n / 1e9:,.2f} GB"


def classify(path, cfg):
    role = None
    best = -1
    for r in cfg["roles"]:
        if path.startswith(r["match"]) and len(r["match"]) > best:
            best, role = len(r["match"]), r["role"]
    lang = None
    low = path.lower()
    for t in cfg["language_tokens"]:
        if t["token"] in low:
            lang = t["lang"]
            break
    return role or "unclassified", lang


# ---------------------------------------------------------------- sections

def sec_headline(st, tasks, dcfg):
    ts = tasks["tasks"]
    done = sum(1 for t in ts if t["status"] == "done")
    open_d = sum(1 for d in dcfg["decisions"] if d["status"] == "open")
    total_b = sum(x.get("bytes") or 0 for x in st["datasets"])
    total_b += sum(x.get("bytes") or 0 for x in st["jsonl"])
    cells = [
        (f"{done}/{len(ts)}", "tasks done"),
        (str(sum(1 for t in ts if t["status"] in ("todo", "doing"))), "open now"),
        (str(sum(1 for t in ts if t["status"] == "blocked")), "blocked"),
        (str(open_d), "decisions open"),
        (str(len(st["datasets"])), "datasets"),
        (mb(total_b), "on disk"),
        (str(len(st["models"])), "models"),
        (str(len(st["results"])), "result files"),
    ]
    body = "".join(
        f'<div class="stat"><b>{e(v)}</b><span>{e(k)}</span></div>' for v, k in cells)
    return f'<section class="stats">{body}</section>'


def sec_next(tasks):
    idx = {t["id"]: t for t in tasks["tasks"]}
    ready = [t for t in tasks["tasks"]
             if t["status"] in ("todo", "doing")
             and all(idx.get(b, {}).get("status") == "done"
                     for b in (t.get("blocked_by") or []))]
    lanes: dict[str, list] = {}
    for t in ready:
        lanes.setdefault(t.get("lane", "?"), []).append(t)

    cols = ""
    for lane, rows in lanes.items():
        items = ""
        for t in rows:
            items += (
                f'<li class="s-{t["status"]}"><div class="tid">{e(t["id"])}'
                f'<span class="pill p-{t["status"]}">{MARK[t["status"]]}</span>'
                + (f'<span class="prog">{e(t.get("progress"))}</span>' if t.get("progress") else "")
                + (f'<span class="deleg dg-{e(t["delegate"])}">{e(t["delegate"])}</span>'
                   if t.get("delegate") else "")
                + f'</div><div class="tt">{e(t["title"])}</div>'
                f'<p>{tidy(t.get("note"))}</p></li>')
        cols += (f'<div class="lane"><h3>{e(lane)}</h3>'
                 f'<div class="lanenote">runs concurrently with the other lanes</div>'
                 f'<ul class="tasklist">{items}</ul></div>')
    return (
        '<section id="next"><h2>Runnable right now</h2>'
        '<p class="lede">Nothing upstream blocks these. Lanes are the concurrency '
        'unit: a GPU task and a network task can run together; two GPU tasks cannot.</p>'
        f'<div class="lanes">{cols}</div></section>')


def sec_board(tasks):
    idx = {t["id"]: t for t in tasks["tasks"]}
    stages = tasks["stages"]
    out = ""
    for sid, meta in stages.items():
        rows = [t for t in tasks["tasks"] if t["stage"] == sid]
        if not rows:
            continue
        order = {"doing": 0, "todo": 1, "blocked": 2, "done": 3, "dropped": 4}
        rows.sort(key=lambda t: (order.get(t["status"], 9), t["id"]))
        done = sum(1 for t in rows if t["status"] == "done")
        pct = int(100 * done / len(rows))
        trs = ""
        for t in rows:
            blk = ", ".join(t.get("blocked_by") or [])
            blocked_html = (f'<span class="blk">waits on {e(blk)}</span>' if blk else "")
            trs += (
                f'<tr class="s-{t["status"]}">'
                f'<td class="c-id">{e(t["id"])}</td>'
                f'<td class="c-st"><span class="pill p-{t["status"]}">{MARK[t["status"]]}</span></td>'
                f'<td class="c-lane"><span class="lanetag">{e(t.get("lane", ""))}</span></td>'
                f'<td class="c-t"><b>{e(t["title"])}</b>{blocked_html}'
                f'<p>{tidy(t.get("note"))}</p>'
                + (f'<code class="ev">{e(t.get("evidence"))}</code>' if t.get("evidence") else "")
                + '</td>'
                f'<td class="c-eff">{e(t.get("effort", ""))}</td></tr>')
        out += (
            f'<div class="stage"><div class="stagehead">'
            f'<h3><span class="sid">{e(sid)}</span> {e(meta["title"])}</h3>'
            f'<div class="bar"><i style="width:{pct}%"></i></div>'
            f'<span class="barlab">{done}/{len(rows)}</span></div>'
            f'<div class="gate"><b>gate</b> {tidy(meta.get("gate"))}</div>'
            f'<table class="board">{trs}</table></div>')
    return f'<section id="board"><h2>The board</h2>{out}</section>'


def sec_decisions(dcfg):
    out = ""
    for d in dcfg["decisions"]:
        extra = ""
        if d.get("reverses_if"):
            extra += f'<div class="rev"><b>reverses if</b> {tidy(d["reverses_if"])}</div>'
        if d.get("alternative"):
            extra += f'<div class="rev"><b>alternative</b> {tidy(d["alternative"])}</div>'
        if d.get("blocks"):
            extra += f'<div class="blocksline">blocks {e(", ".join(d["blocks"]))}</div>'
        out += (
            f'<article class="dec d-{d["status"]}">'
            f'<div class="dhead"><span class="did">{e(d["id"])}</span>'
            f'<span class="pill p-{d["status"]}">{e(d["status"])}</span></div>'
            f'<h3>{e(d["question"])}</h3>'
            f'<div class="rec">{tidy(d.get("recommendation"))}</div>'
            f'<p>{tidy(d.get("because"))}</p>{extra}</article>')
    return ('<section id="decisions"><h2>Decisions</h2>'
            '<p class="lede">A decision leaves this list only by being made. '
            '<em>recommended</em> means there is a reason on record but no confirmation — '
            'provisional in writing.</p>'
            f'<div class="decgrid">{out}</div></section>')


def sec_data(st, dcfg):
    ov = dcfg.get("overrides") or {}
    langs = dcfg["languages"]
    groups: dict[str, list] = {}
    per: dict[str, list] = {}
    for d in st["datasets"]:
        role, lang = classify(d["path"], dcfg)
        d["_role"], d["_lang"] = role, lang
        groups.setdefault(role, []).append(d)
        if role in ("pretrain", "raw"):
            per.setdefault(lang or "?", []).append(d)
    # JSONL corpora count too: the expansion languages were pulled as JSONL.
    for j in st.get("jsonl", []):
        role, lang = classify(j["path"], dcfg)
        if role in ("pretrain", "raw"):
            per.setdefault(lang or "?", []).append(j)

    # language supply table -- the number S2 exists to move
    lrows = ""
    for code, meta in langs.items():
        if meta.get("cell") not in ("full", "case-study", "neighbour"):
            continue
        sets = per.get(code, [])
        b = sum(x.get("bytes") or 0 for x in sets)
        state_cls = "ok" if sets else "none"
        val = mb(b) if sets else "nothing on disk"
        lrows += (
            f'<tr class="l-{state_cls}"><td><b>{e(code)}</b></td>'
            f'<td>{e(meta["name"])}</td>'
            f'<td class="sub">{e(meta.get("subgroup", ""))}</td>'
            f'<td><span class="celltag c-{e(meta.get("cell"))}">{e(meta.get("cell"))}</span></td>'
            f'<td class="num">{len(sets) or ""}</td>'
            f'<td class="num {"miss" if not sets else ""}">{e(val)}</td>'
            f'<td class="sub">{e(meta.get("neighbour", ""))}</td></tr>')

    # role groups
    gout = ""
    for role in sorted(groups, key=lambda r: -sum(x.get("bytes") or 0 for x in groups[r])):
        rows = sorted(groups[role], key=lambda x: -(x.get("bytes") or 0))
        tot = sum(x.get("bytes") or 0 for x in rows)
        trs = ""
        for d in rows:
            o = ov.get(d["path"], {})
            cls = " flagged" if (o.get("warn") or o.get("status") in
                                 ("quarantined", "superseded")) else ""
            note = ""
            if o.get("warn"):
                note = f'<div class="warn">{tidy(o["warn"])}</div>'
            elif o.get("note"):
                note = f'<div class="dnote">{tidy(o["note"])}</div>'
            trs += (
                f'<tr class="{cls.strip()}"><td class="lg">{e(d["_lang"] or "—")}</td>'
                f'<td class="c-t"><code>{e(d["path"])}</code>{note}</td>'
                f'<td class="num">{d.get("rows") or 0:,}</td>'
                f'<td class="num">{mb(d.get("bytes") or 0)}</td>'
                f'<td class="num sub">{human(d.get("est_tokens") or 0)}</td></tr>')
        gout += (
            f'<details class="rolegrp"{" open" if role in ("pretrain", "eval") else ""}>'
            f'<summary><b>{e(role)}</b><span class="sub">{len(rows)} sets · '
            f'{mb(tot)} · ~{human(sum(x.get("est_tokens") or 0 for x in rows))} tok est.</span></summary>'
            f'<table class="dtab"><thead><tr><th></th><th>path</th><th class="num">rows</th>'
            f'<th class="num">bytes</th><th class="num">tok est.</th></tr></thead>'
            f'<tbody>{trs}</tbody></table></details>')

    jrows = ""
    for j in st["jsonl"]:
        jrows += (f'<tr><td class="c-t"><code>{e(j["path"])}</code></td>'
                  f'<td class="num">{j["files"]:,}</td>'
                  f'<td class="num">{mb(j["bytes"])}</td>'
                  f'<td class="num sub">~{j.get("rows", 0):,}</td></tr>')

    return (
        '<section id="data"><h2>Data</h2>'
        '<p class="lede">Every row count and byte figure on this page is read from disk '
        f'by <code>research/scan.py</code>, last on {e(st["generated"][:16].replace("T", " "))} UTC. '
        'Token figures are estimates at 3.6 chars/token derived from bytes — planning aids, '
        'never corpus sizes for a paper.</p>'
        '<h3 class="sh">Supply per language</h3>'
        '<table class="ltab"><thead><tr><th>code</th><th>language</th><th>subgroup</th>'
        '<th>role</th><th class="num">sets</th><th class="num">pretrain + raw</th>'
        '<th>neighbour</th></tr></thead><tbody>'
        f'{lrows}</tbody></table>'
        f'<h3 class="sh">By role</h3>{gout}'
        '<h3 class="sh">JSONL stores</h3>'
        '<p class="lede">Aggregated per directory. Row counts are estimated from mean line '
        'length — 84 GB is too much to count exactly on every scan.</p>'
        '<table class="dtab"><thead><tr><th>path</th><th class="num">files</th>'
        f'<th class="num">bytes</th><th class="num">rows est.</th></tr></thead><tbody>{jrows}</tbody></table>'
        '</section>')


def sec_models(st, mcfg):
    ann = mcfg["models"]
    cards = ""
    for m in st["models"]:
        a = ann.get(m["name"], {})
        specs = [
            f'{human(m.get("params") or 0)} params',
            f'{e(m.get("arch"))}',
            f'h{m.get("hidden_size")} · L{m.get("num_hidden_layers")} · v{m.get("vocab_size")}',
            f'{m.get("global_step")} steps / {m.get("epoch")} ep'
            + (f' ({m.get("steps_per_epoch")}/ep)' if m.get("steps_per_epoch") else ""),
        ]
        loss = f'eval loss <b>{m.get("eval_loss")}</b>'
        if m.get("best_eval_loss") not in (None, m.get("eval_loss")):
            loss += f' · best {m.get("best_eval_loss")} @ {e(m.get("best_checkpoint"))}'
        rows = ""
        if a.get("mixture"):
            rows += f'<div class="kv"><b>mixture</b><span>{tidy(a["mixture"])}</span></div>'
        if a.get("hparams"):
            rows += f'<div class="kv"><b>hparams</b><span>{tidy(a["hparams"])}</span></div>'
        if a.get("result"):
            rows += f'<div class="kv"><b>result</b><span>{tidy(a["result"])}</span></div>'
        if a.get("tokenizer"):
            rows += f'<div class="kv"><b>tokenizer</b><span><code>{e(a["tokenizer"])}</code></span></div>'
        warn = f'<div class="warn">{tidy(a["warn"])}</div>' if a.get("warn") else ""
        cards += (
            f'<article class="mcard m-{e(a.get("status", "unannotated"))}">'
            f'<div class="dhead"><h3>{e(m["name"])}</h3>'
            f'<span class="pill p-{e(a.get("status", "todo"))}">{e(a.get("status", "unannotated"))}</span></div>'
            f'<p class="purpose">{tidy(a.get("purpose"))}</p>'
            f'<div class="specs">{" · ".join(specs)}</div>'
            f'<div class="specs">{loss}</div>{rows}{warn}</article>')

    grows = ""
    for name, g in (mcfg.get("generators") or {}).items():
        detail = tidy(g.get("result") or g.get("note") or "")
        if g.get("warn"):
            detail += f'<div class="warn">{tidy(g["warn"])}</div>'
        grows += (f'<tr class="g-{e(g.get("status"))}"><td><span class="pill p-{e(g.get("status"))}">'
                  f'{e(g.get("status"))}</span></td><td><b>{e(name)}</b>'
                  f'<span class="sub"> {e(g.get("kind"))}</span></td>'
                  f'<td class="c-t">{detail}</td></tr>')

    toks = st["tokenizers"]
    fams = sorted({t["family"] for t in toks})
    return (
        '<section id="models"><h2>Models</h2>'
        '<p class="lede">Parameter counts, steps and losses are read from '
        '<code>config.json</code>, the safetensors header and <code>trainer_state.json</code>. '
        'Purpose and data mixture are the part only a person can write down — and the part '
        'that is impossible to reconstruct six months later.</p>'
        f'<div class="mgrid">{cards}</div>'
        '<h3 class="sh">Generator candidates</h3>'
        f'<table class="dtab gtab"><tbody>{grows}</tbody></table>'
        f'<h3 class="sh">Tokenizers</h3><p class="lede">{len(toks)} across '
        f'{len(fams)} families ({e(", ".join(fams))}); v3 is current.</p>'
        '</section>')


def sec_findings(fcfg):
    order = {"established": 0, "provisional": 1, "open": 2, "retracted": 3}
    rows = ""
    for f in sorted(fcfg["findings"], key=lambda x: (order.get(x["status"], 9), x["id"])):
        rows += (
            f'<article class="find f-{f["status"]}">'
            f'<div class="dhead"><span class="did">{e(f["id"])}</span>'
            f'<span class="pill p-{f["status"]}">{e(f["status"])}</span></div>'
            f'<h3>{e(f["claim"])}</h3><p>{tidy(f["detail"])}</p>'
            f'<code class="ev">{e(f["where"])}</code></article>')
    return ('<section id="findings"><h2>Findings</h2>'
            '<p class="lede">Retracted findings are kept on purpose. Three headline '
            'conclusions in this programme inverted when the eval ruler changed from '
            'in-distribution to out-of-distribution perplexity; deleting them is how '
            'they get re-derived.</p>'
            f'<div class="findgrid">{rows}</div></section>')


CSS = """
:root{
  --ink:#141a1c; --ink2:#3b4a4e; --ink3:#6b7d81;
  --bg:#f5f4f0; --card:#ffffff; --line:#dcdcd4; --line2:#ecebe4;
  --accent:#0d6a68; --accent-soft:#e2efee;
  --amber:#8a6410; --amber-soft:#faf1dc;
  --rust:#9c3a24; --rust-soft:#fbe9e3;
  --mute:#8b9498; --mute-soft:#eeedE8;
  --mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
  --sans:"Public Sans",system-ui,-apple-system,Segoe UI,sans-serif;
  --serif:"Newsreader",Georgia,"Times New Roman",serif;
}
@media (prefers-color-scheme:dark){
 :root:not([data-theme="light"]){
  --ink:#e8e9e4; --ink2:#b3bdbd; --ink3:#8b9797;
  --bg:#121618; --card:#191e20; --line:#2b3335; --line2:#232a2c;
  --accent:#5bbdb4; --accent-soft:#17302f;
  --amber:#dcae5d; --amber-soft:#302713;
  --rust:#e08b73; --rust-soft:#331d17;
  --mute:#6e7a7c; --mute-soft:#20272a;
 }}
:root[data-theme="dark"]{
  --ink:#e8e9e4; --ink2:#b3bdbd; --ink3:#8b9797;
  --bg:#121618; --card:#191e20; --line:#2b3335; --line2:#232a2c;
  --accent:#5bbdb4; --accent-soft:#17302f;
  --amber:#dcae5d; --amber-soft:#302713;
  --rust:#e08b73; --rust-soft:#331d17;
  --mute:#6e7a7c; --mute-soft:#20272a;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);
  font-size:15px;line-height:1.55;-webkit-font-smoothing:antialiased}
.wrap{max-width:1180px;margin:0 auto;padding:0 24px 96px}
code,.num,.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
a{color:var(--accent)}

header.top{padding:56px 0 28px;border-bottom:1px solid var(--line)}
header.top h1{font-family:var(--serif);font-weight:500;font-size:clamp(30px,4.4vw,46px);
  line-height:1.08;margin:0 0 10px;letter-spacing:-.015em;text-wrap:balance}
header.top .sub{color:var(--ink3);max-width:66ch;margin:0}
.gen{font-family:var(--mono);font-size:11.5px;color:var(--ink3);
  text-transform:uppercase;letter-spacing:.09em;margin-bottom:16px}

.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(112px,1fr));
  gap:1px;background:var(--line);border:1px solid var(--line);margin:28px 0 0}
.stat{background:var(--card);padding:14px 16px}
.stat b{display:block;font-family:var(--mono);font-size:21px;letter-spacing:-.02em}
.stat span{display:block;font-size:11px;color:var(--ink3);text-transform:uppercase;
  letter-spacing:.07em;margin-top:2px}

nav.jump{position:sticky;top:0;z-index:5;background:var(--bg);
  border-bottom:1px solid var(--line);padding:10px 0;margin-bottom:8px;
  display:flex;gap:18px;flex-wrap:wrap}
nav.jump a{font-size:12.5px;text-transform:uppercase;letter-spacing:.07em;
  text-decoration:none;color:var(--ink3)}
nav.jump a:hover{color:var(--accent)}

section{padding:44px 0 8px;border-bottom:1px solid var(--line2)}
section h2{font-family:var(--serif);font-weight:500;font-size:27px;margin:0 0 6px;
  letter-spacing:-.01em}
h3.sh{font-family:var(--serif);font-weight:500;font-size:19px;margin:32px 0 10px}
.lede{color:var(--ink2);max-width:74ch;margin:0 0 18px}

.pill{display:inline-block;font-family:var(--mono);font-size:10.5px;
  text-transform:uppercase;letter-spacing:.06em;padding:2px 7px;border-radius:2px;
  border:1px solid transparent;white-space:nowrap}
.p-done,.p-established,.p-reference,.p-decided,.p-evaluated,.p-active
  {background:var(--mute-soft);color:var(--ink3);border-color:var(--line)}
.p-doing,.p-running{background:var(--accent-soft);color:var(--accent);border-color:var(--accent)}
.p-todo,.p-ready,.p-queued,.p-provisional,.p-recommended,.p-diagnostic,.p-unannotated
  {background:var(--amber-soft);color:var(--amber);border-color:var(--amber)}
.p-blocked,.p-open,.p-retracted,.p-confounded,.p-quarantined,.p-load-bearing
  {background:var(--rust-soft);color:var(--rust);border-color:var(--rust)}
.p-dropped,.p-superseded,.p-retired{background:var(--mute-soft);color:var(--mute)}

.lanes{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:20px}
.lane{background:var(--card);border:1px solid var(--line);padding:18px 20px}
.lane h3{margin:0;font-family:var(--mono);font-size:13px;text-transform:uppercase;
  letter-spacing:.1em;color:var(--accent)}
.lanenote{font-size:11.5px;color:var(--ink3);margin:2px 0 14px}
.tasklist{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:16px}
.tasklist li{border-top:1px solid var(--line2);padding-top:12px}
.tasklist li:first-child{border-top:0;padding-top:0}
.tid{font-family:var(--mono);font-size:12px;color:var(--ink3);
  display:flex;align-items:center;gap:8px;margin-bottom:3px}
.prog{color:var(--accent);font-size:11px}
.tt{font-weight:600;margin-bottom:4px}
.tasklist p{margin:0;font-size:13px;color:var(--ink2)}

.stage{margin-bottom:30px}
.stagehead{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:6px}
.stagehead h3{margin:0;font-family:var(--serif);font-weight:500;font-size:20px}
.sid{font-family:var(--mono);font-size:13px;color:var(--accent);margin-right:6px}
.bar{flex:1;min-width:110px;height:4px;background:var(--line);position:relative}
.bar i{position:absolute;inset:0 auto 0 0;background:var(--accent)}
.barlab{font-family:var(--mono);font-size:11.5px;color:var(--ink3)}
.gate{font-size:12.5px;color:var(--ink2);background:var(--mute-soft);
  border-left:2px solid var(--line);padding:8px 12px;margin-bottom:10px;max-width:96ch}
.gate b{font-family:var(--mono);font-size:10.5px;text-transform:uppercase;
  letter-spacing:.08em;color:var(--ink3);margin-right:8px}

table{width:100%;border-collapse:collapse;font-size:13.5px}
.board td{border-top:1px solid var(--line2);padding:11px 10px;vertical-align:top}
.board tr:first-child td{border-top:1px solid var(--line)}
.board .c-id{font-family:var(--mono);font-size:12.5px;color:var(--ink3);width:56px}
.board .c-st{width:82px}.board .c-lane{width:78px}.board .c-eff{width:56px;
  font-family:var(--mono);font-size:11.5px;color:var(--ink3)}
.board .c-t p{margin:3px 0 0;color:var(--ink2);font-size:13px;max-width:84ch}
.board tr.s-done td{color:var(--ink3)}
.board tr.s-done .c-t b{font-weight:500}
.lanetag{font-family:var(--mono);font-size:10.5px;color:var(--ink3);display:block}
.deleg{font-family:var(--mono);font-size:9.5px;text-transform:uppercase;
  letter-spacing:.06em;padding:1px 5px;border:1px solid var(--line);
  display:inline-block;margin-top:3px;color:var(--ink3)}
.dg-lead{border-color:var(--amber);color:var(--amber)}
.dg-hermes{border-color:var(--accent);color:var(--accent)}
.dg-script{border-color:var(--line);color:var(--mute)}
.blk{font-family:var(--mono);font-size:11px;color:var(--rust);margin-left:8px}
.ev{display:inline-block;font-size:11px;color:var(--ink3);margin-top:5px;word-break:break-all}

.decgrid,.findgrid,.mgrid{display:grid;gap:16px;
  grid-template-columns:repeat(auto-fit,minmax(330px,1fr))}
.dec,.find,.mcard{background:var(--card);border:1px solid var(--line);padding:18px 20px}
.dec.d-open,.find.f-retracted{border-left:3px solid var(--rust)}
.dec.d-recommended,.find.f-provisional{border-left:3px solid var(--amber)}
.dec.d-decided,.find.f-established{border-left:3px solid var(--line)}
.find.f-open{border-left:3px solid var(--accent)}
.dhead{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:6px}
.did{font-family:var(--mono);font-size:12px;color:var(--ink3)}
.dec h3,.find h3,.mcard h3{font-size:15.5px;margin:0 0 8px;line-height:1.35;text-wrap:balance}
.dec .rec{font-weight:600;color:var(--accent);margin-bottom:8px;font-size:14px}
.dec p,.find p{margin:0;color:var(--ink2);font-size:13px}
.rev,.blocksline{margin-top:9px;font-size:12.5px;color:var(--ink2);
  border-top:1px dashed var(--line);padding-top:8px}
.rev b{font-family:var(--mono);font-size:10.5px;text-transform:uppercase;
  letter-spacing:.07em;color:var(--amber);margin-right:6px}
.blocksline{font-family:var(--mono);font-size:11px;color:var(--ink3)}

.ltab th,.ltab td{padding:9px 10px;border-bottom:1px solid var(--line2);text-align:left}
.ltab th{font-family:var(--mono);font-size:10.5px;text-transform:uppercase;
  letter-spacing:.07em;color:var(--ink3);border-bottom:1px solid var(--line)}
.ltab .num,.dtab .num,td.num,th.num{text-align:right;font-family:var(--mono);
  font-variant-numeric:tabular-nums}
.ltab tr.l-none td{color:var(--rust)}
td.miss{color:var(--rust);font-weight:600}
.celltag{font-family:var(--mono);font-size:10.5px;padding:1px 6px;border:1px solid var(--line);
  color:var(--ink3)}
.celltag.c-full{border-color:var(--accent);color:var(--accent)}
.sub{color:var(--ink3);font-size:12px}

.rolegrp{background:var(--card);border:1px solid var(--line);margin-bottom:8px}
.rolegrp>summary{cursor:pointer;padding:11px 16px;display:flex;gap:12px;
  align-items:baseline;justify-content:space-between}
.rolegrp>summary b{font-family:var(--mono);font-size:12px;text-transform:uppercase;
  letter-spacing:.08em}
.dtab{margin:0}
.dtab th{font-family:var(--mono);font-size:10px;text-transform:uppercase;
  letter-spacing:.07em;color:var(--ink3);text-align:left;padding:6px 10px;
  border-top:1px solid var(--line);border-bottom:1px solid var(--line2)}
.dtab td{padding:7px 10px;border-bottom:1px solid var(--line2);vertical-align:top}
.dtab code{font-size:11.5px;word-break:break-all}
.dtab td.lg{font-family:var(--mono);font-size:11px;color:var(--ink3);width:40px}
.dtab tr.flagged{background:var(--rust-soft)}
.gtab td{vertical-align:top}
.warn{margin-top:7px;font-size:12.5px;color:var(--rust);background:var(--rust-soft);
  border-left:2px solid var(--rust);padding:7px 10px}
.dnote{margin-top:5px;font-size:12px;color:var(--ink3);max-width:90ch}

.mcard .purpose{margin:0 0 8px;font-size:13.5px;color:var(--ink2)}
.mcard .specs{font-family:var(--mono);font-size:11.5px;color:var(--ink3);margin-bottom:3px}
.kv{display:flex;gap:10px;margin-top:8px;font-size:12.5px;border-top:1px solid var(--line2);
  padding-top:7px}
.kv b{font-family:var(--mono);font-size:10.5px;text-transform:uppercase;
  letter-spacing:.07em;color:var(--ink3);flex:0 0 62px}
.kv span{color:var(--ink2)}

.scroll{overflow-x:auto}
footer{padding:36px 0 0;color:var(--ink3);font-size:12.5px;max-width:80ch}
footer code{font-size:12px}
@media (max-width:700px){
  .board .c-lane,.board .c-eff{display:none}
  .wrap{padding:0 16px 64px}
}
"""


def main():
    st = json.loads((ROOT / "research" / "state.json").read_text(encoding="utf-8"))
    tasks, dcfg, fcfg, mcfg, dscfg = (load("tasks"), load("decisions"),
                                      load("findings"), load("models"),
                                      load("datasets"))

    body = "".join([
        '<div class="wrap">',
        '<header class="top">',
        f'<div class="gen">state read from disk · {e(st["generated"][:16].replace("T", " "))} UTC</div>',
        '<h1>Scaling Resources for Low-Resource Languages</h1>',
        '<p class="sub">Synthetic data, neighbour-language transfer and a usable model for '
        'Balinese, Cirebonese, Minangkabau, Acehnese and Buginese. This page is generated — '
        'facts from a disk scan, judgement from five YAML files. Nothing here is typed by hand.</p>',
        sec_headline(st, tasks, dcfg),
        '</header>',
        '<nav class="jump">'
        '<a href="#next">runnable now</a><a href="#board">board</a>'
        '<a href="#decisions">decisions</a><a href="#data">data</a>'
        '<a href="#models">models</a><a href="#findings">findings</a></nav>',
        sec_next(tasks),
        sec_board(tasks),
        sec_decisions(dcfg),
        f'<div class="scroll">{sec_data(st, dscfg)}</div>',
        sec_models(st, mcfg),
        sec_findings(fcfg),
        '<footer><p>Regenerate with '
        '<code>python research/scan.py &amp;&amp; python research/build_dashboard.py</code>. '
        'Edit <code>research/registry/*.yaml</code> to change anything on this page; '
        'run <code>python research/status.py check</code> to find where the registry and '
        'the disk disagree.</p></footer>',
        '</div>',
    ])

    page = (f'<title>Scale Resources Workspace</title>\n'
            '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
            '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
            'family=Newsreader:opsz,wght@6..72,400;6..72,500&'
            'family=Public+Sans:wght@400;500;600&'
            'family=JetBrains+Mono:wght@400;500&display=swap">\n'
            f'<style>{CSS}</style>\n{body}\n')
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}  ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
