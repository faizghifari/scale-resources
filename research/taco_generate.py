#!/usr/bin/env python3
"""Self-contained generation runner for the taco container. STDLIB ONLY.

Runs detached on taco so a VPN drop on the operator's side cannot interrupt it
(the link goes down every ~12h). Nothing is streamed back mid-run: output lands
on taco's disk and is collected once the target is met.

DESIGN NOTES, all of them consequences of "this must survive five days":
  * Prompts are pre-rendered upstream (export_generation_bundle.py). This file
    contains no lexicon, retrieval or model logic that could drift.
  * RESUME is by completed index. Every shard line carries its prompt index; on
    restart the already-done indices are read back and skipped. Records are
    appended as they are produced, so a kill -9, an OOM or a host reboot costs
    at most the line in flight -- NOT the whole shard. It used to cost the
    whole shard: a 2026-09-28 reboot threw away 3,500 finished documents.
  * NO FILTERING. Everything generated is kept, including failures. Filtering
    happens back on the main host where GlotLID and s_disc live -- and the
    programme has already been bitten once by a filter that turned out to be
    wrong (F35/F38), so raw output that can be rescored later is the safer
    artifact.
  * Multiple servers are addressed round-robin, one per GPU. Because this runs
    INSIDE the container, it can use unpublished localhost ports.

    python3 taco_generate.py --bundle balinese_k4.jsonl.gz \\
        --servers 9001,9002,9003,9004 --target-tokens 100000000
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import queue
import random
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

STOP = threading.Event()


def log(msg):
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


def post(url, payload, timeout=180, retries=3):
    body = json.dumps(payload).encode()
    last = None
    for attempt in range(retries):
        if STOP.is_set():
            return None, "stopped"
        try:
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode()), None
        except Exception as e:                      # noqa: BLE001
            last = f"{type(e).__name__}: {e}"[:160]
            # a server can be mid-restart; back off rather than burning the item
            time.sleep(min(30, 2 ** attempt * 3))
    return None, last


def load_bundle(path):
    meta, items = None, []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o.get("_meta"):
                meta = o
            else:
                items.append(o)
    return meta, items


def done_indices(outdir):
    """(indices, chars) already generated, read back from existing shards.

    The character total matters as much as the index set: the run stops on a
    TOTAL token target, so a resumed process that counted only its own output
    would generate the full target AGAIN on top of what already exists. Every
    resume would overshoot, and repeated resumes would compound it.
    """
    done, chars = set(), 0
    if not os.path.isdir(outdir):
        return done, chars
    for fn in sorted(os.listdir(outdir)):
        if not fn.endswith(".jsonl"):
            continue
        try:
            with open(os.path.join(outdir, fn), encoding="utf-8") as f:
                for line in f:
                    try:
                        o = json.loads(line)
                        done.add(o["i"])
                        chars += len(o.get("text") or "")
                    except Exception:               # noqa: BLE001
                        pass                        # truncated tail line
        except OSError:
            pass
    return done, chars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--outdir", default="gen_out")
    ap.add_argument("--servers", default="9001",
                    help="comma-separated localhost ports, one per GPU")
    ap.add_argument("--workers-per-server", type=int, default=8)
    ap.add_argument("--target-tokens", type=int, default=100_000_000)
    ap.add_argument("--chars-per-token", type=float, default=3.99,
                    help="training-tokenizer ratio; ban_clean_v6 measures 3.99")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--repeat-penalty", type=float, default=1.0,
                    help="1.0 = off. A model CPT'd on a small corpus loops: the "
                         "Cirebonese-tuned Qwen3-4B degenerated on 27%% of "
                         "generations, and 365 of 532 failures ran to the token "
                         "cap rather than stopping.")
    # Sampler knobs for the lexical-breadth sweep (F71: the synthetic corpus is
    # not repetitive, it is vocabulary-poor, so the lever is whatever widens the
    # tail the sampler is allowed to reach). Each defaults to None = leave the
    # server default alone, so an omitted flag cannot silently change a run.
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--frequency-penalty", type=float, default=None,
                    help="Penalises a token in proportion to how often it has "
                         "already been used -- the most direct pressure on "
                         "vocabulary breadth, as opposed to repeat_penalty "
                         "which only suppresses verbatim loops.")
    ap.add_argument("--shard-size", type=int, default=5000)
    ap.add_argument("--passes", type=int, default=2,
                    help="re-walk the pool with new seeds if the target is unmet")
    a = ap.parse_args()

    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    signal.signal(signal.SIGINT, lambda *_: STOP.set())

    meta, items = load_bundle(a.bundle)
    ports = [p.strip() for p in a.servers.split(",") if p.strip()]
    os.makedirs(a.outdir, exist_ok=True)

    already, prior_chars = done_indices(a.outdir)
    log(f"bundle: {meta['lang']} k={meta['parallel_k']} n={len(items):,}")
    log(f"servers: {ports}  workers/server: {a.workers_per_server}")
    log(f"resuming: {len(already):,} indices already done, "
        f"~{prior_chars/a.chars_per_token/1e6:.2f}M tokens already on disk")

    # (index, pass) work list; pass>0 re-uses an exemplar with a different seed
    work = queue.Queue()
    for p in range(a.passes):
        for it in items:
            key = it["i"] if p == 0 else it["i"] + len(items) * p
            if key in already:
                continue
            work.put((key, p, it))
    log(f"queued: {work.qsize():,} items across {a.passes} pass(es)")

    lock = threading.Lock()
    # seed from prior output so the target is a TOTAL, not per-session
    state = {"chars": prior_chars, "docs": 0, "err": 0,
             "shard": 0, "t0": time.time(), "prior": prior_chars}
    target_chars = a.target_tokens * a.chars_per_token

    # continue shard numbering rather than overwriting existing shards
    _existing = [f for f in os.listdir(a.outdir) if f.startswith("shard_")]
    state["shard"] = len(_existing)

    # Records are appended to the current shard AS THEY ARRIVE, not buffered
    # until a shard is full. The old writer held up to shard_size records in
    # memory and wrote them in one go, so any interruption threw away every
    # finished document since the last shard boundary -- the 2026-09-28 reboot
    # destroyed 3,500 already-generated documents on apple that way, and only
    # a SIGINT (KeyboardInterrupt) ever flushed the buffer.
    #
    # done_indices() already tolerates a truncated tail line, so a half-written
    # shard resumes cleanly; shard numbering starts past any existing file, so
    # a partial shard from a previous run is never overwritten.
    state["fh"] = None
    state["in_shard"] = 0

    def close_shard():
        if state["fh"] is None:
            return
        state["fh"].flush()
        os.fsync(state["fh"].fileno())
        state["fh"].close()
        log(f"wrote shard_{state['shard']:05d}.jsonl ({state['in_shard']} docs)")
        state["fh"] = None
        state["shard"] += 1
        state["in_shard"] = 0

    def write_rec(rec):
        if state["fh"] is None:
            fn = os.path.join(a.outdir, f"shard_{state['shard']:05d}.jsonl")
            state["fh"] = open(fn, "a", encoding="utf-8")
            state["in_shard"] = 0
        state["fh"].write(json.dumps(rec, ensure_ascii=False) + "\n")
        # fsync EVERY record, not on a timer. flush() only reaches the page
        # cache, which survives a process kill but NOT an unclean power cut --
        # and on 2026-09-29 apple/stew started hard-resetting every 10-30 min,
        # which rolled a freshly written shard back to 0 bytes. At ~1-2 docs/s
        # per host an fsync per ~1.5 KB line costs nothing measurable, and it
        # is the only thing that makes a record durable against a reset.
        state["fh"].flush()
        os.fsync(state["fh"].fileno())
        state["in_shard"] += 1
        if state["in_shard"] >= a.shard_size:
            close_shard()

    def flush(force=False):
        # retained for the shutdown path: close the partial shard durably
        if force:
            close_shard()

    def worker(port):
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        while not STOP.is_set():
            try:
                key, p, it = work.get_nowait()
            except queue.Empty:
                return
            payload = {
                "model": "gen",
                "messages": [{"role": "system", "content": meta["system"]},
                             {"role": "user", "content": it["user"]}],
                "max_tokens": a.max_tokens,
                "temperature": a.temperature,
                "seed": (key * 2654435761) % (2 ** 31),
                # Gemma-SEA-LION is a thinking model: without this it spends the
                # whole budget on English chain-of-thought and returns nothing.
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if a.repeat_penalty != 1.0:
                payload["repeat_penalty"] = a.repeat_penalty
            # NOTE the underscore names. This loop originally bound `key`,
            # which SHADOWED the work-item key unpacked above, so the record
            # written further down got "i": "frequency_penalty" instead of the
            # item key. The seed is computed before this point and was never
            # affected, and nothing downstream reads "i" -- but the field was
            # wrong in every run between the sampler-flag patch and this fix.
            for _attr in ("top_p", "top_k", "min_p",
                          "presence_penalty", "frequency_penalty"):
                _v = getattr(a, _attr)
                if _v is not None:
                    payload[_attr] = _v
            out, err = post(url, payload)
            if out is None:
                with lock:
                    state["err"] += 1
                continue
            try:
                text = (out["choices"][0]["message"].get("content") or "").strip()
                usage = out.get("usage") or {}
            except Exception:                        # noqa: BLE001
                with lock:
                    state["err"] += 1
                continue
            # finish_reason is recorded because inferring truncation from the
            # token count alone is guesswork -- "length" vs "stop" is the thing
            # that actually distinguishes a cut-off generation from a clean one
            # (F48).
            rec = {"i": key, "src_i": it["i"], "pass": p, "latent": it.get("latent"),
                   "text": text, "completion_tokens": usage.get("completion_tokens"),
                   "finish_reason": (out["choices"][0].get("finish_reason"))}
            with lock:
                write_rec(rec)
                state["chars"] += len(text)
                state["docs"] += 1
                if state["docs"] % 500 == 0:
                    el = time.time() - state["t0"]
                    est = state["chars"] / a.chars_per_token
                    session = (state["chars"] - state["prior"]) / el
                    log(f"{state['docs']:,} docs this session | ~{est/1e6:.2f}M tok total "
                        f"({state['chars']/target_chars*100:.1f}% of target) | "
                        f"{session:.0f} ch/s | err {state['err']}")
                if state["chars"] >= target_chars:
                    STOP.set()

    # A reboot sends SIGTERM, which Python's default handler turns into an
    # immediate exit -- no KeyboardInterrupt, so the shutdown flush below never
    # ran and the open shard was left unclosed. Treating SIGTERM like Ctrl-C
    # gives the run a chance to close its shard durably before the host goes.
    def _on_term(_signum, _frame):
        log("SIGTERM received -- stopping and closing the open shard")
        STOP.set()
    signal.signal(signal.SIGTERM, _on_term)

    threads = []
    for port in ports:
        for _ in range(a.workers_per_server):
            t = threading.Thread(target=worker, args=(port,), daemon=True)
            t.start()
            threads.append(t)
    try:
        while any(t.is_alive() for t in threads) and not STOP.is_set():
            time.sleep(5)
    except KeyboardInterrupt:
        STOP.set()
    for t in threads:
        t.join(timeout=30)

    with lock:
        flush(force=True)
    est = state["chars"] / a.chars_per_token
    log(f"DONE  {state['docs']:,} docs  ~{est/1e6:.2f}M tokens  "
        f"errors {state['err']}  shards {state['shard']}")
    with open(os.path.join(a.outdir, "_status.json"), "w") as f:
        json.dump({"docs": state["docs"], "chars": state["chars"],
                   "est_tokens": int(est), "errors": state["err"],
                   "shards": state["shard"], "lang": meta["lang"],
                   "parallel_k": meta["parallel_k"],
                   # The sampler settings ARE the variable in the lexical
                   # breadth sweep, so a shard directory that does not record
                   # them cannot be compared against another one later.
                   "sampler": {"temperature": a.temperature,
                               "repeat_penalty": a.repeat_penalty,
                               "top_p": a.top_p, "top_k": a.top_k,
                               "min_p": a.min_p,
                               "presence_penalty": a.presence_penalty,
                               "frequency_penalty": a.frequency_penalty,
                               "max_tokens": a.max_tokens},
                   "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "complete": est >= a.target_tokens * 0.98}, f, indent=1)


if __name__ == "__main__":
    main()
