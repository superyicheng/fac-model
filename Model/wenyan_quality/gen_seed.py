#!/usr/bin/env python3
"""
Gated Stage-2 SEED generation — the expensive step, run ON THE POD (the arbiter needs the GPU).

Each matrix source (sentence OR whole paragraph) is translated by the frontier TEACHER and must
clear the full 4-gate stack, regenerating on any failure (the user chose in-loop, best-quality):
    A/S/G + density (local) → recoverability (opposite-family judge, majority-vote) → arbiter (GPU).

Design for COST — the pod bills while up, and generation is API-latency-bound, so we PARALLELIZE
hard (ThreadPoolExecutor): dozens of workers keep the teacher/judge APIs saturated while the single
GPU arbiter (serialized by a lock, ~50ms/score) serves them. Wall-clock ≈ pod cost, so this matters.

PARAGRAPHS ARE TRANSLATED WHOLE (not split) — that's the point: document-level 文言 with
context-licensed ellipsis. generate_unit() treats the whole source as one unit.

    # on the pod, after arbiter is available:
    python3 gen_seed.py --sources samples/matrix_sources.jsonl --teacher anthropic \
        --recover qwen --arbiter /workspace/out_stage1_canon/merged --workers 24 --out seed_corpus
Resume-safe: re-running skips source ids already in the output.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import generate_unit          # noqa: E402
from run_translation import load_dotenv      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="samples/matrix_sources.jsonl")
    ap.add_argument("--teacher", default="anthropic", help="frontier teacher (best 文言); bake-off says Claude")
    ap.add_argument("--teacher-model", default=None)
    ap.add_argument("--recover", default="qwen", help="OPPOSITE family to the teacher (self-preference)")
    ap.add_argument("--arbiter", default=None, help="merged Stage-1 checkpoint path; omit to skip the arbiter gate")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="cap #sources (0 = all) — use for a cheap first pass")
    ap.add_argument("--out", default="seed_corpus")
    args = ap.parse_args()

    load_dotenv()
    os.makedirs(args.out, exist_ok=True)
    corpus_path = os.path.join(args.out, "corpus.jsonl")
    quar_path = os.path.join(args.out, "quarantine.jsonl")

    done_ids = set()
    for p in (corpus_path, quar_path):
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    srcs = [json.loads(l) for l in open(args.sources, encoding="utf-8") if l.strip()]
    srcs = [s for s in srcs if s["id"] not in done_ids]
    if args.limit:
        srcs = srcs[:args.limit]
    print(f"[seed] {len(srcs)} sources to gate ({len(done_ids)} already done). "
          f"teacher={args.teacher} recover={args.recover} arbiter={'on' if args.arbiter else 'OFF'} "
          f"workers={args.workers}", flush=True)

    # one teacher client + one recover checker per WORKER is unnecessary — clients are thread-safe
    # (stateless HTTP); share one each. The arbiter is a GPU model → serialize with a lock.
    from clients import make_client
    teacher = make_client(args.teacher, model=args.teacher_model,
                          gen_model=args.teacher_model or "claude-opus-4-8")
    recover = None
    if args.recover:
        from recoverability import make_checker
        recover = make_checker(args.recover)
    arbiter = None
    if args.arbiter:
        from arbiter import Arbiter, load_canon_pairs
        arbiter = Arbiter(args.arbiter)
        cal = arbiter.calibrate(load_canon_pairs(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "finetune", "niutrans.jsonl")))
        print(f"[seed] arbiter calibrated: canon NLL band median {cal['median']:.3f}, "
              f"gate ceiling (p90) = {cal['gate_ceiling']:.3f}", flush=True)
        _gpu_lock = threading.Lock()
        _passes = arbiter.passes
        arbiter.passes = lambda *a, **k: _guarded(_gpu_lock, _passes, *a, **k)

    io_lock = threading.Lock()
    corpus_f = open(corpus_path, "a", encoding="utf-8")
    quar_f = open(quar_path, "a", encoding="utf-8")
    stats = {"ok": 0, "quar": 0}

    def work(s):
        r = generate_unit(s["source"], teacher, glossary={}, max_attempts=args.max_attempts,
                          recover=recover, arbiter=arbiter)
        meta = {k: s[k] for k in ("id", "domain", "text_type", "lang", "size")}
        with io_lock:
            if r.quarantined:
                quar_f.write(json.dumps({**meta, "source": s["source"],
                                         "last": r.verdict.translation}, ensure_ascii=False) + "\n")
                quar_f.flush(); stats["quar"] += 1
            else:
                corpus_f.write(json.dumps({**meta, "source": s["source"], "wenyan": r.accepted,
                                           "attempts": r.attempts, "tag": r.tag},
                                          ensure_ascii=False) + "\n")
                corpus_f.flush(); stats["ok"] += 1
            n = stats["ok"] + stats["quar"]
            if n % 25 == 0:
                print(f"  {n}/{len(srcs)}  accepted={stats['ok']} quarantined={stats['quar']} "
                      f"({100*stats['ok']/n:.0f}% accept)", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, s) for s in srcs]
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:
                print(f"  worker error: {str(e)[:100]}", file=sys.stderr)

    corpus_f.close(); quar_f.close()
    print(f"[seed] DONE. accepted={stats['ok']} quarantined={stats['quar']} -> {corpus_path}")


def _guarded(lock, fn, *a, **k):
    with lock:
        return fn(*a, **k)


if __name__ == "__main__":
    raise SystemExit(main())
