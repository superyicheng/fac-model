#!/usr/bin/env python3
"""
evaluate_model.py — held-out evaluation HARNESS for Model A (the BIDIRECTIONAL 文言文 translator).

Runs the unified 3-LAYER evaluator (evaluator.py) over a fixed held-out set (eval/testset.jsonl),
both directions, and compares systems (Model A vs the frontier teacher vs any baseline).

Per the project decision, the three layers are:
  A CORRECTNESS/MEANING  — term fidelity (rules) + semantic adequacy (independent grader
                           back-translation + embedding, or reference chrF). Grammar CANNOT
                           check meaning — this layer is what catches a fluent-but-wrong output.
  S AUTHENTICITY/GRAMMAR — the documented-grammar rule engine (rules.py): pass/fail + richness.
  G GENERALITY/REGISTER  — tag + inferred era.

DIRECTION-AWARE:
  to_wenyan   (→ 文言文):  full 3-layer; want accept = A_ok ∧ S.passed.
  from_wenyan (→ modern):  meaning preserved (adequacy) AND output reads MODERN (i.e. it must
                           FAIL the 文言 authenticity gate — a classical "translation" is wrong).

MODES
  score-only : --pred JSONL of {id, system, output}. No API keys needed (adequacy unmeasured
               unless a grader is given; S/authenticity always computed by rules).
  generate   : --provider/--model generate with Model A's exact training instruction; an
               INDEPENDENT --grader supplies adequacy. The grader MUST be a different family than
               the system under test (self-preference bias) — the harness warns otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "finetune"))

from evaluator import evaluate                    # noqa: E402  3-layer verdict
from rules import evaluate_rules                  # noqa: E402  authenticity (for the reverse check)
from scorer import ADEQUACY_FLOOR                 # noqa: E402

try:
    from prepare_data import instr_forward, BACK_INSTR  # noqa: E402
except Exception:  # pragma: no cover
    BACK_INSTR = "将下列文言文翻译成现代汉语。"

    def instr_forward(modern, register):
        if modern.isascii():
            return "Translate the following text into Classical Chinese (文言文)."
        return "将下列现代汉语翻译成文言文，须合乎古文语法，用词典雅、简练。"


# --------------------------------------------------------------------- chrF (dep-free, char n-gram F2)
def _ngrams(s, n):
    s = "".join(s.split())
    return {s[i:i + n]: 1 for i in range(len(s) - n + 1)} if len(s) >= n else {}


def chrf(hyp, ref, max_n=6, beta=2.0):
    if not hyp or not ref:
        return 0.0
    ps, rs = [], []
    for n in range(1, max_n + 1):
        h = {}; r = {}
        hs = "".join(hyp.split()); rr = "".join(ref.split())
        for i in range(len(hs) - n + 1):
            h[hs[i:i+n]] = h.get(hs[i:i+n], 0) + 1
        for i in range(len(rr) - n + 1):
            r[rr[i:i+n]] = r.get(rr[i:i+n], 0) + 1
        if not h or not r:
            continue
        ov = sum(min(h.get(g, 0), r.get(g, 0)) for g in set(h) | set(r))
        ps.append(ov / max(sum(h.values()), 1)); rs.append(ov / max(sum(r.values()), 1))
    if not ps:
        return 0.0
    p, rc = sum(ps) / len(ps), sum(rs) / len(rs)
    if p + rc == 0:
        return 0.0
    b2 = beta * beta
    return round((1 + b2) * p * rc / (b2 * p + rc), 4)


# --------------------------------------------------------------------- independent grader (adequacy)
class _NoGrader:
    available = False

    def sem_sim(self, a, b):
        return None

    def backtranslate(self, wy):
        return None


def make_grader(provider):
    if not provider:
        return _NoGrader()
    from clients import make_client
    g = make_client(provider)
    g.available = True
    return g


# --------------------------------------------------------------------- generation (system under test)
def gen_output(provider, model, direction, source, register, max_tokens=1024):
    instr = BACK_INSTR if direction == "from_wenyan" else instr_forward(source, register)
    user = instr + "\n\n" + source
    if provider == "anthropic":
        import anthropic
        c = anthropic.Anthropic()
        r = c.messages.create(model=model or "claude-opus-4-8", max_tokens=max_tokens,
                              messages=[{"role": "user", "content": user}])
        return next((b.text for b in r.content if b.type == "text"), "").strip()
    import openai
    from clients import PROVIDER_PRESETS
    base, key_env, default_model = PROVIDER_PRESETS.get(provider, (None, "OPENAI_API_KEY", "gpt-4o"))
    base = os.environ.get(key_env.replace("_API_KEY", "_BASE_URL")) or base
    model = model or os.environ.get(key_env.replace("_API_KEY", "_MODEL")) or default_model
    cli = openai.OpenAI(base_url=base, api_key=os.environ.get(key_env) or "EMPTY")
    r = cli.chat.completions.create(model=model, max_tokens=max_tokens,
                                    messages=[{"role": "user", "content": user}])
    return (r.choices[0].message.content or "").strip()


# --------------------------------------------------------------------- scoring one prediction
def score_to_wenyan(row, output, grader):
    glossary = row.get("glossary") or {}
    adequacy = None
    if getattr(grader, "available", False):
        bt = grader.backtranslate(output)
        adequacy = grader.sem_sim(row["source"], bt) if bt is not None else None
    v = evaluate(row["source"], output, glossary, adequacy=adequacy,
                 target_era=row.get("target_era"))     # default DEFAULT_TARGET (settled output era)
    m = {
        "accept": v.accept,
        "S_pass": v.S["passed"],
        "S_score": v.S["score"],
        "hard_fails": v.S["hard_fails"],
        "term_fidelity_pass": v.A["term_fidelity"]["passed"],
        "term_missing": v.A["term_fidelity"]["missing"],
        "adequacy": adequacy,
        "adequacy_measured": adequacy is not None,
        "n_patterns": v.S["features"]["n_patterns"],
        "register_guess": v.S["register"]["register_guess"],
        "G_tag": v.G["tag"],
    }
    if row.get("ref"):
        m["chrF"] = chrf(output, row["ref"])
    return m


def score_from_wenyan(row, output, grader):
    """Output is MODERN: it must preserve meaning AND NOT be classical (fail the 文言 gate)."""
    rv = evaluate_rules(output)
    adequacy = grader.sem_sim(row["source"], output) if getattr(grader, "available", False) else None
    m = {
        "reads_modern": not rv.passed,             # modern text should FAIL the 文言 authenticity gate
        "authenticity_score": rv.score,            # LOW is good here
        "residual_classical": rv.features["fw_density"],
        "adequacy": adequacy,
        "adequacy_measured": adequacy is not None,
    }
    if row.get("ref"):
        m["chrF"] = chrf(output, row["ref"])
    return m


def score_row(row, output, grader):
    fn = score_from_wenyan if row["direction"] == "from_wenyan" else score_to_wenyan
    return fn(row, output, grader)


# --------------------------------------------------------------------- aggregation
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _rate(bs):
    bs = [b for b in bs if b is not None]
    return round(sum(1 for b in bs if b) / len(bs), 4) if bs else None


def aggregate(scored):
    out = {}
    for sysname in sorted({s["system"] for s in scored}):
        rows = [s for s in scored if s["system"] == sysname]
        to_w = [s["metrics"] for s in rows if s["direction"] == "to_wenyan"]
        fr_w = [s["metrics"] for s in rows if s["direction"] == "from_wenyan"]
        summary = {}
        if to_w:
            summary["to_wenyan"] = {
                "n": len(to_w),
                "accept_rate": _rate([m["accept"] for m in to_w]),
                "S_pass_rate": _rate([m["S_pass"] for m in to_w]),
                "S_score_mean": _mean([m["S_score"] for m in to_w]),
                "term_fidelity_rate": _rate([m["term_fidelity_pass"] for m in to_w]),
                "adequacy_mean": _mean([m["adequacy"] for m in to_w]),
                "adequacy_measured": any(m["adequacy_measured"] for m in to_w),
                "chrF_mean": _mean([m.get("chrF") for m in to_w]),
            }
        if fr_w:
            summary["from_wenyan"] = {
                "n": len(fr_w),
                "reads_modern_rate": _rate([m["reads_modern"] for m in fr_w]),
                "authenticity_score_mean": _mean([m["authenticity_score"] for m in fr_w]),
                "adequacy_mean": _mean([m["adequacy"] for m in fr_w]),
                "chrF_mean": _mean([m.get("chrF") for m in fr_w]),
            }
        out[sysname] = summary
    return out


def head_to_head(scored, a, b, eps=0.02):
    by_id = {}
    for s in scored:
        if s["direction"] == "to_wenyan":
            by_id.setdefault(s["id"], {})[s["system"]] = s["metrics"]
    wins = {a: 0, b: 0, "tie": 0}; accepts = {a: 0, b: 0}; n = 0
    for d in by_id.values():
        if a not in d or b not in d:
            continue
        n += 1
        sa, sb = d[a]["S_score"], d[b]["S_score"]
        wins["tie" if abs(sa - sb) <= eps else (a if sa > sb else b)] += 1
        accepts[a] += int(d[a]["accept"]); accepts[b] += int(d[b]["accept"])
    return {"pairs": n, "S_score_wins": wins, "accepts": accepts}


# --------------------------------------------------------------------- I/O + main
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def print_report(summary, h2h):
    print("\n================ 3-LAYER EVALUATION SUMMARY ================")
    for sysname, s in summary.items():
        print(f"\n### system: {sysname}")
        if "to_wenyan" in s:
            t = s["to_wenyan"]
            adq = "" if t["adequacy_measured"] else "  [no grader ⇒ adequacy unmeasured ⇒ accept needs A2]"
            print(f"  → 文言文 (n={t['n']})")
            print(f"     accept_rate (A∧S)      : {t['accept_rate']}{adq}")
            print(f"     S authenticity pass    : {t['S_pass_rate']}   (grammar gate)   S_score_mean={t['S_score_mean']}")
            print(f"     A1 term_fidelity_rate  : {t['term_fidelity_rate']}")
            print(f"     A2 adequacy_mean       : {t['adequacy_mean']}  (floor {ADEQUACY_FLOOR})")
            if t.get("chrF_mean") is not None:
                print(f"     chrF_mean (vs ref)     : {t['chrF_mean']}")
        if "from_wenyan" in s:
            f = s["from_wenyan"]
            print(f"  → modern (n={f['n']})")
            print(f"     reads_modern_rate      : {f['reads_modern_rate']}  (should be 1.0; classical output = fail)")
            print(f"     A2 adequacy_mean       : {f['adequacy_mean']}   authenticity(low=good)={f['authenticity_score_mean']}")
            if f.get("chrF_mean") is not None:
                print(f"     chrF_mean (vs ref)     : {f['chrF_mean']}")
    if h2h:
        print(f"\n### head-to-head (to_wenyan): pairs={h2h['pairs']}")
        print(f"     S_score wins : {h2h['S_score_wins']}")
        print(f"     accepts      : {h2h['accepts']}")
    print("\n============================================================")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testset", default=os.path.join(HERE, "eval", "testset.jsonl"))
    ap.add_argument("--pred", help="JSONL of pre-generated outputs: {id, system, output}")
    ap.add_argument("--provider", help="generate outputs with this provider")
    ap.add_argument("--model", help="model/deployment for --provider")
    ap.add_argument("--system", default="modelA", help="name recorded for --provider outputs")
    ap.add_argument("--grader", help="INDEPENDENT grader provider for adequacy (must differ from --provider)")
    ap.add_argument("--register", default=None)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--report", help="write full JSON report here")
    args = ap.parse_args()

    testset = {r["id"]: r for r in load_jsonl(args.testset)}
    if not testset:
        print("empty testset", file=sys.stderr); return 2
    if args.provider and args.grader and args.provider == args.grader:
        print("!! WARNING: --provider and --grader are the SAME model family — self-preference "
              "bias (Panickssery et al., NeurIPS 2024). Use a different-family grader.", file=sys.stderr)

    grader = make_grader(args.grader)
    predictions = load_jsonl(args.pred) if args.pred else []
    if args.provider:
        for _id, row in testset.items():
            predictions.append({"id": _id, "system": args.system,
                                "output": gen_output(args.provider, args.model, row["direction"],
                                                     row["source"], args.register)})
    if not predictions:
        print("Nothing to score. Pass --pred and/or --provider.", file=sys.stderr); return 2

    scored = []
    for p in predictions:
        row = testset.get(p["id"])
        if not row:
            print(f"  (skip: id '{p['id']}' not in testset)", file=sys.stderr); continue
        scored.append({"id": p["id"], "system": p["system"], "direction": row["direction"],
                       "output": p["output"], "metrics": score_row(row, p["output"], grader)})

    summary = aggregate(scored)
    h2h = head_to_head(scored, *args.compare) if args.compare else None
    print_report(summary, h2h)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "head_to_head": h2h, "scored": scored}, f,
                      ensure_ascii=False, indent=2)
        print(f"wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
