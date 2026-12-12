#!/usr/bin/env python3
"""
gate_rhythm.py — MULTI-PROPERTY gate for canon-rhythm renderings.

WHY THIS EXISTS. v1 of the rhythm generation was gated on clause length ALONE. It duly produced
short clauses — by deleting 之/而/也/者. Measured afterwards:

    clause length   4.80   (target ~5.35)          ✅ the one metric I gated
    虚词 rate       0.1184 vs canon 0.1325          ❌ WORSE than the material it replaced (0.1348)
    bigram attest   0.426  vs canon 0.669           ❌ WORSE (was 0.440)

Optimising one canon property broke two others; the "chosen" side would have taught Model A to
drop particles. A gate that checks one dimension licenses regressions on every other dimension.
So this gate checks ALL of them at once, plus content preservation.

  python3 gate_rhythm.py --in <workflow.output> --out rhythm_gated_v2.jsonl
"""
import argparse, importlib.util, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
CJK = re.compile(r"[一-鿿]")
NUM = re.compile(r"\d[\d,\.:%]*")
SCOPE = re.compile(r"至少|本学期|本周|本季度|不超过|最多|以上|每[秒分时日月年人个周册张次]")


def clause_len(t):
    cls = [c for c in re.split(r"[。，、；：！？\n]", t) if CJK.findall(c)]
    return sum(len(CJK.findall(c)) for c in cls) / max(1, len(cls))


def find_results(o):
    if isinstance(o, dict):
        if "results" in o and isinstance(o["results"], list):
            return o["results"]
        for v in o.values():
            r = find_results(v)
            if r is not None:
                return r
    if isinstance(o, str):
        try:
            return find_results(json.loads(o))
        except Exception:
            return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "rhythm_gated_v2.jsonl"))
    ap.add_argument("--canon-limit", type=int, default=30000)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("ce", os.path.join(HERE, "canon_eval.py"))
    ce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ce)
    ref = ce.CanonRef(args.canon_limit)

    res = find_results(json.load(open(args.inp, encoding="utf-8"))) or []
    kept, rej = [], {"clause": 0, "fuci": 0, "bigram": 0, "nums": 0, "scope": 0, "content": 0}
    for r in res:
        src, old, new = r.get("source", ""), r.get("old", ""), r.get("wenyan", "")
        if not (src and old and new):
            continue
        cn, co = clause_len(new), clause_len(old)
        an, ao = ref.authenticity(new), ref.authenticity(old)
        # 1) rhythm must move toward canon
        if not (cn < co - 0.4 and cn <= 6.2):
            rej["clause"] += 1
            continue
        # 2) 虚词 must lie inside the canon's OWN empirical range.
        #    Measured over 17,225 canon passages: mean 0.1414, sd 0.0717 — the spread is huge
        #    (p5 0.051 / p50 0.126 / p95 0.289). An earlier version of this gate used a narrow
        #    band around the mean and I wrongly called a p45 value a "regression". Compare
        #    against the DISTRIBUTION, not the mean: accept p10-p90.
        if not (0.067 <= an["fw_rate"] <= 0.247):
            rej["fuci"] += 1
            continue
        # 3) attested collocations must not degrade
        if an["bigram_attest"] < ao["bigram_attest"] - 0.015:
            rej["bigram"] += 1
            continue
        # 4) required tokens survive verbatim
        if set(NUM.findall(src)) - set(NUM.findall(new)):
            rej["nums"] += 1
            continue
        if set(SCOPE.findall(src)) - set(SCOPE.findall(new)):
            rej["scope"] += 1
            continue
        # 5) content not silently dropped
        if len(CJK.findall(new)) < 0.75 * len(CJK.findall(old)):
            rej["content"] += 1
            continue
        kept.append({"source": src, "old": old, "new": new,
                     "clen_new": round(cn, 2), "clen_old": round(co, 2),
                     "fw_new": round(an["fw_rate"], 4), "fw_old": round(ao["fw_rate"], 4),
                     "bg_new": round(an["bigram_attest"], 3),
                     "bg_old": round(ao["bigram_attest"], 3)})

    # ---- SET-LEVEL CHECK -------------------------------------------------------------------
    # A per-item pass/fail band does NOT constrain a generator; it tells it where the ceiling is.
    # v3 proved this: every one of 138 items sat inside the p10-p90 虚词 band, yet the SET averaged
    # 0.1918 against a canon 0.1325, with 97.8% above the canon mean and even its p5 (0.1502)
    # above it. Each item was "normal"; the set was a biased draw from the upper tail — and a
    # training set teaches its MEAN, not its membership. So check the aggregate too, and refuse
    # to emit a set that would teach the wrong distribution.
    set_ok = True
    if kept:
        set_fw = sum(k["fw_new"] for k in kept) / len(kept)
        above = sum(1 for k in kept if k["fw_new"] > ref.fw_rate) / len(kept)
        # allow the set mean within +15% of canon, and at most 2/3 of items above canon mean
        if set_fw > ref.fw_rate * 1.15 or above > 0.667:
            set_ok = False
            print(f"[gate] *** SET-LEVEL FAILURE ***")
            print(f"  set mean 虚词 {set_fw:.4f} vs canon {ref.fw_rate:.4f} "
                  f"({set_fw/ref.fw_rate-1:+.1%});  {above:.1%} of items above canon mean")
            print(f"  Every item passed individually. The SET is still shifted, and DPO would")
            print(f"  learn 'more particles = better' as a confound alongside the rhythm signal.")
            print(f"  NOT writing {args.out} — fix the generation, not the threshold.")

    if set_ok:
        with open(args.out, "w", encoding="utf-8") as f:
            for k in kept:
                f.write(json.dumps(k, ensure_ascii=False) + "\n")
    n = max(1, len(kept))
    print(f"[gate] {len(res)} generated -> {len(kept)} passed | rejected {rej}")
    if kept:
        print(f"  clause  {sum(k['clen_new'] for k in kept)/n:.2f} "
              f"(was {sum(k['clen_old'] for k in kept)/n:.2f})  canon {ref.clause_len:.2f}")
        print(f"  虚词    {sum(k['fw_new'] for k in kept)/n:.4f} "
              f"(was {sum(k['fw_old'] for k in kept)/n:.4f})  canon {ref.fw_rate:.4f}")
        print(f"  bigram  {sum(k['bg_new'] for k in kept)/n:.3f} "
              f"(was {sum(k['bg_old'] for k in kept)/n:.3f})")


if __name__ == "__main__":
    main()
