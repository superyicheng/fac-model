#!/usr/bin/env python3
"""Compare #8 against BOTH #7c and v3 on the same 48 held-out sources.

#7c's outputs come from the saved eval_full_7c_vs_6.jsonl rather than a fresh generation — same
sources, same prompt, so re-running it on the pod would have cost GPU time for a number we already
have. Only #8 and v3 needed generating.
"""
import importlib.util, json, os, re, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ce", os.path.join(HERE, "canon_eval.py"))
ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)
ref = ce.CanonRef(30000)
CJK = re.compile(r"[一-鿿]")


def clen(t):
    cls = [c for c in re.split(r"[。，、；：！？\n]", t) if CJK.findall(c)]
    return sum(len(CJK.findall(c)) for c in cls) / max(1, len(cls))


def score(name, rows, key):
    cs = [clen(r[key]) for r in rows]
    au = [ref.authenticity(r[key]) for r in rows]
    fs = [ce.fidelity(r["source"], r[key]) for r in rows]
    ok = sum(1 for g, _ in fs if g)
    byl = {}
    for lang in ("zh", "en"):
        sub = [r for r in rows if r.get("lang") == lang]
        if sub:
            byl[lang] = sum(1 for r in sub if ce.fidelity(r["source"], r[key])[0]) / len(sub)
    print(f"  {name:6s} clause {sum(cs)/len(cs):5.2f} | fw {sum(a['fw_rate'] for a in au)/len(au):.4f} "
          f"| bigram {sum(a['bigram_attest'] for a in au)/len(au):.3f} "
          f"| FID {ok}/{len(rows)} ({ok/len(rows):.0%})  "
          f"zh {byl.get('zh',0):.0%} en {byl.get('en',0):.0%}")


new = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
old = {r["source"]: r for r in
       (json.loads(l) for l in open(os.path.join(HERE, "eval_full_7c_vs_6.jsonl"), encoding="utf-8"))}
merged = [dict(r, wy7c=old[r["source"]]["quality_wy"]) for r in new if r["source"] in old]
print(f"[cmp] {len(new)} new rows, {len(merged)} matched to saved #7c outputs")
print(f"  {'canon':6s} clause {ref.clause_len:5.2f} | fw {ref.fw_rate:.4f}")
score("#8", new, "quality_wy")
score("v3", new, "v3_wy")
if merged:
    score("#7c", merged, "wy7c")
