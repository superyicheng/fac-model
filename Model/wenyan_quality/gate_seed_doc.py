#!/usr/bin/env python3
"""
Document-aware gate for markdown 文言 pairs (document-level seed).

The plain gate (gate_seed_local.py) computes compression on the WHOLE text, which is wrong for documents:
code blocks, LaTeX, tables and identifiers are VERBATIM (≈equal length in both languages), so they pull
the ratio toward 1.0 and wrongly reject dense structured docs. This gate:
  1. STRIPS verbatim spans (fenced code, inline code, $$/$ math, table rows, URLs) and markdown markers,
     so density + rules apply to the PROSE only.
  2. Checks SCAFFOLD PRESERVATION — the 文言 must keep the same markdown skeleton (code fences, tables,
     headings, display-math blocks) as the source; dropping a table/code block is a real failure.
  3. Runs density (prose), rules (prose 文言 authenticity), term fidelity (whole) as before.

    python3 gate_seed_doc.py --in seed_local/doc_wave1_raw.jsonl --out seed_doc_wave1
"""
from __future__ import annotations
import argparse, collections, json, os, re
from density import evaluate_density
from rules import evaluate_rules
from scorer import term_fidelity

FENCE = re.compile(r"```.*?```", re.S)
INLINE_CODE = re.compile(r"`[^`]*`")
DISPLAY_MATH = re.compile(r"\$\$.*?\$\$", re.S)
INLINE_MATH = re.compile(r"\$[^$\n]+\$")
URL = re.compile(r"https?://\S+")
TABLE_LINE = re.compile(r"^[ \t]*\|.*\|[ \t]*$", re.M)
HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]", re.M)
LISTITEM = re.compile(r"^[ \t]*([-*+]|\d+\.)[ \t]", re.M)


def strip_prose(t: str) -> str:
    t = FENCE.sub(" ", t)
    t = DISPLAY_MATH.sub(" ", t)
    t = INLINE_MATH.sub(" ", t)
    t = INLINE_CODE.sub(" ", t)
    t = URL.sub(" ", t)
    t = TABLE_LINE.sub(" ", t)
    out = []
    for ln in t.splitlines():
        ln = re.sub(r"^[ \t]*#{1,6}[ \t]*", "", ln)          # heading marker
        ln = re.sub(r"^[ \t]*[-*+][ \t]+(\[.\][ \t]*)?", "", ln)  # bullet / task
        ln = re.sub(r"^[ \t]*\d+\.[ \t]+", "", ln)            # numbered
        ln = re.sub(r"^[ \t]*>[ \t]?", "", ln)               # blockquote
        out.append(ln)
    prose = " ".join(out)
    # remove the verbatim NOTATION layer (Latin identifiers, digits, %/emphasis markers) so density
    # reflects the CHINESE-to-Chinese compression, not the shared-verbatim tokens that are correctly kept.
    prose = re.sub(r"[A-Za-z0-9]+", " ", prose)
    prose = prose.replace("*", " ")
    return prose


def skeleton(t: str):
    return (len(FENCE.findall(t)), len(TABLE_LINE.findall(t)),
            len(HEADING.findall(t)), len(DISPLAY_MATH.findall(t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default="seed_doc")
    ap.add_argument("--show", type=int, default=6, help="print N dropped examples to sanity-check over-rejection")
    ap.add_argument("--cr-ceiling", type=float, default=1.0, help="doc prose CR ceiling; reject only bloat (文言 longer than modern prose)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    os.makedirs(args.out, exist_ok=True)
    keep = open(os.path.join(args.out, "corpus.jsonl"), "w", encoding="utf-8")
    drop = open(os.path.join(args.out, "quarantine.jsonl"), "w", encoding="utf-8")
    fails = collections.Counter(); stats = collections.Counter(); shown = 0
    for r in rows:
        src, wy = r.get("source", "").strip(), r.get("wenyan", "").strip()
        if not src or not wy:
            fails["empty"] += 1; continue
        ss, sw = skeleton(src), skeleton(wy)
        struct_ok = (ss[0] == sw[0]) and (abs(ss[1] - sw[1]) <= 1) and (ss[2] == sw[2]) and (ss[3] == sw[3])
        sp, wp = strip_prose(src), strip_prose(wy)
        src_len = len([c for c in sp if not c.isspace()])
        wy_len = len([c for c in wp if not c.isspace()])
        doc_cr = wy_len / src_len if src_len else 1.0
        # Document 文言 is expository (headings, retained terms) so it compresses modestly (median ~0.92);
        # density is only meaningful with enough CHINESE prose. Skip when prose is sparse (table/code-heavy);
        # else reject only genuine bloat — 文言 prose LONGER than the modern prose it translates.
        enough_prose = src_len >= 40 and any("一" <= c <= "鿿" for c in sp)
        density_ok = (not enough_prose) or (doc_cr <= args.cr_ceiling)
        rv = evaluate_rules(wp)
        tf = term_fidelity(src, wy)
        why = ("structure" if not struct_ok else "density" if not density_ok
               else "rules" if not rv.passed else "term" if not tf["passed"] else "PASS")
        if why != "PASS":
            rec = {**r, "why": why, "skeleton_src": ss, "skeleton_wy": sw, "doc_cr": round(doc_cr, 3)}
            drop.write(json.dumps(rec, ensure_ascii=False) + "\n"); fails[why] += 1
            if shown < args.show:
                shown += 1
                det = (rv.hard_fails if why == "rules" else tf.get("missing") if why == "term"
                       else f"src{ss}->wy{sw}" if why == "structure" else f"CR {doc_cr:.3f}")
                print(f"  DROP[{why}] {r.get('genre','')}/{r.get('lang','')}: {str(det)[:120]}")
            continue
        keep.write(json.dumps(r, ensure_ascii=False) + "\n"); stats["kept"] += 1
    keep.close(); drop.close()
    n = len(rows)
    print(f"in {n} -> kept {stats['kept']} ({100 * stats['kept'] // max(n, 1)}%)")
    print(f"  dropped: {dict(fails)}   -> {args.out}/corpus.jsonl")


if __name__ == "__main__":
    raise SystemExit(main())
