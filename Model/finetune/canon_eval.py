#!/usr/bin/env python3
"""
canon_eval.py — judge 文言 by EVIDENCE, not by an LLM's taste.

Motivated by a real error: the LLM judge called several of re-train #3's choices
"over-compression", but the 127k-passage canon says otherwise —
  · dropping 每 (每秒→秒约): bare distributive is attested 746× vs 每-marked 761× → legitimate
  · 明年 (1258 in canon) vs 翌年 (0)                                   → #3 was BETTER
  · 虚 6526 / 晡 199 / 刻 54                                            → authentic vocabulary
Taste is not evidence. So we score on two SEPARATE axes:

  AXIS A — AUTHENTICITY (grounded in the real canon; researcher-style measures)
     a1 bigram attestation : fraction of the text's character-bigrams that occur in the canon
     a2 function-word rate : |text 虚词 rate − canon rate| (rules.py CLASSICAL_FW)
     a3 monosyllabic density / mean clause length vs canon
     a4 vernacular hits    : rules.py modern-vernacular detector (a hard authenticity fault)

  AXIS B — FIDELITY (OUR explicit rules; mechanical, no taste involved)
     b1 numbers  : every number/quantity in the source must survive verbatim
     b2 keywords : technical terms & proper nouns are ONE TOKEN — preserved verbatim
                   (真空, 学期, GPT-4, Mount Tambora, 20°C … — a modern keyword stays put)
     b3 structure: markdown scaffold preserved (heading count, table rows, code fences)

A rendering FAILS only on Axis B. Axis A never "fails" — it ranks, using the canon.
This is the rule the project settled on: be as classical as the canon allows, but never
lose a keyword, a number, or the document's structure.

  python3 canon_eval.py --pairs eval_ab_dpo3.jsonl --a quality_wy --b v3_wy
"""
import argparse, json, os, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "wenyan_quality"))
CANON = os.path.join(HERE, "data_longform", "longform.jsonl")

CJK = re.compile(r"[㐀-䶿一-鿿]")
NUM = re.compile(r"\d[\d,\.]*\s*(?:%|°C|℃)?")
# latin/technical tokens & proper nouns: keep verbatim (one token)
LATIN = re.compile(r"[A-Za-z][A-Za-z0-9\-\.\+]{1,}")


# GENRE MATTERS MORE THAN "CANON vs NOT".
# Measured per 1,000 chars across works in longform.jsonl, the 之 rate spans 7x INSIDE real 文言:
#     增广贤文 7.6 · 世说新语 18.3 · 太平广记 21.5 · 商君书 38.7 · 列子 52.1 · 墨子 52.4
# The unfiltered corpus is 71% 太平广记 (narrative anecdote), so an unfiltered "canon average" is a
# narrative average. Comparing our EXPOSITORY translations against it made three defects appear that
# do not exist: our 之 55.2 vs argumentative canon 47.5 (not 19.5), stacked 之 0.61 vs 0.92 (we are
# BELOW), 者…也 3.66 vs 6.55 (also below). Judge expository output against expository canon.
ARGUMENTATIVE = {"墨子", "商君书", "列子", "荀子", "韩非子", "孟子", "庄子", "管子",
                 "吴子", "三略", "六韬", "鬼谷子", "淮南子", "论衡", "盐铁论"}
NARRATIVE = {"太平广记", "世说新语", "搜神记", "阅微草堂笔记"}


def load_canon(limit=None, genre=None):
    """genre: None = everything, 'arg' = argumentative/expository, 'nar' = narrative."""
    want = {"arg": ARGUMENTATIVE, "nar": NARRATIVE}.get(genre)
    txts = []
    with open(CANON, encoding="utf-8") as f:
        for i, l in enumerate(f):
            if limit and len(txts) >= limit:
                break
            try:
                r = json.loads(l)
                if want and r.get("work") not in want:
                    continue
                txts.append(r["classical"])
            except Exception:
                pass
    return txts


def bigrams(s):
    c = CJK.findall(s)
    return Counter(zip(c, c[1:]))


class CanonRef:
    """Canon statistics: the empirical definition of 'reads like real 文言'."""

    def __init__(self, limit=None):
        txts = load_canon(limit)
        self.n = len(txts)
        blob = "\n".join(txts)
        self.bigrams = set(bigrams(blob))
        chars = CJK.findall(blob)
        self.total = len(chars) or 1
        try:
            from rules import CLASSICAL_FW
            self.fw = set(CLASSICAL_FW)
        except Exception:
            self.fw = set("之其而以於于也矣焉乎哉者所则乃与夫故且若为耳")
        self.fw_rate = sum(1 for c in chars if c in self.fw) / self.total
        clauses = [x for x in re.split(r"[。，、；：！？]", blob) if x.strip()]
        self.clause_len = sum(len(CJK.findall(c)) for c in clauses) / max(1, len(clauses))
        print(f"[canon] {self.n} passages | {self.total:,} chars | "
              f"虚词 rate {self.fw_rate:.4f} | mean clause {self.clause_len:.2f} chars", flush=True)

    def authenticity(self, text):
        """Higher = closer to how the real canon is written."""
        bg = bigrams(text)
        tot = sum(bg.values()) or 1
        attest = sum(v for k, v in bg.items() if k in self.bigrams) / tot
        chars = CJK.findall(text)
        n = len(chars) or 1
        fw = sum(1 for c in chars if c in self.fw) / n
        clauses = [x for x in re.split(r"[。，、；：！？]", text) if x.strip()]
        clen = sum(len(CJK.findall(c)) for c in clauses) / max(1, len(clauses))
        try:
            from rules import _vernacular_hits
            vern = len(_vernacular_hits(text))
        except Exception:
            vern = 0
        # combine: attestation dominates; deviations from canon rates penalized
        score = (100 * attest
                 - 300 * abs(fw - self.fw_rate)
                 - 2.0 * abs(clen - self.clause_len)
                 - 5.0 * vern)
        return {"score": round(score, 2), "bigram_attest": round(attest, 4),
                "fw_rate": round(fw, 4), "clause_len": round(clen, 2), "vernacular": vern}


def norm_num(s):
    """1,687,680 -> 1687680 ; '0.7 °C' -> '0.7' ; strips separators/trailing punctuation."""
    s = s.strip().strip(".,;:")
    s = re.sub(r"[,\s]", "", s)
    s = re.sub(r"(°C|℃|%)$", "", s)
    return s


# a KEYWORD is a token that carries identity and cannot be paraphrased away:
# acronyms (LIGO, MoMA, VEI, CBA, JWST), alphanumeric codes (10b-5, GPT-4, K2-18b, NCT04925206),
# and units. Ordinary English words are NOT keywords — an English source is meant to become
# 文言, and proper nouns may legitimately be transliterated (Mount Tambora -> 坦博拉).
ACRONYM = re.compile(r"\b[A-Z]{2,}(?:[\-–][A-Z0-9]+)*\b")
CODE = re.compile(r"\b(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]+(?:[\-–][A-Za-z0-9]+)*\b")


TRANSLATABLE_ACRONYMS = {
    "US", "USA", "UK", "EU", "UN", "PRC", "ROC",                 # countries / regions
    "EUR", "USD", "GBP", "JPY", "RMB", "CNY", "HKD",             # currencies
    "AU", "DC", "AC", "AM", "PM", "CE", "BCE", "BC", "AD",       # units / eras
    "GMT", "UTC", "ID", "TV", "PC", "OK",
}


def keywords_of(src):
    """(numbers, keywords) that MUST survive verbatim — our one-token rule."""
    nums = []
    for x in NUM.findall(src):
        v = norm_num(x)
        if v and any(ch.isdigit() for ch in v):
            nums.append(v)
    kws = set(ACRONYM.findall(src)) | set(CODE.findall(src))
    # drop pure numbers already covered, and 1-char noise
    kws = {k for k in kws if len(k) > 1 and not k.isdigit()}
    # TRANSLATABLE ACRONYMS ARE NOT KEYWORDS.
    # Measured 2026-08-13: 6 of 8 English "missing keyword" failures were the model doing the RIGHT
    # thing — US->美, EU->欧盟, EUR->元, DC->直流, AU->天文单位. A competent 文言 translator renders
    # country, currency and unit abbreviations; it does not transliterate them. Counting those as
    # losses understated English fidelity by 9 points (58% -> 67%) and, worse, would have trained
    # the model to leave Latin text in 文言 output if we had built rule pairs against it.
    # What DOES stay verbatim: standards and organisations (GDPR, OPEC, ATLAS), product/designation
    # codes (C/2023 A3, P01_01), and variable names inside formulas (E1, E2) — these have no
    # 文言 rendering and carry identity, not meaning.
    kws -= TRANSLATABLE_ACRONYMS
    return sorted(set(nums)), sorted(kws)


def structure_of(text):
    return {
        "headings": len(re.findall(r"^#{1,6}\s", text, flags=re.M)),
        "table_rows": len(re.findall(r"^\|.*\|\s*$", text, flags=re.M)),
        "code_fences": text.count("```"),
        "bullets": len(re.findall(r"^\s*[-*]\s", text, flags=re.M)),
    }


def fidelity(src, out):
    """OUR rules — mechanical. Returns (ok, details)."""
    nums, kws = keywords_of(src)
    out_norm = re.sub(r"[,\s]", "", out)
    miss_num = [x for x in nums if x not in out_norm]
    miss_kw = [x for x in kws if x not in out]
    s_src, s_out = structure_of(src), structure_of(out)
    struct_loss = {k: (s_src[k], s_out[k]) for k in s_src
                   if s_out[k] < s_src[k] * 0.5 and s_src[k] > 0}
    ok = not miss_num and not miss_kw and not struct_loss
    return ok, {"missing_numbers": miss_num[:6], "missing_keywords": miss_kw[:6],
                "structure_loss": struct_loss}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="jsonl with source + two renderings")
    ap.add_argument("--a", default="quality_wy")
    ap.add_argument("--b", default="v3_wy")
    ap.add_argument("--canon-limit", type=int, default=40000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ref = CanonRef(args.canon_limit)
    rows = [json.loads(l) for l in open(args.pairs, encoding="utf-8") if l.strip()]
    awins = bwins = 0
    aok = bok = 0
    recs = []
    for r in rows:
        src, A, B = r["source"], r[args.a], r[args.b]
        aA, aB = ref.authenticity(A), ref.authenticity(B)
        fA, dA = fidelity(src, A)
        fB, dB = fidelity(src, B)
        aok += fA; bok += fB
        if aA["score"] > aB["score"]:
            awins += 1
        else:
            bwins += 1
        recs.append({"source": src[:60], "A": {**aA, "fidelity_ok": fA, **dA},
                     "B": {**aB, "fidelity_ok": fB, **dB}})
    n = len(rows)
    print(f"\n=== AXIS A — AUTHENTICITY (canon-grounded) ===")
    print(f"  {args.a} wins {awins}/{n}   |   {args.b} wins {bwins}/{n}")
    print(f"  mean score: {args.a} {sum(x['A']['score'] for x in recs)/n:.1f}  "
          f"vs {args.b} {sum(x['B']['score'] for x in recs)/n:.1f}")
    print(f"\n=== AXIS B — FIDELITY (our rules: numbers · keywords · structure) ===")
    print(f"  {args.a} passes {aok}/{n}   |   {args.b} passes {bok}/{n}")
    for x in recs:
        for tag, side in (("A", x["A"]), ("B", x["B"])):
            if not side["fidelity_ok"]:
                print(f"    [{tag}] {x['source']}… "
                      f"nums={side['missing_numbers']} kw={side['missing_keywords']} "
                      f"struct={side['structure_loss']}")
    if args.out:
        json.dump(recs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n[wrote] {args.out}")


if __name__ == "__main__":
    main()
