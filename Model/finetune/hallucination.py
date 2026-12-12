#!/usr/bin/env python3
"""
hallucination.py — do numbers appear in the output that were never in the source?

WHY THIS EXISTS. canon_eval.fidelity checks that every source number SURVIVES. It never checks the
other direction, so a model can INVENT figures and score clean. Reading #8's output found exactly
that: for a source saying the Fed "raised the target range by 25 basis points to 5.25%-5.50%", #8
produced 「自5.00%至5.25%，上界由5.25%升至5.50%」 — a 5.00% that exists nowhere in the source, while
dropping the 25 basis points. Every metric we had scored that document as fine.

For legal, financial and scientific text this is the worse failure mode. A dropped number is
visibly missing; an invented one reads as authoritative.

AVOIDING FALSE ALARMS. A naive "in output but not in source" test fires constantly on legitimate
translation: "July 26, 2023" -> 2023年7月26日 introduces a 7; "eleventh" -> 十一 / 11; "a pair" -> 二.
Those are correct renderings, not fabrications. So the check normalises first and only flags a
number that cannot be derived from the source by month-name mapping or spelled-numeral mapping.
A metric that cries wolf gets ignored, which is worse than not having it.
"""
import re

NUM = re.compile(r"\d+(?:[.,]\d+)*%?")
MONTHS = {"january":1,"february":2,"march":3,"april":4,"may":5,"june":6,"july":7,
          "august":8,"september":9,"october":10,"november":11,"december":12}
WORDS = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,
         "ten":10,"eleven":11,"twelve":12,"twenty":20,"thirty":30,"forty":40,"fifty":50,
         "hundred":100,"thousand":1000,"million":1000000,"billion":1000000000,
         "first":1,"second":2,"third":3,"eleventh":11,"half":2}
CJK_NUM = {"一":1,"二":2,"两":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9,"十":10,
           "百":100,"千":1000,"万":10000,"亿":100000000}


def norm(tok):
    """5.25% -> '5.25' ; 1,000 -> '1000' ; trailing punctuation stripped."""
    t = tok.rstrip("%").replace(",", "").rstrip(".")
    if not t:
        return None
    try:
        f = float(t)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


EN_SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
EN_SCALED = re.compile(r"(\d+(?:[.,]\d+)*)\s*(thousand|million|billion|trillion)", re.I)


def en_scaled(text):
    """'20 million' -> 20000000. The mirror of scaled_values(): without BOTH sides, a correct
    rendering of 'EUR 20 million' as 2千万 looks invented in one direction or the other."""
    out = set()
    for digits, word in EN_SCALED.findall(text):
        try:
            v = float(digits.replace(",", "")) * EN_SCALE[word.lower()]
        except ValueError:
            continue
        out.add(str(int(v)) if v == int(v) else str(v))
    return out


def source_numbers(src):
    """Every value the source licenses: literal digits, month names, spelled numerals."""
    vals = set()
    for m in NUM.findall(src):
        v = norm(m)
        if v:
            vals.add(v)
    low = src.lower()
    for w, n in MONTHS.items():
        if w in low:
            vals.add(str(n))
    for w, n in WORDS.items():
        if re.search(r"\b" + w + r"\b", low):
            vals.add(str(n))
    for ch, n in CJK_NUM.items():
        if ch in src:
            vals.add(str(n))
    # a percentage may be restated as its decimal, and vice versa
    for v in list(vals):
        try:
            f = float(v)
            vals.add(str(int(f * 100)) if f < 1 else str(f / 100))
        except ValueError:
            pass
    return vals


# CJK NUMERAL SCALING. 文言/中文 writes 20 million as 2千万 (2 x 10^7) and 126 trillion as 126万亿.
# Reading the bare digit and ignoring the scale marker makes every such correct rendering look like
# an invented number — the first version flagged 15-17% of documents, and the case I checked by hand
# was 「2千万欧元」 for "EUR 20 million", i.e. exactly right. A detector whose hits are mostly false
# is worse than none, because it trains you to ignore it.
SCALE = {"万": 10**4, "亿": 10**8, "兆": 10**12,
         "十": 10, "百": 10**2, "千": 10**3}
SCALED = re.compile(r"(\d+(?:[.,]\d+)*)\s*([十百千万亿兆]+)")


def scaled_values(text):
    """'2千万' -> 20000000 ; '126万亿' -> 1.26e14 ; '4.3亿' -> 430000000."""
    out = set()
    for digits, marks in SCALED.findall(text):
        try:
            v = float(digits.replace(",", ""))
        except ValueError:
            continue
        for ch in marks:
            v *= SCALE.get(ch, 1)
        out.add(str(int(v)) if v == int(v) else str(v))
    return out


def fabricated(src, out):
    """Numbers present in the output that the source does not license."""
    lic = source_numbers(src)
    # a source figure may be restated with a CJK scale marker, and vice versa
    lic |= scaled_values(src) | en_scaled(src)
    out_scaled = scaled_values(out)
    lic_nums = {n for n in lic}
    bad = []
    consumed = set()
    for digits, marks in SCALED.findall(out):
        consumed.add(digits)
    for m in NUM.findall(out):
        v = norm(m)
        if not v or v in lic_nums:
            continue
        if m.rstrip("%") in consumed:          # part of a scaled expression, judged below
            continue
        bad.append(m)
    for v in out_scaled:
        if v not in lic_nums:
            bad.append(v)
    return sorted(set(bad))
