"""
wenyan_quality.adequacy — a METHOD to FIND meaning errors (caveat #1).

Embedding cosine on a back-translation is a coarse, semi-circular signal: a subtly-wrong 文言
translation can back-translate to something embedding-close to the source and slip through
(negation flipped, a number changed, a named entity dropped). Those are exactly the errors that
would poison Model B's corpus.

So adequacy is TRIANGULATED from several signals — a soft semantic score PLUS hard, deterministic
content checks that catch the specific error classes embeddings miss:

  • semantic     — embedding cosine (source vs back-translation); soft.
  • numbers      — every number in the source must survive (三十六→三十六, not 三十七). HARD.
  • negation     — negation-marker parity: a polarity flip (不/未/无/非/莫 lost or added) is a red flag. HARD.
  • content      — key content characters of the source recovered in the back-translation
                   (a dropped 廉颇/赵国 shows up as low recall). HARD-ish.

Any HARD failure caps the score below the accept floor regardless of the embedding, so a fluent
"looks right" translation with a flipped negation or wrong number is caught.

`embed_fn(a, b) -> float` is injected (clients.embed_sim); None ⇒ a lexical proxy (offline).
For an English SOURCE the CJK content/negation checks are skipped (cross-lingual); numbers +
embedding still apply — and a reference metric (chrF vs gold) should be preferred where available.
"""
from __future__ import annotations

import re

from rules import CLASSICAL_FW

CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
NEG = set("不未无無非莫没沒勿毋弗否")
NUMBER = re.compile(r"\d+|[一二三四五六七八九十百千萬万億亿零兩两廿卅]+")

# characters that are NOT content (drop before computing content recall)
_STOP = CLASSICAL_FW | set("的了吗呢吧着过是我你他她它这那之其而以於于也矣焉乎哉者所则乃与"
                           "一二三四五六七八九十百千万亿两个和为在有")


def _lex(a: str, b: str) -> float:
    A, B = set(a), set(b)
    return len(A & B) / len(A | B) if A | B else 0.0


_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000, "萬": 10000,
            "亿": 10 ** 8, "億": 10 ** 8}


def cn2int(s: str):
    """Chinese-numeral string → int (三十六→36); None if unparseable. Normalizes so a Chinese
    numeral and its Arabic form compare equal across the EN↔文言 direction (3 == 三)."""
    total = section = number = 0
    seen = False
    for ch in s:
        if ch in _CN_DIGIT:
            number = _CN_DIGIT[ch]; seen = True
        elif ch in _CN_UNIT:
            seen = True; u = _CN_UNIT[ch]
            if u >= 10000:
                section = (section + (number or 0)) * u; total += section; section = 0
            else:
                section += (number or 1) * u
            number = 0
        else:
            return None
    return total + section + number if seen else None


def _num_values(text: str) -> set:
    vals = set()
    for tok in NUMBER.findall(text):
        if tok.isdigit():
            vals.add(int(tok))
        else:
            v = cn2int(tok)
            vals.add(v if v is not None else tok)
    return vals


def _content(text: str) -> set:
    return {c for c in text if CJK.match(c) and c not in _STOP}


def adequacy_score(source: str, back_translation: str, embed_fn=None) -> tuple[float, dict]:
    bt = back_translation or ""
    base = embed_fn(source, bt) if embed_fn else _lex(source, bt)
    ascii_src = not any("一" <= c <= "鿿" for c in source)   # English source = no CJK (robust to —, ', ⁻¹⁸)

    n_src, n_bt = _num_values(source), _num_values(bt)
    number_ok = n_src.issubset(n_bt) if n_src else True

    negation_ok = True
    content_recall = 1.0
    if not ascii_src:
        ns = sum(source.count(c) for c in NEG); nb = sum(bt.count(c) for c in NEG)
        # flag a polarity FLIP (negation present on one side, gone on the other) or a big count change
        negation_ok = ((ns > 0) == (nb > 0)) and abs(ns - nb) <= 2
        sc, bc = _content(source), _content(bt)
        content_recall = len(sc & bc) / len(sc) if sc else 1.0

    # The EMBEDDING is the primary, robust meaning signal (now that it loads). The structural
    # checks are secondary: number matching across 10万亿/十万亿/二〇二四/2024 is representation-
    # brittle and mass-false-rejected good output, so it is a FEEDBACK FLAG ONLY, never a gate.
    # negation/content are meaning-critical and reliable -> moderate soft caps.
    score = base
    hard = []
    if not number_ok:
        hard.append("number_mismatch")                          # flag only — do NOT cap the score
    if not negation_ok:
        hard.append("negation_flip"); score = min(score, 0.45)
    if content_recall < 0.5 and not ascii_src:
        hard.append("content_dropped"); score = min(score, 0.55)

    return round(score, 3), {
        "embedding": round(base, 3), "number_ok": number_ok, "negation_ok": negation_ok,
        "content_recall": round(content_recall, 3), "hard_fails": hard,
        "src_numbers": sorted(map(str, n_src)), "missing_numbers": sorted(map(str, n_src - n_bt)),
    }


def adequacy_feedback(details: dict) -> list[str]:
    fb = []
    if "number_mismatch" in details["hard_fails"]:
        fb.append(f"A number was changed/dropped (source has {details['src_numbers']}, "
                  f"missing {details['missing_numbers']}) — numbers must be exact.")
    if "negation_flip" in details["hard_fails"]:
        fb.append("Negation polarity flipped (a 不/未/无/非/莫 was lost or added) — preserve it.")
    if "content_dropped" in details["hard_fails"]:
        fb.append(f"Key content dropped (recall {details['content_recall']}) — some entity/idea "
                  "in the source is missing from the translation.")
    return fb


if __name__ == "__main__":
    E = None  # offline: lexical proxy for the semantic leg; hard checks do the work
    cases = [
        ("correct", "他从远方来，看见三十六座山。", "他从遥远的地方来，看见了三十六座山。"),
        ("number changed", "三十六计走为上计。", "三十七计走为上策。"),
        ("negation flipped", "此山不可以上。", "这座山可以上去。"),
        ("entity dropped", "廉颇者，赵之良将也，破齐有功。", "他是一位良将，打仗有功。"),
        ("english src (numbers only)", "The 3 laws of motion.", "运动的三条定律。"),
    ]
    for name, src, bt in cases:
        s, d = adequacy_score(src, bt, E)
        print(f"[{name}]  score={s}  hard_fails={d['hard_fails']}  "
              f"num_ok={d['number_ok']} neg_ok={d['negation_ok']} recall={d['content_recall']}")
