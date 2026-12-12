#!/usr/bin/env python3
"""
build_en_rules.py — the two material classes Model A is measurably missing.

DIAGNOSIS 1: ENGLISH HAS NO MECHANICAL RULE PAIRS. Measured on 48 held-out sources, #7c passes the
fidelity gate on 88% of Chinese but only 54% of English. Counting the training set explains why:

    kind                zh    en
    rule_number        248     0
    rule_heading       107     0
    clause_rhythm      153     0
    semantic_precision 149     0
    beauty             236   139
    fidelity            80    50

English received ONLY taste-style pairs. The mechanical rule pairs — chosen vs rejected differing
by exactly one corruption, pure rule signal with no style entanglement — are what fixed the heading
bug and number fidelity for Chinese in #4, and they were simply never built for English sources.
This is not a modelling problem; it is a gap in the material.

DIAGNOSIS 2: NOTHING TEACHES THE MODEL TO OBEY AN INJECTED GLOSSARY. delta_translate.py fixes
book-level consistency by putting `已定译名：X→Y` in the prompt and requiring the model to reuse Y.
Verified in an ablation that the constraint reaches the prompt (LTCR-1 0.393 -> 1.000 with a
compliant backend) — but nothing in any training set ever rewarded COMPLYING with such a
constraint. The agent architecture assumes an ability the model was never trained to have.

Both classes are built MECHANICALLY here: no generation, no LLM, no judge. Chosen and rejected
differ by exactly one edit, which is principle P1 (minimal pairs) and the reason the #4 rule pairs
worked when taste-based material did not.

  python3 build_en_rules.py --out en_rules.jsonl --constraints constraint_pairs.jsonl
"""
import argparse, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
CJK = re.compile(r"[一-鿿]")
HEAD = re.compile(r"^(#{1,6})\s*(.+)$", flags=re.M)
NUMTOK = re.compile(r"\d[\d,\.]*")
# same definition the fidelity gate uses: acronyms and alphanumeric codes must survive verbatim.
# Ordinary English words are NOT keywords — translating them is the job.
KEYWORD = re.compile(r"\b[A-Z]{2,}(?:[\-–][A-Z0-9]+)*\b|\b[A-Za-z]+\d[A-Za-z0-9\-]*\b")
INSTR_EN = ("Translate the following into Classical Chinese (文言文). Preserve every number, "
            "acronym, code and markdown structure exactly.")
INSTR_ZH = "将下列内容译为文言文。数字、专有名词、英文缩写、代码与标记须原样保留。"


def is_english(t):
    return len(re.findall(r"[A-Za-z]", t)) > len(CJK.findall(t))


def strip_heading(t):
    return HEAD.sub(lambda m: m.group(2), t, count=1) if HEAD.search(t) else None


def mangle_number(t, rng):
    n = list(NUMTOK.finditer(t))
    if not n:
        return None
    m = rng.choice(n)
    core = m.group(0).replace(",", "")
    if not core.replace(".", "").isdigit():
        return None
    alt = core + "0" if "." not in core else core.rstrip("0123456789") + "9"
    return t[:m.start()] + alt + t[m.end():] if alt != core else None


def drop_keyword(t, rng):
    ks = list(KEYWORD.finditer(t))
    if not ks:
        return None
    m = rng.choice(ks)
    return t[:m.start()] + t[m.end():]


# A wrong rendering must be a PLAUSIBLE ALTERNATIVE, not gibberish. The failure being trained
# against is the near-miss (康德 vs 堪德) — two renderings a translator could genuinely produce.
#
# A first version fell back to reversing the characters when no substitution was available, which
# produced 无形之手 -> 手之形无 and 飞行 -> 行飞. That is nonsense, and a model learns nothing from
# preferring sense over nonsense — it already does. Worse, the loose term selector was pinning
# things that are not proper nouns at all (师曰 = "the master said"). Both are removed: perturbation
# is now substitution-only, and a term must contain a TRANSLITERATION character to qualify, since
# transliterated names are the class that actually drifts.
NEAR = {
    "康": "慷", "德": "得", "巴": "把", "黎": "梨", "牛": "钮", "顿": "吨", "伦": "论",
    "敦": "墩", "斯": "思", "特": "忒", "尔": "耳", "利": "李", "亚": "雅", "马": "玛",
    "克": "刻", "兰": "岚", "格": "阁", "罗": "萝", "阿": "啊", "拉": "喇", "里": "理",
    "佛": "弗", "夫": "孚", "姆": "母", "纳": "那", "诺": "洛", "卡": "咖", "加": "迦",
    "哈": "哈", "赫": "荷", "尼": "泥", "西": "锡", "维": "唯", "多": "铎", "波": "泊",
    "洛": "落", "莫": "墨", "贝": "北", "森": "深", "登": "邓",
    "汉": "翰", "堡": "保", "廷": "亭", "达": "答", "萨": "撒", "泰": "太", "费": "菲",
}
TRANSLIT = set("康德巴黎牛顿伦敦斯特尔利亚马克兰格罗阿拉里佛夫姆纳诺卡加哈赫尼西维多波洛莫贝森登汉堡廷达萨泰费")


def perturb_term(term, rng):
    """Substitution only. Returns None when no plausible variant exists — yielding fewer, correct
    pairs beats padding the count with pairs that teach the wrong lesson."""
    opts = [i for i, ch in enumerate(term) if ch in NEAR and NEAR[ch]]
    if not opts:
        return None
    i = rng.choice(opts)
    return term[:i] + NEAR[term[i]] + term[i + 1:]


def _left(t, w):
    i = t.find(w)
    return t[i - 1] + w if i > 0 and CJK.match(t[i - 1]) else None


def _right(t, w):
    i = t.find(w)
    return w + t[i + len(w)] if i >= 0 and i + len(w) < len(t) and CJK.match(t[i + len(w)]) else None


def load_pairs(paths):
    out = []
    for p in paths:
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            src = r.get("input") or r.get("source")
            tgt = r.get("output") or r.get("chosen")
            if src and tgt:
                out.append((src, tgt))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+",
                    default=[os.path.join(HERE, "quality_bestN_gated.jsonl")])
    ap.add_argument("--out", default=os.path.join(HERE, "en_rules.jsonl"))
    ap.add_argument("--constraints", default=os.path.join(HERE, "constraint_pairs.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    pairs = load_pairs(args.src)
    en = [(s, t) for s, t in pairs if is_english(s)]
    print(f"[src] {len(pairs)} pairs | {len(en)} predominantly English")

    # ---- class 1: English mechanical rule pairs -------------------------------------------
    rules, counts = [], {}
    for s, t in en:
        for fn, kind in ((strip_heading, "rule_heading"),
                         (lambda x: mangle_number(x, rng), "rule_number"),
                         (lambda x: drop_keyword(x, rng), "rule_keyword")):
            bad = fn(t)
            if bad and bad.strip() and bad.strip() != t.strip():
                rules.append({"source": s, "lang": "en", "chosen": t, "rejected": bad,
                              "kind": kind})
                counts[kind] = counts.get(kind, 0) + 1

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rules:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[en rules] {len(rules)} pairs -> {args.out}   {counts}")

    # ---- class 2: glossary-constraint pairs ------------------------------------------------
    # The prompt states an agreed rendering; chosen honours it, rejected uses a near-miss variant.
    # Built from BOTH languages: obeying an in-context constraint is not a language-specific skill.
    # PROPER-NOUN DETECTION BY POS TAGGING, not by hand-rolled heuristics.
    #
    # Three successive heuristics all failed here, and it is worth recording why. (1) "contains a
    # transliteration character" pinned 公里, 千克, 月利率 and even 最多 — a scope word the fidelity
    # gate explicitly protects, so corrupting it would have set two training signals against each
    # other. (2) Maximal-substring growth fixed 尼器/阻尼器 but not the false positives. (3) A
    # document-frequency (TF-IDF) filter helped but still left ~40% wrong.
    #
    # The actual discriminator is grammatical, so use a part-of-speech tagger — which is what DelTA
    # does too (spaCy). jieba's nr/ns/nt/nz tags separate all of the above correctly:
    #     敦煌 ns, 苏格拉底 ns, 胡塞尔 nr, 米兰达 nr, 汉藏语系 nz   -> keep
    #     费用 n, 公里 q, 千克 q, 最多 d+m, 古籍特藏 n+n           -> drop
    import jieba.posseg as pseg
    NAME_TAGS = ("nr", "ns", "nt", "nz")
    # jieba's `ns` (place) tag also covers DIRECTIONAL LOCATIVES and measure-like compounds, which
    # is how 二里, 西南, 西北, 东西 became the four most frequent "proper nouns" in the #8 set —
    # two-thirds of the slice by instance count. Corrupting a direction yields an obvious non-word,
    # so the pair is trivially easy and teaches far less than a real near-miss (德宗 -> 得宗).
    DIRECTION = set("东西南北中上下左右前后内外")
    MEASURE = set("里尺丈斤两寸亩石斗升")

    NUMERAL = set("一二三四五六七八九十百千万两数半")

    def is_namelike(w):
        # ENTIRELY directional -> a locative, not a name: 东西, 西南, 西北, 上下.
        # A first-character test is too blunt: it also kills 西王母 and 西门豹, which are real
        # proper nouns that merely begin with a direction. Require ALL characters to be directional.
        if all(c in DIRECTION for c in w):
            return False
        # numeral + measure -> a distance/quantity: 二里, 三尺, 十斤
        if w[-1] in MEASURE and all(c in NUMERAL | MEASURE for c in w):
            return False
        return True

    def proper_nouns(text):
        return [w.word for w in pseg.cut(text)
                if w.flag.startswith(NAME_TAGS) and len(w.word) >= 2]

    cons, seen = [], 0
    for s, t in pairs:
        # must be a tagged proper noun AND recur — only a repeated term can be rendered
        # inconsistently across a document.
        # A 虚词 never sits inside a proper noun, so a candidate containing one is a mis-segmented
        # fragment (jieba returned 斯之舟 out of 忒修斯之舟). Cheap, and it costs no true positives.
        FW = set("之而以於于也者其则乃与夫故且若为所")
        terms = sorted({w for w in proper_nouns(t)
                        if t.count(w) >= 2 and not (FW & set(w)) and is_namelike(w)},
                       key=lambda w: -t.count(w))[:1]
        if not terms:
            continue
        term = terms[0]
        wrong = perturb_term(term, rng)
        if not wrong or wrong == term:
            continue
        # rejected renders it inconsistently: first occurrence keeps the agreed form, later ones drift
        idx = t.find(term, t.find(term) + 1)
        if idx < 0:
            continue
        bad = t[:idx] + wrong + t[idx + len(term):]
        glossary = f"已定译名（必须沿用，不得改译）：{term}→{term}"
        cons.append({"source": s, "lang": "en" if is_english(s) else "zh",
                     "chosen": t, "rejected": bad, "kind": "constraint_term",
                     "prompt_extra": glossary})
        seen += 1

    with open(args.constraints, "w", encoding="utf-8") as f:
        for r in cons:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    zh = sum(1 for r in cons if r["lang"] == "zh")
    print(f"[constraint] {len(cons)} pairs -> {args.constraints}  (zh {zh}, en {len(cons)-zh})")
    print("\nBoth classes are minimal pairs: chosen and rejected differ by exactly one edit.")


if __name__ == "__main__":
    main()
