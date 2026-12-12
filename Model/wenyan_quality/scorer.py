"""
wenyan_quality.scorer — quality gates for Classical Chinese (文言文) generation.

Refined design (per project requirements):

  A  CORRECTNESS  ...... HARD GATE. Two parts, both must pass:
        A1 semantic adequacy  — meaning preserved (back-translation similarity)
        A2 term fidelity      — modern/technical/English terms with NO classical
                                equivalent (人工智能, "oxide") are PRESERVED verbatim
                                or via glossary, never coined into a lossy word.
      Fail ⇒ REJECT and return structured feedback for regeneration.

  S  STRUCTURE  ....... HARD GATE with a HIGH threshold. Measures classical-ness
      AND classical grammar / natural 文言文 usage. Below threshold ⇒ regenerate.
      Hard vetoes: any vernacular grammatical marker, any un-licensed anachronism.

  G  GENERALITY ....... TAG ONLY. Reported as metadata; never gates.

The corpus is pure 文言文 + math. The ONLY licensed non-文言 spans are protected
terms (named entities / technical / English), kept as loanwords — exactly how
佛, 菩薩, 葡萄 entered the classical lexicon by 音译/借词.

Rule features are a cheap pre-filter and the hard-veto layer. The HIGH S gate is
decisive only when the naturalness leg (a classical-LM perplexity score or an
LLM-judge, passed in via `naturalness=`) is wired — rules alone cannot certify
0.80-grade grammar across genres, so without it S is returned as `provisional`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
LATIN = re.compile(r"[A-Za-z][A-Za-z\-']*[A-Za-z]|[A-Za-z]")
ARABIC = re.compile(r"\d")


def cjk_chars(text: str) -> list[str]:
    return [c for c in text if CJK.match(c)]


def _sat(x: float, target: float) -> float:
    return 0.0 if target <= 0 else max(0.0, min(1.0, x / target))


# --------------------------------------------------------------------------- S
CLASSICAL_FW_WEIGHTS = {
    "之": 1.0, "乎": 1.0, "者": 1.0, "也": 1.0, "矣": 1.0, "焉": 1.0, "哉": 1.0,
    "其": 0.8, "於": 1.0, "于": 0.6, "以": 0.6, "而": 0.7, "則": 1.0, "则": 0.8,
    "乃": 0.9, "夫": 0.7, "故": 0.5, "且": 0.5, "所": 0.6, "若": 0.5, "為": 0.4,
    "耳": 1.0, "耶": 1.0, "邪": 0.8, "歟": 1.0, "欤": 1.0, "斯": 0.7, "亦": 0.5,
    "弗": 1.0, "勿": 0.9, "莫": 0.7, "未": 0.6, "非": 0.5, "毋": 1.0, "匪": 0.9,
    "孰": 0.9, "曷": 1.0, "奚": 1.0, "胡": 0.5, "盍": 1.0,
}

# classical content/pronoun words — presence supports natural classical usage even
# when function-word density is low (terse narrative). Proxy for the naturalness leg.
CLASSICAL_POS = set(
    "見见曰置入出取有無无此彼吾汝子君臣民天地人心目食飲饮言行知欲能方倏易興兴"
    "衰生死往來来今昔嘗尝遂即既乃始復复皆咸俱惟唯是為为謂谓云問问應应當当"
)

# sentence-final classical particles (measured at clause ends)
FINAL_PARTICLES = set("也矣焉耳乎哉邪耶歟欤爾尔")

# NB: false-friends 可以/过/過/着/著/所以 are classical-valid and were REMOVED (they caused the
# 山海经 "不可以上" S=0 false-veto). Authoritative authenticity now lives in rules.py.
VERNACULAR_MARKERS = {
    "的": 1.0, "了": 1.0,
    "吗": 1.0, "呢": 0.9, "吧": 1.0, "把": 0.7, "们": 1.0, "們": 1.0,
    "什么": 1.0, "什麼": 1.0, "怎么": 1.0, "怎麼": 1.0, "这个": 1.0, "這個": 1.0,
    "那个": 1.0, "那個": 1.0, "已经": 1.0, "已經": 1.0, "因为": 1.0, "因為": 1.0,
    "但是": 0.9, "没有": 0.9, "沒有": 0.9, "这样": 0.9,
    "這樣": 0.9, "东西": 0.8, "東西": 0.8, "时候": 0.9, "時候": 0.9, "知道": 0.7,
    "觉得": 0.9, "覺得": 0.9, "现在": 0.8, "現在": 0.8, "我们": 0.9, "我們": 0.9,
    "他们": 0.9, "他們": 0.9, "你们": 0.9, "你們": 0.9,
}

# modern CONTENT words that must not survive as 文言 prose (lexical anachronism)
MODERN_CONTENT_WORDS = {
    "海量", "数据", "數據", "一样", "一樣", "突然", "一阵", "一陣", "感到",
    "迅速", "思考", "创造", "創造", "改变", "改變", "信息", "系统", "系統",
    "网络", "網絡", "科技", "现代", "現代",
}


def _count_weighted(text: str, weights: dict[str, float]) -> float:
    total = 0.0
    for token, w in sorted(weights.items(), key=lambda kv: -len(kv[0])):
        if len(token) > 1:
            total += text.count(token) * w
    for token, w in weights.items():
        if len(token) == 1:
            total += text.count(token) * w
    return total


def _final_particle_rate(text: str) -> float:
    clauses = [c for c in re.split(r"[，。；！？、]", text) if cjk_chars(c)]
    if not clauses:
        return 0.0
    hits = sum(1 for c in clauses if c.strip()[-1] in FINAL_PARTICLES)
    return hits / len(clauses)


def construction_bonus(text: str) -> tuple[float, dict]:
    hits = {
        "judgment_者也": len(re.findall(r"者[^，。；]{0,12}也", text)),
        "neg_classical": sum(text.count(c) for c in "弗勿莫未毋匪"),
        "passive_為所": len(re.findall(r"為[^，。；]{0,8}所", text))
        + len(re.findall(r"[见見][笑疑欺辱]", text)),
    }
    clauses = [c for c in re.split(r"[，；]", text) if c]
    par = sum(1 for a, b in zip(clauses, clauses[1:])
              if len(cjk_chars(a)) >= 2 and len(cjk_chars(a)) == len(cjk_chars(b)))
    hits["parallelism"] = par
    raw = (min(hits["judgment_者也"], 2) * 0.05 + min(hits["neg_classical"], 3) * 0.02
           + min(hits["passive_為所"], 2) * 0.04 + min(par, 3) * 0.03)
    return min(raw, 0.20), hits


VM_VETO_RATE = 0.02          # any real vernacular presence vetoes S
S_THRESHOLD = 0.80           # HIGH gate — regenerate until cleared


def structural_authenticity(text: str, naturalness: float | None = None) -> dict:
    chars = cjk_chars(text)
    n = len(chars)
    if n == 0:
        return {"score": 0.0, "hard_veto": True, "reason": "no CJK"}

    cf_rate = _count_weighted(text, CLASSICAL_FW_WEIGHTS) / n
    vm_rate = _count_weighted(text, VERNACULAR_MARKERS) / n
    anach = sum(text.count(w) for w in MODERN_CONTENT_WORDS)
    anach_rate = anach / n
    pos_rate = sum(1 for c in chars if c in CLASSICAL_POS) / n
    fin_rate = _final_particle_rate(text)
    constr, constr_hits = construction_bonus(text)

    classical_term = _sat(cf_rate, 0.10)
    grammar_term = min(1.0, _sat(pos_rate, 0.30) * 0.5 + _sat(fin_rate, 0.25) * 0.3
                       + (constr / 0.20) * 0.2)
    vm_penalty = _sat(vm_rate, 0.03)
    anach_penalty = _sat(anach_rate, 0.06)

    rule_score = max(0.0, min(1.0,
        0.30 + 0.35 * classical_term + 0.20 * grammar_term
        - 0.75 * vm_penalty - 0.45 * anach_penalty))

    hard_veto = (vm_rate >= VM_VETO_RATE) or (anach >= 1)

    if naturalness is None:
        score, provisional = rule_score, True
    else:
        score, provisional = 0.4 * rule_score + 0.6 * naturalness, False

    return {
        "score": round(score, 3),
        "rule_score": round(rule_score, 3),
        "naturalness": naturalness,
        "provisional": provisional,
        "hard_veto": hard_veto,
        "grammar_term": round(grammar_term, 3),
        "classical_fw_per100": round(cf_rate * 100, 2),
        "vernacular_per100": round(vm_rate * 100, 2),
        "anachronisms": anach,
        "constructions": constr_hits,
    }


# --------------------------------------------------------------------------- G
NUMERAL_CHARS = set("一二三四五六七八九十百千萬万億亿零兩两廿卅半")
GANZHI = re.compile(f"[甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥]")
DATE_HINT = re.compile(r"[年月日歲岁載载]")


def generality_tag(text: str) -> dict:
    """G is a TAG ONLY — metadata, never a gate."""
    chars = cjk_chars(text)
    n = len(chars) or 1
    numerals = sum(1 for c in text if c in NUMERAL_CHARS) + len(ARABIC.findall(text))
    dates = len(GANZHI.findall(text)) + len(DATE_HINT.findall(text))
    specificity = _sat((numerals + 2.0 * dates) / n, 0.12)
    g = 1.0 - specificity
    label = "general/abstract" if g >= 0.66 else "mid" if g >= 0.33 else "concrete/specific"
    return {"tag": label, "generality": round(g, 3), "numerals": numerals, "dates": dates}


# --------------------------------------------------------------------- A (gate)
# Modern concepts with no clean classical equivalent — PRESERVE, never coin.
# Seed list; extend via the glossary passed to the pipeline.
NO_CLASSICAL_EQUIVALENT = {
    "人工智能", "互联网", "互聯網", "计算机", "計算機", "电脑", "電腦", "氧化物",
    "分子", "原子", "基因", "细胞", "細胞", "疫苗", "数据库", "數據庫", "算法",
    "神经网络", "神經網絡", "芯片", "卫星", "衛星", "雷达", "雷達", "激光",
    "手机", "手機", "程序", "软件", "軟件", "半导体", "半導體",
}


ENGLISH_STOP = {
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "at", "for", "from",
    "with", "by", "is", "are", "was", "were", "be", "it", "its", "this", "that",
    "as", "into", "than", "then", "when", "protects", "protect", "makes", "make",
    "metal", "layer", "rust", "world", "learns", "learn",
}


def extract_protected_terms(source: str, glossary: dict[str, str] | None = None,
                            ner=None) -> list[str]:
    """Terms that must survive translation verbatim / via glossary. Ordinary
    vocabulary is translatable; only these are PROTECTED:
      • explicit glossary keys and no-classical-equivalent concepts
      • numbers
      • NER-detected proper nouns (hook)
      • for a CJK-dominant source only: embedded Latin tokens (= foreign/technical).
    An English SOURCE is not blanket-protected — ordinary English words translate;
    its technical terms/proper nouns must come from the glossary or NER."""
    glossary = glossary or {}
    terms: set[str] = set()
    terms |= {k for k in glossary if k in source}
    terms |= {t for t in NO_CLASSICAL_EQUIVALENT if t in source}
    # NUMBERS ARE NOT PROTECTED TERMS — classical 文言 correctly renders them as Chinese numerals
    # (10万亿→十万亿). Requiring the Arabic digits verbatim rejected 29/30 good outputs; value-
    # preservation is checked by adequacy.number instead. Technical IDENTIFIERS keep their LETTER
    # part via the Latin rule below (GPT-4 → protects "GPT"; H2O → "H"/"O" are len<2, rely on adequacy).
    if ner:
        terms |= set(ner(source))
    non_space = len(re.findall(r"\S", source)) or 1
    if len(cjk_chars(source)) >= 0.15 * non_space:      # Chinese-dominant source
        terms |= {t for t in LATIN.findall(source) if len(t) >= 2}
    terms = {t for t in terms if t.lower() not in ENGLISH_STOP}
    return sorted(terms, key=len, reverse=True)


def term_fidelity(source: str, translation: str,
                  glossary: dict[str, str] | None = None, ner=None) -> dict:
    """Each protected term must appear in the translation as itself OR its
    glossary-approved rendering. A dropped/altered term (人工智能→徒智) fails."""
    glossary = glossary or {}
    protected = extract_protected_terms(source, glossary, ner)
    missing = []
    for t in protected:
        accepted = {t, glossary.get(t, t)}
        if not any(a and a in translation for a in accepted):
            missing.append(t)
    score = 1.0 if not protected else 1.0 - len(missing) / len(protected)
    return {"score": round(score, 3), "protected": protected, "missing": missing,
            "passed": len(missing) == 0}


# Lenient screen, NOT the real meaning gate. The multilingual MiniLM embedding is only weakly
# discriminative on complex/technical Chinese paraphrases (faithful pairs measured at 0.65–0.72),
# so a 0.75 floor mass-rejected good 文言. It now catches only GROSS meaning failures; the reliable
# meaning judgment is RECOVERABILITY (blind reconstruction + majority-voted entailment judge).
ADEQUACY_FLOOR = 0.55


def correctness(source: str, translation: str,
                glossary: dict[str, str] | None = None,
                adequacy: float | None = None, ner=None) -> dict:
    """A gate = term fidelity AND semantic adequacy. `adequacy` is a 0–1 similarity
    from a SEPARATE back-translation model (pipeline supplies it); None ⇒ unmeasured."""
    tf = term_fidelity(source, translation, glossary, ner)
    adequacy_ok = (adequacy is None) or (adequacy >= ADEQUACY_FLOOR)
    passed = tf["passed"] and (adequacy is not None) and adequacy_ok
    return {
        "passed": passed,
        "term_fidelity": tf,
        "adequacy": adequacy,
        "adequacy_measured": adequacy is not None,
        "adequacy_ok": adequacy_ok,
    }


# ------------------------------------------------------------------ verdict
@dataclass
class Verdict:
    accept: bool
    source: str
    translation: str
    A: dict
    S: dict
    G: dict
    feedback: list[str] = field(default_factory=list)


def build_feedback(A: dict, S: dict) -> list[str]:
    fb = []
    tf = A["term_fidelity"]
    if tf["missing"]:
        fb.append("PRESERVE these terms verbatim (do NOT coin a classical word or "
                  f"drop them): {', '.join(tf['missing'])}.")
    if A["adequacy_measured"] and not A["adequacy_ok"]:
        fb.append(f"Meaning drifted (adequacy {A['adequacy']:.2f} < {ADEQUACY_FLOOR}); "
                  "re-render so a back-translation matches the source.")
    if S.get("hard_veto"):
        if S["vernacular_per100"] > 0:
            fb.append("Remove modern grammatical markers (的/了/吗/把/被 …).")
        if S["anachronisms"]:
            fb.append("Replace modern content words with classical equivalents "
                      "(e.g. 海量→浩繁, 数据→数).")
    if not S.get("hard_veto") and S["score"] < S_THRESHOLD:
        fb.append(f"Raise classical grammar/naturalness: S={S['score']} < {S_THRESHOLD}. "
                  "Use classical particles (之/其/而/也/矣), judgment/negation frames, "
                  "and terser monosyllabic diction.")
    return fb


def evaluate(source: str, translation: str,
             glossary: dict[str, str] | None = None,
             adequacy: float | None = None,
             naturalness: float | None = None, ner=None) -> Verdict:
    A = correctness(source, translation, glossary, adequacy, ner)
    S = structural_authenticity(translation, naturalness)
    G = generality_tag(translation)
    s_ok = (not S.get("hard_veto")) and (S["score"] >= S_THRESHOLD)
    accept = A["passed"] and s_ok
    fb = [] if accept else build_feedback(A, S)
    return Verdict(accept, source, translation, A, S, G, fb)


if __name__ == "__main__":
    # sanity demo (no LLM hooks ⇒ adequacy/naturalness None ⇒ S provisional)
    src = "人工智能正在迅速改变世界，它能从海量数据中学习。"
    for label, wy in [
        ("coined 智械 (now FAILS: term altered)", "智械之兴，倏忽易世，能括浩繁之数以自学。"),
        ("keeps 人工智能 (correct target)", "人工智能方倏忽易世，能括浩繁之数以自学。"),
        ("Baidu (anachronism + term mangled)", "徒智始速变世，能从海量立中学者。"),
    ]:
        v = evaluate(src, wy, adequacy=0.9, naturalness=0.9)
        print(f"[{label}]\n  {wy}")
        print(f"  accept={v.accept}  A.passed={v.A['passed']} "
              f"missing={v.A['term_fidelity']['missing']}  "
              f"S={v.S['score']} veto={v.S['hard_veto']}  G={v.G['tag']}")
        if v.feedback:
            print("  feedback: " + " | ".join(v.feedback))
        print()
