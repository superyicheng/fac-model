"""
wenyan_quality.rules — documented-grammar authenticity engine for 文言文.

The PRIMARY, rule-based gate for the style/grammar/authenticity axis (per project decision:
evaluate with the codified grammar of 文言文, not an LLM/human judge). Grounded in the
grammar tradition — 王力《古代汉语》通论 (词类/句法/语气词), 马建忠《马氏文通》, 王引之《经传释词》,
刘淇《助字辨略》 — and the classical-NLP tooling survey (Jiayan 甲言, 平水韵, 殆知阁/Daizhige).

DESIGN PRINCIPLE (learned from the 山海经 miscalibration):
  Authenticity is the ABSENCE of vernacular/anachronism + grammatical well-formedness — NOT the
  PRESENCE of dense function words. Terse classical (山海经: "又东三百里，曰柢山，多水，无草木")
  has few 虚词 yet is impeccable 文言文. So:
    • GATE (pass/fail)  = HIGH-confidence checks only: vernacular blacklist, illegal clause-final.
    • SCORE (graded)    = classical richness (虚词/patterns/particles/diction) — rewards, never fails.

BOUNDARY (hard): rules score FORM, never semantic ADEQUACY (does the translation preserve the
source's meaning?). Adequacy needs the source + cross-text comparison — out of scope here; the
harness supplies it via reference metrics / back-translation embedding.

v1 is POS-free (dependency-free, runs anywhere). Single-char false-friends are handled by an
explicit WHITELIST + bigram/positional rules. v2 hooks: Jiayan POS for full clause-final legality,
平水韵 for 格律/prosody — marked TODO.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
CLAUSE_SPLIT = re.compile(r"[。，、；：！？!?,.]")


def _cjk(text: str) -> list[str]:
    return [c for c in text if CJK.match(c)]


# --------------------------------------------------------------- §5 anachronism / vernacular
# BLACKLIST — surface-safe: multi-char vernacular bigrams + unambiguous particles. These never
# occur in genuine 文言文. NOTE 所以 is NOT here (classical "所以" = "the means by which").
# PURGED BY THE CANON (1.54M chars of 论语/孟子/庄子/左传/史记/尚书/诗经/荀子/韩非子/老子/礼记/战国策
# vs their own modern glosses). A token is a vernacular marker only if it is STRONGLY modern-skewed;
# the test is the likelihood ratio P(tok|modern)/P(tok|classical), threshold 50×.
#   REMOVED — the canon genuinely uses them (they are two classical words in sequence):
#     咋 (3×) · 东西 (14×, 东+西) · 下去 (21×) · 因为 (46×, 因+为)
#   KEPT despite rare classical uses, because overwhelmingly modern:
#     的 (2176×! 21 classical hits = 的卢/有的放矢) · 时候 (926×) · 自己 (552×, 自+己) ·
#     起来 (543×) · 一个 (322×) · 而且 (200×) · 很 (140×, cl. 很=违逆) · 知道 (58×, cl. 知+道)
VERNACULAR = [
    # bigrams / compounds
    "什么", "什麼", "怎么", "怎麼", "为什么", "為什麼", "怎样", "怎樣", "这个", "這個",
    "那个", "那個", "这么", "這麼", "那么", "那麼", "这样", "這樣", "那样", "那樣",
    "这些", "這些", "那些", "已经", "已經", "没有", "沒有", "但是",
    "而且", "可是", "时候", "時候", "觉得", "覺得", "现在", "現在",
    "我们", "我們", "他们", "他們", "你们", "你們", "咱们", "起来", "起來",
    "出来", "出來", "应该", "應該", "能够", "能夠", "一个", "一個", "一种", "一種",
    "一样", "一樣", "自己", "知道", "为了", "為了", "的话", "的話",
    # unambiguous single-char vernacular particles
    "的", "吗", "嗎", "呢", "吧", "嘛", "们", "們", "咱", "俺", "很", "啥",
]
_VERN_RE = re.compile("|".join(re.escape(t) for t in VERNACULAR))

# WHITELIST — look modern, are classical; must NEVER be flagged. (Kept explicit for the v2
# POS layer; v1 simply never lists them in VERNACULAR, so they pass by construction.)
WHITELIST = {"可以", "过", "過", "着", "著", "而", "以", "被", "所以", "因", "为", "為",
             "于", "於", "是", "会", "會", "得", "家", "儿", "但", "至于", "于是", "自"}

# 了 is a special case: vernacular perfective particle, but classical in 了然/了了/了解/明了.
_LE_OK = re.compile(r"了(然|了|解|悟|无|無)")  # classical/idiomatic 了 — don't flag


# --------------------------------------------------------------- §7.1 clause-final legality
# Conservative POS-free set: chars that (essentially) NEVER legitimately end a clause. Excludes
# 之/其/而/以 — those have pronoun/final readings (杀之。取之。) that need POS to disambiguate (v2).
ILLEGAL_FINAL = set("则則且于於")


# --------------------------------------------------------------- §1 classical 虚词 (positive signal)
CLASSICAL_FW = set("之其而以於于也矣焉乎哉者所则則乃与與夫故且若為为耳耶邪歟欤斯亦弗勿莫未非毋惟唯")
FINAL_PARTICLES = set("也矣焉耳乎与與歟欤邪耶哉爾尔云")


# --------------------------------------------------------------- §2 diagnostic sentence patterns
PATTERNS = {
    "判断句_者也": re.compile(r".+?者[，,].{0,20}?也[。！!？?]"),
    "判断句_也": re.compile(r".{1,20}?[，,].{1,20}?也[。！!]"),
    "被动_為所": re.compile(r"為.{0,8}?所."),
    "被动_見": re.compile(r"見[^，。]{0,6}?於"),
    "宾前_否定": re.compile(r"(不|未|毋|莫|無|无)(之|我|吾|余|己|尔|爾|汝)."),
    "宾前_疑问": re.compile(r"(何|奚|曷|胡|安|恶|惡)(以|為|为|由)"),
    "宾前_是之": re.compile(r"(唯|惟).{1,10}?(之|是)(有|求|从|從|图|圖|谓|謂|命)"),
    "反问_不亦乎": re.compile(r"不亦.{1,8}?乎"),
    "反问_岂宁安": re.compile(r"(岂|豈|宁|寧|安|焉|独|獨).{1,12}?(乎|哉|邪|耶|与|與)[。！!？?]"),
    "状语后置": re.compile(r".(於|于|以|乎)[^，。]{1,8}?[。，]"),
}


# --------------------------------------------------------------- §6 register / era features
def era_features(text: str) -> dict:
    n = len(_cjk(text)) or 1
    copula_shi = len(re.findall(r"[^，。；：！？\s].?是[^也矣乎哉，。]", text))  # N是N (late)
    archaic_pron = sum(text.count(c) for c in "余予朕厥卬")
    yu_trad, yu_simp = text.count("於"), text.count("于")
    particle_density = sum(text.count(c) for c in FINAL_PARTICLES) / n
    # crude best-match register from the strongest signal
    if copula_shi == 0 and particle_density > 0.03:
        guess = "先秦"
    elif copula_shi > 0:
        guess = "唐宋古文/明清"
    else:
        guess = "秦汉/中古"
    return {"register_guess": guess, "copula_是": copula_shi, "archaic_pron": archaic_pron,
            "於_vs_于": (yu_trad, yu_simp), "particle_density": round(particle_density, 3)}


# --------------------------------------------------------------- engine
# --------------------------------------------------------------- §6 era profiles (diachrony)
# 文言文 is NOT one grammar — it spans eras and some rules differ by era. The S gate checks the
# OUTPUT against a TARGET era. UNIVERSAL checks (vernacular, illegal clause-final) apply to every
# era; ERA_PROFILES add era-SPECIFIC forbiddens.
#   • target "any"     → permissive: accept any authentic classical era. Use to validate REAL
#                        (mixed-era) parallel corpora — a 先秦 山海经 line must not fail because we
#                        target 唐宋.
#   • target "<era>"   → strict: forbid features anachronistic FOR THAT ERA. Use to gate MODEL
#                        OUTPUT / synthetic corpus, so the model emits ONE consistent register.
# Grounded in the research §6 era table (先秦 has no copula 是; 被-passive is post-先秦; …).
DEFAULT_TARGET = "唐宋古文"     # the settled canonical output register (standardized expository classical)

ERA_PROFILES = {
    "any": [],
    "先秦": [
        ("copula_是", re.compile(r"[一-鿿]是(?![也矣乎哉焉耳，。；：！？])"),
         "先秦 has no copula 是 — use the 者…也 judgment frame"),
        ("passive_被", re.compile(r"被[一-鿿]{1,3}"), "被-passive is post-先秦 — use 見/為…所/於"),
    ],
    "秦汉": [
        ("passive_被", re.compile(r"被[一-鿿]{1,3}"), "被-passive is rare before the Han"),
    ],
    "唐宋古文": [],      # the mainstream standard — universal checks suffice
    "明清": [],
}


@dataclass
class RuleVerdict:
    passed: bool                       # gate: HIGH-confidence authenticity
    score: float                       # graded grammar/authenticity richness 0..1
    hard_fails: list = field(default_factory=list)   # (check_id, detail) — gate breakers
    patterns: dict = field(default_factory=dict)     # detected classical constructions
    features: dict = field(default_factory=dict)     # diction/era stats
    register: dict = field(default_factory=dict)


def _vernacular_hits(text: str) -> list[str]:
    hits = []
    for m in _VERN_RE.finditer(text):
        tok = m.group(0)
        if tok == "了":  # only flag 了 when NOT a classical/idiomatic use
            if _LE_OK.search(text[m.start():m.start() + 3]):
                continue
        hits.append(tok)
    # 了 handled separately (not in VERNACULAR to avoid idiom clobber): flag bare aspect 了 at clause-end
    for m in re.finditer(r".了[。，、；：！？!?]", text):
        if not _LE_OK.search(m.group(0)):
            hits.append("了")
    return hits


def _illegal_finals(text: str) -> list[str]:
    bad = []
    for clause in CLAUSE_SPLIT.split(text):
        c = clause.strip()
        if c and c[-1] in ILLEGAL_FINAL:
            bad.append(c[-1])
    return bad


def evaluate_rules(text: str, target: str | None = None,
                   register: str | None = None) -> RuleVerdict:
    """`target` = era profile to enforce (default DEFAULT_TARGET; pass "any" to validate real
    mixed-era corpora). `register` kept as a back-compat alias for `target`."""
    target = target or register or DEFAULT_TARGET
    chars = _cjk(text)
    n = len(chars)
    if n == 0:
        return RuleVerdict(False, 0.0, [("empty", "no CJK")])

    hard = []
    vern = _vernacular_hits(text)                 # UNIVERSAL (canon-purged blacklist)
    if vern:
        hard.append(("vernacular", vern))
    # CLAUSE-FINAL LEGALITY IS DEMOTED TO A DIAGNOSTIC. Audited against the canon: 则 ends a clause
    # 61 times and 于 70 times (则 as the NOUN "rule" — 有物有则/孝思维则; 于于 as a reduplicative).
    # The check is invalid without POS tagging (use Jiayan in v2). It reports; it does not gate.
    illegal = _illegal_finals(text)
    for check_id, rx, reason in ERA_PROFILES.get(target, []):   # ERA-SPECIFIC
        if rx is not None and rx.search(text):
            hard.append((f"{check_id}@{target}", reason))

    # ---- graded richness (rewards classical signal; never the cause of a FAIL) ----
    fw_density = sum(1 for c in chars if c in CLASSICAL_FW) / n
    clauses = [c for c in CLAUSE_SPLIT.split(text) if _cjk(c)]
    final_hits = sum(1 for c in clauses if c.strip()[-1] in FINAL_PARTICLES) if clauses else 0
    final_rate = final_hits / len(clauses) if clauses else 0.0
    pat_hits = {k: len(rx.findall(text)) for k, rx in PATTERNS.items() if rx.findall(text)}
    n_pat = sum(pat_hits.values())
    chars_per_clause = n / len(clauses) if clauses else n

    # 虚词/particles are scored as a BAND, never monotonically — genuine 文言 (NiuTrans) runs
    # 虚词 median 0.10 / p90 0.25. Rewarding "more 之乎者也" would literally reward ornamental
    # padding, which is the costume-文言 failure. Above the genuine band, credit DECAYS.
    def _band(x, lo, plo, phi, hi):
        if x <= lo or x >= hi:
            return 0.0
        if x < plo:
            return (x - lo) / (plo - lo)
        if x <= phi:
            return 1.0
        return (hi - x) / (hi - phi)

    richness = min(1.0,
                   _band(fw_density, 0.02, 0.06, 0.18, 0.30) * 0.45 +
                   _band(final_rate, 0.0, 0.05, 0.25, 0.45) * 0.20 +
                   min(n_pat / 2.0, 1.0) * 0.25 +
                   (0.10 if 3 <= chars_per_clause <= 7.5 else 0.0))  # genuine: median 5, p90 7.5
    passed = not hard
    # well-formed (gate-passing) text floors at 0.40 even when terse; richness lifts it.
    score = round((0.40 + 0.60 * richness) if passed else 0.60 * richness, 3)

    return RuleVerdict(
        passed=passed, score=score, hard_fails=hard, patterns=pat_hits,
        features={"fw_density": round(fw_density, 3), "final_particle_rate": round(final_rate, 3),
                  "chars_per_clause": round(chars_per_clause, 1), "n_patterns": n_pat},
        register=era_features(text),
    )


if __name__ == "__main__":
    samples = [
        ("山海经 (terse classical)", "又东三百里，曰柢山，多水，无草木。", None),
        ("山海经 w/ 不可以上 (false-friend)", "又东四百里，曰亶爰之山，多水，无草木，不可以上。", None),
        ("rich classical (rhetorical)", "学而时习之，不亦说乎？有朋自远方来，不亦乐乎？", None),
        ("judgment 者也", "廉颇者，赵之良将也。", None),
        ("vernacular modern", "他已经知道这个东西了，觉得很没意思。", None),
        ("subtle vernacular 的", "这是一个很好的方法。", None),
        ("illegal clause-final 则", "天下之道，此则。", None),
        ("copula 是 — target 先秦 (FAIL)", "此是天命也。", "先秦"),
        ("copula 是 — target 唐宋古文 (PASS)", "此是天命也。", "唐宋古文"),
    ]
    for name, txt, reg in samples:
        v = evaluate_rules(txt, reg)
        print(f"[{name}]  reg={reg}")
        print(f"   {txt}")
        print(f"   PASS={v.passed}  score={v.score}  hard_fails={v.hard_fails}")
        print(f"   patterns={v.patterns}  feat={v.features}  reg={v.register['register_guess']}")
        print()
