"""
wenyan_quality.density — does the output ACT like 文言文, or merely SOUND like it?

The core value of 文言 is COMPRESSION CARRIED BY STRUCTURE. The ONE thing we gate on is therefore
COMPRESSION — nothing else survived validation.

GROUND TRUTH — genuine classical text (NiuTrans). Per-book, bits(文言)/bits(modern gloss), same
meaning (LOWER = denser):
    论语 0.479 · 庄子 0.516 · 尚书 0.529 · 孟子 0.529 · 左传 0.570 · 史记 0.589 · 汉书 0.640 · 资治通鉴 0.615
Two findings that set the design:
  1. Density PEAKS at the Warring-States classics (论语), NOT at the oldest layer. 尚书 (archaic
     商周) is LESS dense — its terseness is bought with obscurity, i.e. ellipsis into
     UNRECOVERABILITY, not efficiency. Going earlier (甲骨文/金文) collapses further: formulaic,
     domain-narrow, no general expository machinery, ~zero pretraining prior.
     ⇒ Target the 先秦 classics: CR_TARGET 0.55. (The 唐宋 古文运动 independently reached the same
       conclusion, going back to 先秦两汉 prose. The tradition already found the optimum.)
  2. 虚词 rate is NOT a bloat signal. 论语/庄子/孟子 have the HIGHEST 虚词 (0.23–0.27) AND the BEST
     density — function words in real 文言 do structural work. 汉书 has the LOWEST 虚词 (0.111) and
     is far LESS dense.

WHAT WE GOT WRONG (kept as a warning): an earlier version also gated on 虚词/之/也矣乎哉/repetition
— ceilings induced from OUR bad output and generalized into laws. Validated against the canon they
REJECTED 68% of 论语, 72% of 孟子, 72% of 庄子, 46% of 史记. The "repetition" rule punished
对仗/parallelism, a core classical device. Goodhart, exactly: optimize a proxy and you leave the
thing it proxied for.

  PRINCIPLE: THE CLASSICS ARE THE TEST SET FOR OUR METRICS.
  A metric that rejects 论语 is a broken metric — not broken 论语.

THE GATE (asymmetric, by design):
  • CEILING is HARD, on COMPRESSION ONLY (CR ≤ 0.88 = genuine p90). It rejects just 1.7–4.8% of the
    genuine classics — as a p90 gate should — while still catching costume-文言 (our worst output
    ran CR 1.17: LONGER than the source it "compressed"). Every other statistic is a DIAGNOSTIC.
  • There is NO FLOOR — terseness is never penalized; compression IS the value. The only limit on
    how far you may compress is RECOVERABILITY (recoverability.py): a blind reader must still
    recover the meaning. Compression ↔ recoverability is the true frontier of 文言.

NOTE ON SCOPE: none of this proves a denser language makes a BETTER LLM. No such metric is known
to exist. These gates are QUALITY CONTROL (is this authentic, faithful, non-costume 文言?) — not
evidence that 文言 is a good substrate. That premise needs an end-to-end empirical ablation.

LEXICON IS NOT CONSTRAINED: a 文言 writer meeting a new thing simply borrows the word (佛, 菩薩,
葡萄 all entered classical as loanwords). New vocabulary in old grammar is the goal — only the
STRUCTURE and DENSITY must be classical.
"""
from __future__ import annotations

import re

from rules import CLASSICAL_FW, FINAL_PARTICLES

CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")

# Empirical p90 ceilings from genuine 文言 (NiuTrans) — not guesses.
CR_TARGET, CR_MEDIAN, CR_CEILING = 0.55, 0.65, 0.88   # target = 先秦 classics (论语 0.52); ceiling = global p90
FW_MEDIAN, FW_CEILING = 0.100, 0.250        # 虚词 density
ZHI_CEILING = 0.081                          # 之
PARTICLE_CEILING = 0.067                     # 也矣乎哉
REPEAT_CEILING = 0.167
CPC_CEILING = 7.5                            # chars per clause
MIN_CHARS_FOR_RATES = 10                     # rate checks are noise on very short text


def _chars(text: str) -> list[str]:
    return [c for c in text if CJK.match(c)]


def _weight(text: str) -> int:
    """Chars that carry load: CJK + each ASCII/number run counted once (protected loanwords/math)."""
    return len(_chars(text)) + len(re.findall(r"[A-Za-z0-9]+", text))


def compression_ratio(source: str, wenyan: str) -> float:
    s = _weight(source)
    return round(_weight(wenyan) / s, 3) if s else 0.0


def profile(text: str) -> dict:
    c = _chars(text)
    n = len(c)
    if n == 0:
        return {"n": 0, "fw": 0.0, "zhi": 0.0, "particle": 0.0, "repetition": 0.0, "cpc": 0.0}
    clauses = [q for q in re.split(r"[，。；：！？、]", text) if _chars(q)]
    return {
        "n": n,
        "fw": round(sum(1 for x in c if x in CLASSICAL_FW) / n, 3),
        "zhi": round(text.count("之") / n, 3),
        "particle": round(sum(1 for x in c if x in FINAL_PARTICLES) / n, 3),
        "repetition": round(1 - len(set(c)) / n, 3),
        "cpc": round(n / len(clauses), 2) if clauses else float(n),
    }


def evaluate_density(source: str, wenyan: str) -> dict:
    """Ceiling-gated on compression AND on every bloat statistic. No floor (see recoverability)."""
    cr = compression_ratio(source, wenyan)
    p = profile(wenyan)

    # ---------------------------------------------------------------- THE ONLY HARD GATE
    # VALIDATED AGAINST THE CLASSICS. Earlier versions also gated on 虚词/之/也矣乎哉/repetition
    # — those rules REJECTED 68% of 论语, 72% of 孟子, 72% of 庄子, 46% of 史记. They were induced
    # from OUR bad output and generalized into laws the canon violates:
    #   · 论语/庄子/孟子 have the HIGHEST 虚词 (0.23–0.27) AND the BEST density — function words in
    #     real 文言 do structural work; 汉书 has the LOWEST 虚词 (0.111) and is far LESS dense.
    #   · "repetition" punished 对仗/parallelism — a core classical rhetorical device.
    # Bloat is FAILING TO COMPRESS, full stop. The CR ceiling rejects only ~2–5% of the genuine
    # classics (as a p90 gate should). Everything else is a diagnostic, never a gate.
    #   PRINCIPLE: the classics are the test set for our metrics. A metric that rejects 论语 is
    #   a broken metric, not broken 论语.
    bloat = []
    # CR is a Chinese→Chinese compression measure (both sides char-counted). For an ENGLISH source
    # the ratio is not comparable — English is word-counted, 文言 char-counted — so the ceiling does
    # not apply. Classical-ness of the OUTPUT is still enforced by the rule engine + arbiter.
    if any("一" <= c <= "鿿" for c in source) and cr > CR_CEILING:   # Chinese source only
        bloat.append(("not_compressed", cr, CR_CEILING))

    # ---------------------------------------------------------------- diagnostics (reported only)
    diagnostics = {}
    if p["n"] >= MIN_CHARS_FOR_RATES:
        diagnostics = {
            "fw_vs_classics": round(p["fw"] / 0.23, 2),      # 论语 ≈ 0.23 — >1 is not automatically bad
            "zhi": p["zhi"], "particle": p["particle"],
            "repetition": p["repetition"], "long_clauses": p["cpc"] > CPC_CEILING,
        }
    long_clauses = p["cpc"] > CPC_CEILING
    return {
        "compression_ratio": cr, "profile": p, "bloat": bloat,
        "diagnostics": diagnostics,            # reported, NEVER gated
        "passed": not bloat,
        "too_verbose": cr > CR_CEILING,
        "long_clauses": long_clauses,
        "target": {"CR": CR_TARGET, "ceiling": CR_CEILING},
    }


_WHY = {  # only "not_compressed" can gate; the rest are diagnostics
    "not_compressed": "your 文言 is {v:.2f}× the source's length (genuine 文言 ≈ 0.65×)",
    "虚词_bloat": "function-word density {v:.3f} vs genuine ≤{c:.3f} — too many 之/而/以/者/也 doing no work",
    "之_padding": "之 rate {v:.3f} vs genuine ≤{c:.3f} — genuine 文言 uses 之 sparingly",
    "也矣乎哉_ornament": "final particles {v:.3f} vs genuine ≤{c:.3f} — used as ornament, not grammar",
    "repetition": "repeated characters {v:.3f} vs genuine ≤{c:.3f} — say it once",
    "clauses_too_long": "{v:.1f} chars/clause vs genuine ≤{c:.1f} — break or cut",
}


def density_feedback(d: dict, source: str = "") -> list[str]:
    if not d["bloat"]:
        return []
    issues = "；".join(_WHY[k].format(v=v, c=c) for k, v, c in d["bloat"])
    # NB: do NOT tell the model to cut 虚词. Measured against the canon, our output already runs
    # 虚词 0.205 / 之 0.033 vs 论语-庄子-史记's 0.267 / 0.068 — we use FEWER than the real thing.
    # The failure mode is length, not function words. Compress by the canon's means, not by
    # stripping the grammar out.
    return ["NOT COMPRESSED — " + issues + "。"
            "Rewrite shorter, the way the classics do it: monosyllabic verbs (削 not 削弱, 附 not 依附), "
            "elide subjects/objects recoverable from context, drop copulas and quantifiers, use parallel "
            "clauses, and cut elaboration the source never stated. Keep 虚词 at the canon's own rate "
            "(~25%) — they do structural work; do not strip them. "
            "Terseness is never penalized — only losing the meaning is."]


if __name__ == "__main__":
    cases = [
        ("互联网把世界各地的人紧密地连接在一起。", "互联网者，联天下之人为一，使各方之众相亲相接也。"),  # costume
        ("互联网把世界各地的人紧密地连接在一起。", "互联网连四海之人，密若一体。"),                    # good
        ("长期缺乏睡眠会削弱人的记忆力与判断力。", "久寡寐则损人之记与断。"),                          # good
        ("教育是缩小贫富差距、促进社会流动的重要途径。", "教者，所以弭贫富之差、通民之升降者也。"),      # 虚词-heavy
    ]
    for src, wy in cases:
        d = evaluate_density(src, wy)
        print(("✅ ACTS LIKE 文言" if d["passed"] else "❌ BLOAT") +
              f"  CR={d['compression_ratio']:.2f}  虚词={d['profile']['fw']:.3f}  之={d['profile']['zhi']:.3f}")
        print(f"    {wy}")
        if d["bloat"]:
            print(f"    flags: {[b[0] for b in d['bloat']]}")
        print()
