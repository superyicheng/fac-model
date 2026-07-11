"""
wenyan_quality.pipeline — generate high-quality 文言文 from ANY modern-language source.

Loop per unit of source text:

    ┌─ translate(source, glossary, feedback) ──► candidate 文言文
    │                                               │
    │        ┌──────────────────────────────────────┘
    │        ▼
    │   evaluate():  A (correctness, HARD) → S (structure, HIGH gate) → G (tag)
    │        │
    │   accept? ──yes──► emit to corpus  (pure 文言文 + protected loanwords, + G tag)
    │        │
    │        no ──► collect feedback ──► regenerate (up to max_attempts)
    └────────────────────────────────────────────────────────────────┘
    exhausted attempts ──► QUARANTINE for human review (never silently included)

The generator is pluggable (LLMClient). Wire a frontier model — research says
Qwen2.5-72B / Qwen-Max lead this direction; a Claude-tier model works too. The
scorer's A gate needs a SEPARATE back-translation model for adequacy (don't grade
a translation with the model that produced it).

Corpus policy: pure 文言文 + math. The only licensed non-文言 spans are protected
terms (English / technical / proper nouns) kept verbatim as loanwords.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from scorer import evaluate, extract_protected_terms, Verdict, S_THRESHOLD


# --------------------------------------------------------------------- client
class LLMClient(Protocol):
    def translate(self, source: str, glossary: dict[str, str], feedback: list[str]) -> str: ...
    def backtranslate(self, wenyan: str) -> str: ...
    def sem_sim(self, a: str, b: str) -> float: ...      # separate embedding/COMET model
    def naturalness(self, wenyan: str) -> float: ...     # classical-LM ppl or LLM-judge
    def ner(self, source: str) -> list[str]: ...         # optional; [] if none


# The generation prompt (the real deliverable for a production client).
PROMPT_TEMPLATE = """\
You translate modern text into authentic Classical Chinese (文言文). Rules:
1. Output ONLY 文言文 — classical grammar and diction. No modern Mandarin function
   words or syntax (的/了/吗/把/被/是…的/这个…), no vernacular compounds (海量→浩繁,
   数据→数, 突然→忽).
2. PRESERVE protected terms VERBATIM — do NOT invent a classical word for them and
   do NOT drop them. These have no classical equivalent:
{glossary_block}
   Keep English professional terms in English (e.g. "oxide"); keep named entities
   and numbers as given (or standard 音译/干支 for dates).
3. Prefer terse monosyllabic diction, classical particles (之其而以也矣焉乎哉),
   judgment (…者，…也) and negation (未/弗/莫/非) frames, and parallelism where apt.
4. Faithful meaning first: a back-translation must recover the source.
{feedback_block}
Source ({src_lang}):
{source}

文言文:"""


def render_prompt(source: str, glossary: dict[str, str], feedback: list[str],
                  src_lang: str = "modern Chinese") -> str:
    gb = "\n".join(f"     - {k} → keep as: {v}" for k, v in glossary.items()) or "     (none)"
    fbb = ("\nFix these problems from your previous attempt:\n"
           + "\n".join(f"     - {f}" for f in feedback) + "\n") if feedback else ""
    return PROMPT_TEMPLATE.format(glossary_block=gb, feedback_block=fbb,
                                  src_lang=src_lang, source=source)


# --------------------------------------------------------------------- results
@dataclass
class UnitResult:
    source: str
    accepted: str | None
    attempts: int
    tag: str | None
    verdict: Verdict
    history: list[Verdict] = field(default_factory=list)

    @property
    def quarantined(self) -> bool:
        return self.accepted is None


def generate_unit(source: str, client: LLMClient,
                  glossary: dict[str, str] | None = None,
                  max_attempts: int = 4) -> UnitResult:
    glossary = glossary or {}
    feedback: list[str] = []
    history: list[Verdict] = []
    v = None
    for attempt in range(1, max_attempts + 1):
        wy = client.translate(source, glossary, feedback)
        adequacy = client.sem_sim(source, client.backtranslate(wy))
        nat = client.naturalness(wy)
        v = evaluate(source, wy, glossary, adequacy=adequacy,
                     naturalness=nat, ner=client.ner)
        history.append(v)
        if v.accept:
            return UnitResult(source, wy, attempt, v.G["tag"], v, history)
        feedback = v.feedback
    return UnitResult(source, None, max_attempts, None, v, history)   # quarantined


_SPLIT = re.compile(r"(?<=[。！？!?])|\n+")


def process_source(text: str, client: LLMClient,
                   glossary: dict[str, str] | None = None,
                   src_lang: str = "modern Chinese",
                   max_attempts: int = 4) -> dict:
    """Turn a whole modern document into a vetted 文言文 corpus."""
    units = [u.strip() for u in _SPLIT.split(text) if u and u.strip()]
    results = [generate_unit(u, client, glossary, max_attempts) for u in units]
    corpus = [r for r in results if not r.quarantined]
    quarantine = [r for r in results if r.quarantined]
    return {
        "corpus": corpus,
        "quarantine": quarantine,
        "accept_rate": round(len(corpus) / len(results), 3) if results else 0.0,
        "text": "".join(r.accepted for r in corpus),
    }


# ============================================================ offline demo mock
class MockLLMClient:
    """Deterministic stand-in: attempt 1 is flawed (→ reject+feedback), attempt 2
    fixes it (→ accept). sem_sim/naturalness are scripted per candidate string so
    the end-to-end gate runs with no network. Replace with a real client (below)."""

    def __init__(self, script: dict[str, list[str]], meta: dict[str, tuple[float, float]],
                 back: dict[str, str]):
        self.script, self.meta, self.back = script, meta, back
        self._calls: dict[str, int] = {}

    def translate(self, source, glossary, feedback):
        i = self._calls.get(source, 0)
        cands = self.script[source]
        self._calls[source] = min(i + 1, len(cands) - 1)
        return cands[min(i, len(cands) - 1)]

    def backtranslate(self, wenyan):
        return self.back.get(wenyan, "")

    def sem_sim(self, a, b):                       # crude char-Jaccard stand-in for COMET
        A, B = set(a), set(b)
        return round(len(A & B) / len(A | B), 3) if A | B else 0.0

    def naturalness(self, wenyan):
        return self.meta.get(wenyan, (0.0, 0.5))[1]

    def ner(self, source):
        return []


def _demo():
    # Source 1 (Chinese): protected concept 人工智能 must be kept, not coined.
    s1 = "人工智能正在迅速改变世界，它能从海量数据中学习。"
    s1_bad = "智械之兴，倏忽易世，能括浩繁之数以自学。"          # coins 智械 → term fail
    s1_good = "人工智能方倏忽易世，能括浩繁之数以自学。"          # keeps 人工智能 → ok

    # Source 2 (English): professional term "oxide" must stay English.
    s2 = "The oxide layer protects the metal from rust."
    s2_bad = "酸金之层，护金免朽。"                              # mangles oxide → term fail
    s2_good = "其 oxide 之层，蔽金而免于锈。"                    # keeps "oxide" → ok

    script = {s1: [s1_bad, s1_good], s2: [s2_bad, s2_good]}
    # meta: candidate -> (adequacy_hint, naturalness). naturalness stands in for a
    # classical-LM / LLM-judge; the good ones clear the HIGH S gate, the bad ones don't.
    meta = {
        s1_bad: (0.6, 0.88), s1_good: (0.92, 0.90),
        s2_bad: (0.5, 0.7),  s2_good: (0.9, 0.94),
    }
    back = {                                        # mock back-translations (→ sem_sim)
        s1_bad: "某种智能机器迅速改变世界，能从大量数据中自学。",
        s1_good: "人工智能正在迅速改变世界，能从大量数据中自学。",
        s2_bad: "酸性金属的层保护金属不腐朽。",
        s2_good: "The oxide layer shields the metal from rust.",
    }
    client = MockLLMClient(script, meta, back)
    glossary = {"人工智能": "人工智能", "oxide": "oxide"}

    for src, lang in [(s1, "modern Chinese"), (s2, "English")]:
        print("=" * 80)
        print(f"SOURCE ({lang}): {src}")
        print(f"  protected terms: {extract_protected_terms(src, glossary)}")
        r = generate_unit(src, client, glossary)
        for k, v in enumerate(r.history, 1):
            status = "ACCEPT" if v.accept else "reject"
            print(f"  attempt {k}: [{status}] {v.translation}")
            if not v.accept:
                print(f"            A.passed={v.A['passed']} "
                      f"missing={v.A['term_fidelity']['missing']} "
                      f"adequacy={v.A['adequacy']} S={v.S['score']} veto={v.S['hard_veto']}")
                print(f"            → feedback: {' | '.join(v.feedback)}")
        if r.accepted:
            print(f"  ==> ACCEPTED after {r.attempts} attempt(s), G-tag=[{r.tag}]: {r.accepted}")
        else:
            print(f"  ==> QUARANTINED after {r.attempts} attempts (human review)")
        print()


if __name__ == "__main__":
    _demo()
