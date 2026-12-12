"""
wenyan_quality.evaluator — the unified 3-LAYER evaluation system for 文言文.

ONE core, TWO consumers: it gates the TRAINING MATERIALS (the corpus we generate/keep for
training Model A and, later, Model B) AND it powers the evaluation HARNESS (evaluate_model.py).

The three layers (the project's A / S / G, now each backed by the right mechanism):

  A  CORRECTNESS / MEANING  ── HARD.  Two parts:
       A1 term fidelity  — protected modern/technical/English terms preserved verbatim (rules).
       A2 semantic adequacy — the translation preserves the SOURCE's meaning. This is the ONE
          thing grammar rules CANNOT verify; it needs the source + cross-text comparison, so it
          is supplied by a METRIC (reference chrF/BLEU/BERTScore vs gold, or back-translation +
          embedding), never by the authenticity rules. adequacy=None ⇒ "unverified" (OK for gold
          parallel data whose meaning is human-guaranteed; REQUIRED for synthetic/generated text).

  S  AUTHENTICITY / GRAMMAR  ── HARD gate + graded score.  The documented-grammar RULE ENGINE
       (rules.py): vernacular/anachronism vetoes, illegal clause-final, register violations →
       pass/fail; classical 虚词/patterns/particles/diction → graded richness (never fails terse
       classical, per the 山海经 lesson).  ← "the grammar simplifies how THIS check works."

  G  GENERALITY / REGISTER  ── TAG ONLY.  generality tag + inferred era/register. Never gates.

accept = A_ok AND S.passed (AND optional authenticity-score floor for synthetic text).
Grammar alone is NOT sufficient — a flawless-but-wrong translation passes S and must be caught by A.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from scorer import correctness, generality_tag, ADEQUACY_FLOOR
from rules import evaluate_rules
from density import evaluate_density, density_feedback


@dataclass
class Verdict:
    accept: bool
    source: str
    translation: str
    A: dict                 # correctness/meaning  {passed, term_fidelity, adequacy, adequacy_measured, ...}
    S: dict                 # authenticity/grammar {passed, score, hard_fails, patterns, features, register}
    G: dict                 # generality/register tag
    feedback: list = field(default_factory=list)

    @property
    def adequacy_verified(self) -> bool:
        return self.A.get("adequacy_measured", False)


def _s_dict(rv) -> dict:
    return {"passed": rv.passed, "score": rv.score, "hard_fails": rv.hard_fails,
            "patterns": rv.patterns, "features": rv.features, "register": rv.register}


def build_feedback(A: dict, S: dict) -> list[str]:
    """Actionable notes for regeneration (used by the generation loop)."""
    fb = []
    tf = A["term_fidelity"]
    if tf["missing"]:
        fb.append("PRESERVE these terms verbatim (do NOT coin a classical word or drop them): "
                  + ", ".join(tf["missing"]) + ".")
    if A.get("adequacy_measured") and not A.get("adequacy_ok"):
        fb.append(f"Meaning drifted (adequacy {A['adequacy']:.2f} < {ADEQUACY_FLOOR}); re-render "
                  "so a back-translation recovers the source.")
    for check_id, detail in S.get("hard_fails", []):
        if check_id == "vernacular":
            fb.append(f"Remove modern-vernacular markers: {detail}. Use classical equivalents "
                      "(的→之, 了→矣, 这个→此, 什么→何, 已经→已/既).")
        elif check_id == "illegal_clause_final":
            fb.append(f"A clause may not end on {detail} (structural/prep word) — restructure.")
        elif check_id == "copula_是_in_先秦":
            fb.append("先秦 register: use the 者…也 judgment frame, not the copula 是.")
        else:
            fb.append(f"Grammar issue: {check_id} {detail}.")
    return fb


def evaluate(source: str, translation: str, glossary: dict | None = None,
             adequacy: float | None = None, target_era: str | None = None,
             min_authenticity: float | None = None, register: str | None = None,
             # accepted-and-ignored for back-compat with older callers:
             naturalness: float | None = None, ner=None) -> Verdict:
    """The 3-layer verdict. `adequacy` (0..1) comes from a SEPARATE metric (never the generator).
    `target_era` = the era profile the S gate enforces on the OUTPUT (default DEFAULT_TARGET; pass
    "any" to validate real mixed-era corpora). `min_authenticity` optionally imposes a richness
    floor on S.score (use for SYNTHETIC/generated text; leave None for real corpora)."""
    A = correctness(source, translation, glossary, adequacy, ner)
    # correctness() requires adequacy measured to pass; relax for the "unverified gold" case so
    # the SAME gate serves real parallel data (adequacy trusted) and synthetic (adequacy required).
    A_ok = A["term_fidelity"]["passed"] and (adequacy is None or A["adequacy_ok"])
    rv = evaluate_rules(translation, target=target_era or register)
    S = _s_dict(rv)
    G = generality_tag(translation)
    G["register"] = rv.register

    # D — DENSITY: does it ACT like 文言 (compress), or merely SOUND like it? Ceiling-gated;
    # the floor is left to recoverability (never penalize terseness).
    D = evaluate_density(source, translation)
    S["density"] = D

    s_ok = rv.passed and (min_authenticity is None or rv.score >= min_authenticity)
    accept = A_ok and s_ok and D["passed"]
    fb = [] if accept else build_feedback(A, S) + density_feedback(D, source)
    if min_authenticity is not None and rv.passed and rv.score < min_authenticity:
        fb.append(f"Authenticity thin (S={rv.score} < {min_authenticity}): use more classical "
                  "diction/particles and canonical constructions (…者…也, 為…所…, 未/弗/莫).")
    return Verdict(accept, source, translation, A, S, G, fb)


def accept_material(source: str, wenyan: str, glossary: dict | None = None,
                    adequacy: float | None = None, target_era: str | None = None,
                    min_authenticity: float | None = None) -> Verdict:
    """Gate a single training-material pair through all three layers. Alias of evaluate() with a
    name that reads at the call site in the data pipeline."""
    return evaluate(source, wenyan, glossary, adequacy, target_era, min_authenticity)


if __name__ == "__main__":
    cases = [
        ("meaning OK + authentic (ACCEPT)", "人工智能正在改变世界。",
         "人工智能方易天下。", {"人工智能": "人工智能"}, 0.9),
        ("authentic but WRONG meaning (S ok, A fails)", "他打开窗户看见下雪了。",
         "廉颇者，赵之良将也。", None, 0.20),          # perfect 文言 but unrelated → adequacy low
        ("right meaning but vernacular (A ok, S fails)", "天下大乱。",
         "这个天下已经乱了。", None, 0.9),
        ("term dropped (A fails)", "algorithm 能学习。",
         "其术能自学也。", {"algorithm": "algorithm"}, 0.9),   # dropped 'algorithm'
    ]
    for name, src, wy, gl, adeq in cases:
        v = evaluate(src, wy, gl, adequacy=adeq)
        print(f"[{name}]")
        print(f"   src={src}\n   wy ={wy}")
        print(f"   ACCEPT={v.accept}  A.ok={v.A['term_fidelity']['passed'] and (adeq is None or v.A['adequacy_ok'])} "
              f"(adeq={v.A['adequacy']}, missing={v.A['term_fidelity']['missing']})  "
              f"S.pass={v.S['passed']} S.score={v.S['score']}")
        if v.feedback:
            print("   feedback: " + " | ".join(v.feedback))
        print()
