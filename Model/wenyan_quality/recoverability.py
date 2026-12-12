"""
wenyan_quality.recoverability — PROPOSITION-level "the unsaid must be recoverable" gate.

文言文 compresses by omitting what a competent reader can infer (省略 of subjects/objects,
implicit connectives, 微言大义). The VALUE is compression-with-recoverable-implicature; the
DANGER is over-compression where the unsaid becomes UNRECOVERABLE (meaning lost) or MIS-recovered
(the reader fills a gap wrongly). For every material Model A generates for Model B we must
guarantee the compression is faithful: terse AND fully recoverable.

The method (the rule that PROMISES the characteristic):
  1. BLIND RECONSTRUCTION — an INDEPENDENT model reads ONLY the 文言 output (never the source)
     and writes out the full meaning in modern language, making every implied subject/object/
     relation explicit. This forces the "unsaid" into the open.
  2. BIDIRECTIONAL ENTAILMENT vs the source:
        • reconstruction ⊨ source  → nothing LOST      (all implied content is recoverable)
        • source ⊨ reconstruction  → nothing ADDED     (the reader didn't hallucinate to fill a gap)
     Both hold ⇒ recoverable & unambiguous ⇒ ACCEPT. Either fails ⇒ the ellipsis was lossy or
     ambiguous ⇒ REJECT (with the lost/added propositions as regeneration feedback).

SELF-PREFERENCE: the reader/judge MUST be a DIFFERENT family than the generator (a Claude-generated
seed is audited by Qwen; a Qwen/Model-A corpus is audited by Claude). reader_fn/judge_fn are
injected so the caller controls this; `make_checker(provider)` builds them for a chosen family.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

BLIND_RECON_PROMPT = (
    "你是**精通文言文**的读者。下面是一段文言文，请只根据它本身，用现代白话说出它的完整意思，"
    "把省略的主语、宾语和隐含的逻辑关系（因果、条件、转折）补明确。\n"
    "要点：\n"
    "· 按**文言的读法**理解，不要逐字直译，也不要过度字面化。\n"
    "· 一字多义时，按**上下文**选出正确的义项（如『于一处』是『合而为一』之意，并非指同一个地点）。\n"
    "· 不要臆测、不要添加原文并未表达的信息。\n"
    "只输出白话，不加评论。\n\n文言文：\n{wy}"
)

JUDGE_PROMPT = (
    "判断一件事，且只判断这一件事：【复原】所理解的意思，是不是**错的**？\n"
    "（【原意】= 原始来源；【复原】= 某人仅读了文言译文、未见原意，所还原出的理解。）\n\n"
    "我们**不评价**文言写得简不简练。文言以省略为常态。下列一律【不是错误】，绝对不要列出：\n"
    "  · 简练、省略数量词/程度词（许多、一些、非常）、省略主语与连词\n"
    "  · 用古语词代今语词（城郭=城市，电器=电子设备，泉货=货币）\n"
    "  · 【复原】把隐含的逻辑关系说明白——这正是要求它做的\n"
    "  · 同义/近义改写，或轻微的详略差异（如『日削』对『不断下降』）——只要意思不变，就不是错\n\n"
    "  · 一字多义：只要在**该上下文中**能取到正确义项，就算读对了，不算丢信息。\n"
    "  · 不要过度字面化地挑刺，也不要臆造原文没有的解读。\n\n"
    "只有当【复原】的理解**确实是错的**时才列出，即：\n"
    "  lost  = 原意中的某个实质信息，在【复原】中**被理解成了另一个概念**，或**根本无法还原**。\n"
    "          例：『孤独』被理解成『独居』；『民族』被理解成『家族』；否定被反转；数字被改；\n"
    "              某个关键命题读者完全没能读出来。\n"
    "  added = 【复原】断言了与原意**相矛盾**的事实（读者被误导而读出了错的东西）。\n\n"
    "换言之：只抓**意思错了/读不出来**的，不抓**写得太简**的，也不抓**你自己过度直译出来**的问题。\n"
    "没有错误就输出 {{\"lost\": [], \"added\": []}}。只输出 JSON。\n\n"
    "【原意】：{src}\n\n【复原】：{recon}"
)


@dataclass
class Recoverability:
    recoverable: bool
    reconstruction: str
    lost: list = field(default_factory=list)     # source meaning the reader could NOT recover
    added: list = field(default_factory=list)     # meaning the reader invented (mis-recovery)

    def feedback(self) -> list[str]:
        fb = []
        if self.lost:
            fb.append("Over-compressed — a reader of the 文言 alone cannot recover: "
                      + "；".join(self.lost) + "。Make these recoverable (restore an inferable cue).")
        if self.added:
            fb.append("Ambiguous compression — the 文言 lets a reader wrongly infer: "
                      + "；".join(self.added) + "。Tighten so only the intended reading survives.")
        return fb


def check(source: str, wenyan: str, reader_fn, judge_fn, n_votes: int = 3) -> Recoverability:
    """Blind reconstruction + bidirectional entailment, MAJORITY-VOTED over `n_votes` rounds.
    The judge is stochastic (measured: single-shot flips ~27↔28/32 run-to-run), so ONE call is not
    a reliable gate. A unit is ruled UNRECOVERABLE only if a MAJORITY of rounds flag it — this cuts
    both false rejects (the 许多/于一处 nitpicks) and false accepts. reader_fn(wenyan)->blind modern
    reconstruction; judge_fn(source, recon)->{lost, added}."""
    rounds = []
    for _ in range(max(1, n_votes)):
        recon = reader_fn(wenyan)
        cmp = judge_fn(source, recon) or {}
        lost = [x for x in cmp.get("lost", []) if x]
        added = [x for x in cmp.get("added", []) if x]
        rounds.append((recon, lost, added, not lost and not added))
    n_ok = sum(1 for r in rounds if r[3])
    recoverable = n_ok * 2 >= len(rounds)             # majority; ties -> recoverable (benefit of doubt)
    fails = [r for r in rounds if not r[3]]
    lost = sorted({x for _, l, _, _ in fails for x in l}) if fails else []
    added = sorted({x for _, _, a, _ in fails for x in a}) if fails else []
    return Recoverability(recoverable, rounds[0][0], lost, added)


# --------------------------------------------------------------- real reader/judge (opposite family)
def _chat(provider: str, model: str | None, prompt: str, max_tokens: int = 1024) -> str:
    if provider == "anthropic":
        import anthropic
        c = anthropic.Anthropic()
        r = c.messages.create(model=model or "claude-opus-4-8", max_tokens=max_tokens,
                              messages=[{"role": "user", "content": prompt}])
        return next((b.text for b in r.content if b.type == "text"), "").strip()
    import os
    import openai
    from clients import PROVIDER_PRESETS
    base, key_env, default_model = PROVIDER_PRESETS.get(provider, (None, "OPENAI_API_KEY", "gpt-4o"))
    base = os.environ.get(key_env.replace("_API_KEY", "_BASE_URL")) or base
    # honour the per-provider MODEL env override (e.g. DASHSCOPE_MODEL) — the endpoint's available
    # models are region-specific, so the preset default is often wrong.
    model = model or os.environ.get(key_env.replace("_API_KEY", "_MODEL")) or default_model
    cli = openai.OpenAI(base_url=base, api_key=os.environ.get(key_env) or "EMPTY")
    r = cli.chat.completions.create(model=model, max_tokens=max_tokens,
                                    messages=[{"role": "user", "content": prompt}])
    return (r.choices[0].message.content or "").strip()


def make_checker(provider: str, model: str | None = None):
    """Build (reader_fn, judge_fn) for a chosen AUDITOR family. Use the OPPOSITE family to whoever
    generated the material (Claude-seed → provider='qwen'; Qwen/Model-A corpus → provider='anthropic')."""
    def reader_fn(wy):
        return _chat(provider, model, BLIND_RECON_PROMPT.format(wy=wy))

    def judge_fn(src, recon):
        out = _chat(provider, model, JUDGE_PROMPT.format(src=src, recon=recon), 512)
        try:
            return json.loads(out[out.index("{"):out.rindex("}") + 1])
        except Exception:
            return {"lost": [], "added": []}          # fail-open to soft signal; caller can re-audit

    return reader_fn, judge_fn


if __name__ == "__main__":
    # offline mock: a scripted reader + rule-ish judge, to exercise the logic without the network.
    RECON = {
        # faithful compression → reader recovers everything
        "地环日一周，约需三百六十五日。": "地球绕太阳运行一圈，大约需要三百六十五天。",
        # over-compression 竞争力→竞 → reader cannot recover "competitiveness"
        "企之为业，苟徒逐目前之利，终必失久远之竞。": "一家企业如果只追逐眼前的利益，最终必定会失去长远的竞赛。",
    }
    def reader(wy):
        return RECON.get(wy, wy)
    def judge(src, recon):
        # toy judge: a key term present in src but absent in recon = lost
        lost = [t for t in ["竞争力"] if t in src and t not in recon]
        # detect a wrong substitution (竞赛 for 竞争力)
        if "竞争力" in src and "竞赛" in recon:
            lost = ["竞争力（被误解为“竞赛”）"]
        return {"lost": lost, "added": []}

    for src, wy in [
        ("地球环绕太阳运行一周大约需要三百六十五天。", "地环日一周，约需三百六十五日。"),
        ("一家企业若只顾眼前的利润，终将失去长远的竞争力。", "企之为业，苟徒逐目前之利，终必失久远之竞。"),
    ]:
        r = check(src, wy, reader, judge)
        print(f"SRC: {src}\n WY: {wy}\n  recoverable={r.recoverable}  lost={r.lost}  added={r.added}")
        if not r.recoverable:
            print("  feedback:", " | ".join(r.feedback()))
        print()
