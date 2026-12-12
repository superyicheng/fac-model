"""
wenyan_quality.arbiter — the canon-only checkpoint, frozen, used as the REALNESS gate.

WHY THIS EXISTS (the argument, because it drives the whole architecture):

  We spent a long time hand-writing rules for 文言文. The canon rejected them, every time:
      虚词 ≤ 0.25            → rejected 68% of 论语
      "minimize 之"          → drove our output BELOW the canon (0.033 vs its own 0.068)
      repetition penalty     → punished 对仗/parallelism
      则/于 can't end a clause → the canon does it 61× / 70×
      东西/因为 = vernacular   → the canon writes 东+西, 因+为
  If 文言 could be captured by hand-written rules, we would not need to train a model at all.
  It cannot. So the gate must be LEARNED FROM THE CANON, not authored.

  But the gate cannot be the finished Model A, and cannot be the teacher (Claude):
    · Model A is trained ON the synthetic data — it has absorbed the teacher's biases, and a
      model cannot detect its own systematic errors; it assigns them high probability by
      construction. Asking it "is this real 文言?" is circular.
    · Claude is the teacher. Claude judging Claude is self-preference bias (Panickssery,
      NeurIPS 2024). Worse: an imitator's TASTE is corrupted exactly where its OUTPUT is —
      in this project Claude padded with 者…也 and could not notice; only measurement against
      the canon caught it.

  ⇒ The arbiter is MODEL A, STAGE 1, FROZEN: trained on 957,864 pairs of genuine 文言 and
    not one generated token. Its purity is the whole point. It stays a clean judge forever —
    including later, when it gates Model A's OWN output for Model B's corpus.

THE ONE LICENSED EXCEPTION — modern loanwords.
  The canon has never seen 人工智能/算法/oxide, so it would assign them enormous surprisal and
  punish exactly the thing we WANT (a 文言 writer meeting a new thing borrows the word — 佛,
  菩薩, 葡萄 all entered classical as loanwords). So protected terms are EXCLUDED from the
  score: we grade the classical STRUCTURE, never the modern vocabulary.

Score = mean per-token NLL of the candidate 文言 given the source, under the frozen canon model,
        with protected-term tokens masked out.
Calibration: score the CANON itself to get the reference distribution; anything far above the
        canon's own NLL band is not 文言 the way the canon writes it.
"""
from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "finetune"))

from scorer import extract_protected_terms  # noqa: E402

try:
    from prepare_data import instr_forward
except Exception:  # pragma: no cover
    def instr_forward(modern, register):
        return "将下列现代汉语翻译成文言文，须合乎古文语法，用词典雅、简练。"


class Arbiter:
    """Frozen canon-only model. Lower score = more like what the canon would have written."""

    def __init__(self, model_path: str, device: str | None = None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16,
            device_map=device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.eval()
        self.ceiling = None        # set by calibrate(): the canon's own NLL p90 = the gate

    # ---------------------------------------------------------------- protected-term masking
    def _protected_char_spans(self, source: str, wenyan: str, glossary: dict | None):
        """Character spans in `wenyan` occupied by protected/modern terms — excluded from scoring."""
        terms = extract_protected_terms(source, glossary or {})
        spans = []
        for t in terms:
            for m in re.finditer(re.escape(t), wenyan):
                spans.append((m.start(), m.end()))
        return spans

    def score(self, source: str, wenyan: str, glossary: dict | None = None,
              register: str | None = None) -> dict:
        """Mean NLL per token of `wenyan` given `source`, EXCLUDING protected-term tokens."""
        torch = self.torch
        prompt = instr_forward(source, register) + "\n\n" + source + "\n"
        p_ids = self.tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids
        enc = self.tok(wenyan, return_tensors="pt", add_special_tokens=False,
                       return_offsets_mapping=True)
        w_ids, offsets = enc.input_ids, enc.offset_mapping[0].tolist()

        ids = torch.cat([p_ids, w_ids], dim=1).to(self.model.device)
        with torch.no_grad():
            logits = self.model(ids).logits
        # predict token t from position t-1
        logprobs = torch.log_softmax(logits[0, :-1].float(), dim=-1)
        target = ids[0, 1:]
        nll_all = -logprobs.gather(1, target.unsqueeze(1)).squeeze(1)

        start = p_ids.shape[1] - 1                      # first predicted 文言 token
        nll_w = nll_all[start:]

        protected = self._protected_char_spans(source, wenyan, glossary)

        def is_protected(i):
            a, b = offsets[i]
            return any(not (b <= s or a >= e) for s, e in protected)

        keep = [i for i in range(len(offsets)) if not is_protected(i)]
        keep = [i for i in keep if i < len(nll_w)]
        if not keep:
            return {"nll": float("nan"), "n_scored": 0, "n_masked": len(offsets)}
        vals = nll_w[keep]
        return {
            "nll": float(vals.mean()),                  # LOWER = more canon-like
            "n_scored": len(keep),
            "n_masked": len(offsets) - len(keep),       # protected/loanword tokens excluded
        }

    def passes(self, source: str, wenyan: str, glossary: dict | None = None,
               register: str | None = None) -> bool:
        """True if `wenyan` scores within the canon's own NLL band — i.e. reads as genuine 文言 to a
        model that has seen ONLY the classics. Requires calibrate() first. Loanwords are masked out."""
        if self.ceiling is None:
            raise RuntimeError("Arbiter not calibrated — call calibrate(canon_pairs) first.")
        s = self.score(source, wenyan, glossary, register)
        return s["n_scored"] > 0 and s["nll"] <= self.ceiling

    # ---------------------------------------------------------------- calibration on the canon
    def calibrate(self, canon_pairs, glossary=None, limit: int = 400) -> dict:
        """Score the CANON ITSELF: its own NLL band is the reference. Anything far above it is
        not 文言 the way the canon writes it. (Never gate on a threshold we didn't measure.)"""
        import statistics as st
        vals = []
        for src_modern, real_wenyan in canon_pairs[:limit]:
            s = self.score(src_modern, real_wenyan, glossary)
            if s["n_scored"]:
                vals.append(s["nll"])
        vals.sort()
        n = len(vals)
        self.ceiling = vals[9 * n // 10]                # p90 of the canon = the gate; passes() uses it
        return {
            "n": n, "median": st.median(vals), "mean": st.mean(vals),
            "p10": vals[n // 10], "p90": vals[9 * n // 10],
            "gate_ceiling": self.ceiling,
        }


def load_canon_pairs(niutrans_jsonl: str, limit: int = 2000):
    """(modern_gloss, real_classical) straight from the canon — the calibration set."""
    out = []
    with open(niutrans_jsonl, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if len(r.get("classical", "")) >= 10 and len(r.get("modern", "")) >= 12:
                out.append((r["modern"], r["classical"]))
            if len(out) >= limit:
                break
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Calibrate the arbiter on the canon, then score inputs.")
    ap.add_argument("--model", required=True, help="merged Stage-1 canon checkpoint")
    ap.add_argument("--niutrans", default=os.path.join(HERE, "..", "finetune", "niutrans.jsonl"))
    ap.add_argument("--pred", help="JSONL {source, wenyan} to score against the canon's band")
    args = ap.parse_args()

    arb = Arbiter(args.model)
    cal = arb.calibrate(load_canon_pairs(args.niutrans))
    print(f"CANON reference band (n={cal['n']}): median NLL {cal['median']:.3f}  "
          f"p10 {cal['p10']:.3f}  p90 {cal['p90']:.3f}")
    print(f"  ⇒ gate ceiling = canon p90 = {cal['gate_ceiling']:.3f}\n")

    if args.pred:
        rows = [json.loads(l) for l in open(args.pred, encoding="utf-8") if l.strip()]
        bad = 0
        for r in rows:
            s = arb.score(r["source"], r["wenyan"], r.get("glossary"))
            ok = s["nll"] <= cal["gate_ceiling"]
            bad += (not ok)
            print(f"  {'PASS' if ok else 'FAIL'}  nll={s['nll']:.3f} "
                  f"(masked {s['n_masked']} loanword tokens)  {r['wenyan'][:40]}")
        print(f"\n{len(rows)-bad}/{len(rows)} inside the canon's own band")
