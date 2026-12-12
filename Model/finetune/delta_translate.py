#!/usr/bin/env python3
"""
delta_translate.py — book-level 文言 translation via DelTA (Wang et al., ICLR 2025).

WHY THIS ARCHITECTURE, AND WHY NOT ONE WE INVENTED.

Measured on 48 held-out sources, Model A #7c passes the mechanical fidelity gate on 83% of
SENTENCES but only 58% of DOCUMENTS (and 54% of English). The document failures are omissions and
dropped numbers/keywords — not bad 文言. So whole-document translation is the wrong unit for this
model, and no amount of extra training data fixes a unit problem.

DelTA measured the same trade-off directly (their Table 1, IWSLT2017 En=>Zh, GPT-3.5):

    window   LTCR-1 (consistency)   missing sentences
      1           75.09                    0
      5           80.49                    0
     10           79.65                    2
     30           83.08                    8
     50           86.94                   10

Larger windows raise consistency but the model starts SILENTLY DROPPING sentences. Their
resolution — which is what we implement — is to translate sentence-by-sentence (structurally
guaranteeing zero omissions and 1:1 source/target alignment) and recover the lost cross-document
consistency from an explicit multi-level memory instead of from context length.

THE FOUR MEMORY LEVELS (Algorithm 1 of the paper), most global to most local:

  R  Proper Noun Records   dict p -> T_1(p), the FIRST translation of each proper noun. On every
                           later sentence containing p, that first rendering is injected into the
                           prompt. This is the actual fix for the unity problem: consistency is
                           defined as agreement with the first appearance, not merely with itself.
  A  Bilingual Summary     (source-side, target-side) summaries carrying content, domain, style and
                           tone. Rewritten every m sentences by write-then-merge, so they stay
                           bounded instead of growing with the document.
  N  Long-Term Memory      last l sentence pairs; a retriever selects the n most RELEVANT to the
                           current sentence, used as few-shot exemplars.
  M  Short-Term Memory     last k sentence pairs (k << l), always included as immediate context.

WHAT WE ADD, AND WHY. DelTA has no mechanical verifier; we do. Every sentence is checked by
canon_eval.fidelity (numbers, acronym/code keywords, markdown structure) and retried on failure.
DelTA also assumes plain prose, whereas our sources are markdown with tables, code fences and
equations — so segmentation here is STRUCTURE-AWARE: fenced code, table rows, equations and
headings are atomic units that are never split and never re-styled. Both deviations are recorded
in DEVIATIONS below.

  python3 delta_translate.py --in book.md --out book.wy.md --backend modela
  python3 delta_translate.py --in book.md --out book.wy.md --backend echo   # offline plumbing test
"""
import argparse, importlib.util, json, os, re, sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
MARKER = "【译文】"

DEVIATIONS = [
    "structure-aware segmentation (markdown atoms) — DelTA assumes plain prose",
    "mechanical fidelity gate + retry per sentence — DelTA has no verifier",
    "proper-noun extraction is regex-first for acronyms/codes/numbers, which must survive "
    "VERBATIM and need no model call; the LLM extractor handles only names/terms",
]

# ---------------------------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------------------------
CJK_END = "。！？；"
FENCE = re.compile(r"^```")
TABLE = re.compile(r"^\s*\|")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
LISTITEM = re.compile(r"^\s*([-*+]|\d+\.|\[[ xX]\])\s")
EQ = re.compile(r"^\s*\$\$")
FRONT = re.compile(r"^---\s*$")


def segment(text):
    """Split into translation units. Atomic units (code, tables, equations) are never split and
    are passed through untranslated — translating a code fence is how scaffolding gets destroyed."""
    units, lines = [], text.split("\n")
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if FENCE.match(ln):                                   # fenced code -> atomic, verbatim
            j = i + 1
            while j < n and not FENCE.match(lines[j]):
                j += 1
            units.append({"kind": "atom", "text": "\n".join(lines[i:min(j + 1, n)])})
            i = j + 1
            continue
        if EQ.match(ln):                                      # display equation -> atomic
            j = i + 1
            while j < n and not EQ.match(lines[j]):
                j += 1
            units.append({"kind": "atom", "text": "\n".join(lines[i:min(j + 1, n)])})
            i = j + 1
            continue
        if FRONT.match(ln) and i == 0:                        # YAML front matter -> atomic
            j = i + 1
            while j < n and not FRONT.match(lines[j]):
                j += 1
            units.append({"kind": "atom", "text": "\n".join(lines[i:min(j + 1, n)])})
            i = j + 1
            continue
        if TABLE.match(ln):                                   # each table row its own unit
            units.append({"kind": "row", "text": ln})
            i += 1
            continue
        if not ln.strip():
            units.append({"kind": "blank", "text": ""})
            i += 1
            continue
        if HEADING.match(ln) or LISTITEM.match(ln):           # heading/list line: keep the marker
            units.append({"kind": "line", "text": ln})
            i += 1
            continue
        # ordinary prose: split into sentences. `nl` marks which unit ENDS the source line —
        # sentences that shared a line must be rejoined onto one line, or reassembly silently
        # reflows the document (the identity test caught this too).
        ss = split_sentences(ln)
        for j, s in enumerate(ss):
            units.append({"kind": "sent", "text": s, "nl": j == len(ss) - 1})
        i += 1
    return units


def reassemble(units):
    """Rebuild the document, honouring original line boundaries exactly."""
    out = []
    for u in units:
        out.append(u["out"])
        if u.get("nl", True):
            out.append("\n")
    s = "".join(out)
    return s[:-1] if s.endswith("\n") else s


# A Latin sentence ends at .!? ONLY when followed by whitespace and an opener. Requiring the
# lookahead is what stops "3.85%" and "i.e." being torn apart — an identity-translation test caught
# decimals being split into "3." + "85%", which would have silently destroyed exactly the numbers
# the fidelity gate exists to protect.
# ZERO-WIDTH split: match the POSITION after the terminator, before the space, so the whitespace
# is never consumed. A consuming split silently deleted the space between English sentences
# ("higher.Every") — invisible in 文言 output but corruption in the Latin passthrough.
LATIN_END = re.compile(r'(?<=[.!?])(?=\s+["“(\[A-Z])')


def split_sentences(line):
    """Split one LINE into sentences. Never splits inside a decimal, acronym or abbreviation."""
    out, buf = [], ""
    for ch in line:                                  # CJK terminators are unambiguous
        buf += ch
        if ch in CJK_END:
            out.append(buf); buf = ""
    if buf:
        out.append(buf)
    final = []
    for chunk in out:                                # then Latin sentences inside each chunk
        parts = LATIN_END.split(chunk)
        final.extend(p for p in parts if p)
    return [f for f in final if f] or [line]


# ---------------------------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------------------------
VERBATIM = re.compile(r"\b[A-Z]{2,}(?:[\-–][A-Z0-9]+)*\b|\b[A-Za-z]+\d[A-Za-z0-9\-]*\b")
NUM = re.compile(r"\d[\d,\.:%]*")


class ProperNounRecords:
    """R: p -> T_1(p). Consistency is defined against the FIRST rendering, per the paper — merely
    being self-consistent is not enough, the whole document must agree with its own opening."""

    def __init__(self):
        self.r = OrderedDict()

    def retrieve(self, src):
        """R-hat: only the records whose key actually occurs in this sentence."""
        return {p: t for p, t in self.r.items() if p and p in src}

    def extract(self, src, tgt, llm=None):
        """L_Extract. Regex first: acronyms/codes must survive verbatim, so their 'translation' is
        themselves and no model call is warranted. Then the LLM for real names, if provided."""
        for p in VERBATIM.findall(src):
            self.r.setdefault(p, p)
        if llm is not None:
            for p, t in llm.extract_terms(src, tgt, known=set(self.r)):
                if p and t and p not in self.r:
                    self.r[p] = t

    def as_prompt(self, hits):
        if not hits:
            return ""
        body = "、".join(f"{p}→{t}" for p, t in list(hits.items())[:20])
        return f"已定译名（必须沿用，不得改译）：{body}"


class BilingualSummary:
    """A_s / A_t, refreshed every m sentences by write-then-merge so they stay bounded."""

    def __init__(self, every=10):
        self.src, self.tgt, self.every = "", "", every

    def maybe_update(self, i, src_seg, tgt_seg, llm):
        if llm is None or self.every <= 0 or i == 0 or i % self.every:
            return
        self.src = llm.merge_summary(self.src, llm.write_summary(src_seg, side="source"), "source")
        self.tgt = llm.merge_summary(self.tgt, llm.write_summary(tgt_seg, side="target"), "target")

    def as_prompt(self):
        p = []
        if self.src: p.append(f"原文大意与文体：{self.src}")
        if self.tgt: p.append(f"译文大意与文体：{self.tgt}")
        return "\n".join(p)


class Memory:
    """N (long, retrieved by relevance) and M (short, always included)."""

    def __init__(self, l=200, k=3, n=2):
        self.pairs, self.l, self.k, self.n = [], l, k, n

    def add(self, s, t):
        self.pairs.append((s, t))
        self.pairs = self.pairs[-self.l:]

    def short(self):
        return self.pairs[-self.k:]

    def retrieve(self, src):
        """L_Retrieve. Character-overlap similarity rather than an LLM call — deterministic, free,
        and it does the same job of surfacing lexically related earlier sentences."""
        pool = self.pairs[:-self.k] if len(self.pairs) > self.k else []
        if not pool:
            return []
        q = set(src)
        scored = sorted(pool, key=lambda st: -len(q & set(st[0])) / (len(q | set(st[0])) or 1))
        return scored[:self.n]


# ---------------------------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------------------------
class EchoBackend:
    """Offline plumbing test: no GPU, no model. Verifies segmentation, memory flow, reassembly
    and the gate without spending pod time."""
    name = "echo"

    def translate(self, prompt, src):
        return src

    def extract_terms(self, src, tgt, known):
        return []

    def write_summary(self, seg, side):
        return ""

    def merge_summary(self, old, new, side):
        return old


class DriftBackend:
    """A deliberately INCONSISTENT translator, for testing the memory machinery in isolation.

    It renders each proper noun with a rotating variant — the exact failure DelTA exists to fix —
    UNLESS the prompt carries a 已定译名 constraint naming that term, in which case it complies.
    Running the pipeline with memory on vs off therefore measures whether our Proper Noun Records
    are actually reaching the prompt and being honoured, without confounding that question with
    how good any real model's 文言 is.
    """
    name = "drift"
    VARIANTS = {"康德": ["康德", "堪德", "康得"], "巴黎": ["巴黎", "巴里", "巴黎斯"],
                "牛顿": ["牛顿", "牛吞", "钮顿"], "伦敦": ["伦敦", "伦墩", "论敦"]}

    def __init__(self):
        self.seen = {}

    def translate(self, prompt, src):
        out = src
        fixed = set(re.findall(r"([^、：]+)→", prompt.split("已定译名")[-1])) if "已定译名" in prompt else set()
        for term, vs in self.VARIANTS.items():
            if term not in src:
                continue
            if term in fixed:                     # memory told us the agreed rendering: obey it
                continue
            i = self.seen.get(term, 0)            # otherwise drift to the next variant
            self.seen[term] = i + 1
            out = out.replace(term, vs[i % len(vs)])
        return out

    def extract_terms(self, src, tgt, known):
        return [(t, t) for t in self.VARIANTS if t in src and t not in known]

    def write_summary(self, seg, side):
        return ""

    def merge_summary(self, old, new, side):
        return old


class ModelABackend:
    """Model A (Qwen3-32B + DPO adapter) with the 【译文】 output boundary."""
    name = "modela"

    def __init__(self, base, adapter, max_new=512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel
        self.torch = torch
        self.tk = AutoTokenizer.from_pretrained(base)
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
        m = AutoModelForCausalLM.from_pretrained(base, quantization_config=q, device_map="auto",
                                                 attn_implementation="flash_attention_2",
                                                 dtype=torch.bfloat16)
        self.m = PeftModel.from_pretrained(m, adapter).eval()
        self.max_new = max_new

    def _gen(self, prompt, max_new=None):
        ids = self.tk(prompt, return_tensors="pt").to(self.m.device)
        with self.torch.no_grad():
            out = self.m.generate(**ids, max_new_tokens=max_new or self.max_new,
                                  do_sample=False, pad_token_id=self.tk.eos_token_id)
        return self.tk.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def translate(self, prompt, src):
        return self._gen(prompt)

    def extract_terms(self, src, tgt, known):
        p = ("列出下句中的人名、地名、机构名及专有名词，并给出其在译文中的对应译法。"
             "每行一条，格式「原文=译文」；若无则输出「无」。\n"
             f"原文：{src}\n译文：{tgt}\n")
        out, pairs = self._gen(p, max_new=160), []
        for ln in out.split("\n"):
            if "=" in ln:
                a, b = ln.split("=", 1)
                a, b = a.strip(), b.strip()
                if a and b and a not in known and len(a) < 30:
                    pairs.append((a, b))
        return pairs

    def write_summary(self, seg, side):
        joined = " ".join(seg)[:2000]
        return self._gen(f"用一句话概括以下内容的主旨、领域与文体：\n{joined}\n", max_new=120)

    def merge_summary(self, old, new, side):
        if not old:
            return new
        return self._gen(f"将以下两段摘要合并为一句话，保留主旨、领域与文体：\n1：{old}\n2：{new}\n",
                         max_new=120)


# ---------------------------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------------------------
INSTR = ("将下列内容译为文言文。只译不续写，不得增删事实。"
         "数字、专有名词、英文缩写、代码与标记须原样保留。")


def build_prompt(src, pnr_hits, ltm, stm, summ):
    parts = [INSTR]
    if summ: parts.append(summ)
    if pnr_hits:
        parts.append("已定译名（必须沿用，不得改译）：" +
                     "、".join(f"{a}→{b}" for a, b in list(pnr_hits.items())[:20]))
    ex = list(ltm) + list(stm)   # LTM exemplars first (relevance), STM last (recency)
    if ex:
        parts.append("参考前文译例：\n" + "\n".join(f"{s} {MARKER} {t}" for s, t in ex[-6:]))
    parts.append(f"\n{src}\n{MARKER}\n")
    return "\n".join(parts)


def load_gate():
    spec = importlib.util.spec_from_file_location("ce", os.path.join(HERE, "canon_eval.py"))
    ce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ce)
    return ce


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["modela", "echo", "drift"], default="echo")
    ap.add_argument("--no-memory", action="store_true",
                    help="ablation: translate each sentence with NO memory at all — this is the "
                         "plain sentence-by-sentence baseline DelTA is measured against")
    ap.add_argument("--base", default="Qwen/Qwen3-32B")
    ap.add_argument("--adapter", default="/workspace/out_stage2_dpo7c")
    ap.add_argument("--stm", type=int, default=3, help="k: short-term sentence pairs")
    ap.add_argument("--ltm", type=int, default=200, help="l: long-term window")
    ap.add_argument("--retrieve", type=int, default=2, help="n: exemplars retrieved from LTM")
    ap.add_argument("--summary-every", type=int, default=10, help="m: summary refresh interval")
    ap.add_argument("--retries", type=int, default=2, help="regenerate a sentence that fails the gate")
    ap.add_argument("--report", default=None, help="write a per-sentence JSON trace")
    args = ap.parse_args()

    ce = load_gate()
    llm = {"echo": EchoBackend, "drift": DriftBackend}.get(args.backend)
    llm = llm() if llm else ModelABackend(args.base, args.adapter)

    text = open(args.inp, encoding="utf-8").read()
    units = segment(text)
    n_tr = sum(1 for u in units if u["kind"] in ("sent", "line", "row"))
    print(f"[seg] {len(units)} units | {n_tr} translatable | "
          f"{sum(1 for u in units if u['kind']=='atom')} atomic (verbatim)", flush=True)

    R, A = ProperNounRecords(), BilingualSummary(args.summary_every)
    MEM = Memory(l=args.ltm, k=args.stm, n=args.retrieve)
    src_seg, tgt_seg, trace, failed = [], [], [], 0

    idx = 0
    for u in units:
        if u["kind"] in ("blank", "atom"):
            u["out"] = u["text"]
            continue
        raw = u["text"]
        # A zero-width split leaves leading whitespace on the unit. Keep it out of the prompt but
        # put it back on output, so spacing round-trips exactly.
        pre = raw[:len(raw) - len(raw.lstrip())]
        s = raw.strip()
        if not s:
            u["out"] = raw
            continue
        hits = {} if args.no_memory else R.retrieve(s)
        prompt = build_prompt(s, hits,
                              [] if args.no_memory else MEM.retrieve(s),
                              [] if args.no_memory else MEM.short(),
                              "" if args.no_memory else A.as_prompt())

        best, ok = None, False
        for attempt in range(args.retries + 1):
            t = llm.translate(prompt, s)
            good, detail = ce.fidelity(s, t)
            if best is None:
                best = t
            if good:
                best, ok = t, True
                break
        if not ok:
            failed += 1
        u["out"] = pre + best

        R.extract(s, best, llm if args.backend not in ("echo",) else None)
        MEM.add(s, best)
        src_seg.append(s); tgt_seg.append(best)
        idx += 1
        A.maybe_update(idx, src_seg[-args.summary_every:], tgt_seg[-args.summary_every:],
                       llm if args.backend != "echo" else None)
        trace.append({"i": idx, "src": s, "tgt": best, "gate_pass": ok,
                      "pnr_used": list(hits)[:8]})
        if idx % 25 == 0:
            print(f"  [{idx}/{n_tr}] gate-fail {failed} | PNR {len(R.r)}", flush=True)

    out = reassemble(units)
    open(args.out, "w", encoding="utf-8").write(out)
    if args.report:
        json.dump(trace, open(args.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"\n[done] {args.out}")
    print(f"  translated units : {idx}   (source units {n_tr} — MUST match: "
          f"{'OK' if idx == n_tr else 'MISMATCH'})")
    print(f"  gate failures    : {failed} ({failed/max(1,idx):.1%})")
    print(f"  proper nouns held: {len(R.r)}")


if __name__ == "__main__":
    main()
