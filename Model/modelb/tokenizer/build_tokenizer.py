#!/usr/bin/env python3
"""
build_tokenizer.py — Model B substrate tokenizer: 文言文 + math ONLY.

Design (see modelb/MODEL_B_DESIGN.md §9): 文言 is monosyllabic and dense, so the natural
unit is the CHARACTER. Vocab = special/interface tokens + every 文言 char seen in the canon
+ an explicit math token set (digits, operators, Greek, and Latin letters *as math variables*)
+ classical punctuation. NO English / modern-Chinese prose — those never enter Model B.

Latin letters are included ONLY as math variables (x, y, f, ...), a legitimate part of the
math substrate — not to admit English words. The distinction is enforced upstream by Model A
(it renders all prose to 文言); here we simply provide the glyphs math needs.

Reserved interface tokens (<obs>, <scene>, <obj>, ...) let 文言 text attach to the shared
spatial world-state Z (§2): a percept observation, a scene, an object slot, a relation, a
timestep. They are placeholders the architecture wires to Z; the tokenizer just reserves ids.

  python3 build_tokenizer.py            # builds from the canon, writes vocab.json + manifest
Output: modelb/tokenizer/vocab.json, tokenizer_manifest.json
"""
import json, os, sys, unicodedata
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

# 文言 sources (character inventory) — canon passages + gated seed 文言
WENYAN_SOURCES = [
    (os.path.join(ROOT, "finetune/data_longform/longform.jsonl"), "classical"),
    (os.path.join(ROOT, "wenyan_quality/seed_local/corpus_all.jsonl"), "wenyan"),
]

# --- special + world-state interface tokens (ids reserved first) ---
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>", "<mask>"]
INTERFACE = ["<obs>", "</obs>", "<scene>", "</scene>", "<obj>", "<rel>", "<t>", "<math>", "</math>"]

# --- math substrate ---
DIGITS = list("0123456789")
MATH_OPS = list("+-*/=<>≤≥≠±×÷·√∑∏∫∂∇∞∈∉⊂⊆⊇∪∩→⇒⇔↔∀∃¬∧∨∝≈≡∘°%‰")
MATH_BRACKETS = list("()[]{}|⟨⟩‖")
MATH_MISC = list("^_.,:;'\"")           # sub/superscript, decimal, separators used in formulae
GREEK = [chr(c) for c in range(0x0391, 0x03CA)] + [chr(c) for c in range(0x03B1, 0x03CA)]
LATIN = [chr(c) for c in range(ord("a"), ord("z") + 1)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]

# --- classical punctuation (文言) ---
WENYAN_PUNCT = list("。，、；：？！「」『』（）《》〈〉—…·　“”‘’")


def is_cjk(ch):
    o = ord(ch)
    return (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or
            0x20000 <= o <= 0x2A6DF or 0xF900 <= o <= 0xFAFF)  # incl. compat ideographs


def main():
    counts = Counter()
    n_docs = 0
    for path, field in WENYAN_SOURCES:
        if not os.path.exists(path):
            print(f"[warn] missing {path}", file=sys.stderr)
            continue
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                txt = json.loads(line).get(field, "")
            except Exception:
                continue
            for ch in txt:
                if is_cjk(ch):
                    counts[ch] += 1
            n_docs += 1
    print(f"[scan] {n_docs} passages, {len(counts)} distinct 文言 characters", flush=True)

    # assemble vocab in a stable, meaningful order
    vocab = {}
    def add(tok):
        if tok not in vocab:
            vocab[tok] = len(vocab)

    for t in SPECIAL + INTERFACE:
        add(t)
    for t in DIGITS + MATH_OPS + MATH_BRACKETS + MATH_MISC + GREEK + LATIN:
        add(t)
    for t in WENYAN_PUNCT:
        add(t)
    # 文言 characters by descending frequency (common chars get lower ids)
    hanzi = [c for c, _ in counts.most_common()]
    for c in hanzi:
        add(c)

    os.makedirs(HERE, exist_ok=True)
    with open(os.path.join(HERE, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=0)

    manifest = {
        "kind": "char-level (WordLevel over Unicode chars)",
        "substrate": "文言文 + math only (no English/modern-Chinese prose)",
        "vocab_size": len(vocab),
        "counts": {
            "special": len(SPECIAL), "interface": len(INTERFACE),
            "digits": len(DIGITS), "math_ops": len(MATH_OPS),
            "math_brackets": len(MATH_BRACKETS), "math_misc": len(MATH_MISC),
            "greek": len(set(GREEK)), "latin_math_vars": len(LATIN),
            "wenyan_punct": len(WENYAN_PUNCT), "hanzi": len(hanzi),
        },
        "hanzi_source_passages": n_docs,
        "top20_hanzi": [c for c, _ in counts.most_common(20)],
        "rare_hanzi_freq1": sum(1 for _, v in counts.items() if v == 1),
        "note": "unk=<unk> for any glyph outside vocab. Interface tokens wire to the spatial world-state Z.",
    }
    with open(os.path.join(HERE, "tokenizer_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[done] vocab_size={len(vocab)} "
          f"(hanzi {len(hanzi)}, math {len(DIGITS+MATH_OPS+MATH_BRACKETS+MATH_MISC)+len(set(GREEK))+len(LATIN)}, "
          f"special+interface {len(SPECIAL)+len(INTERFACE)})")
    print(f"[done] top chars: {' '.join(manifest['top20_hanzi'])}")
    print(f"[done] rare (freq=1) hanzi: {manifest['rare_hanzi_freq1']} — candidates to drop→<unk> if trimming")


if __name__ == "__main__":
    main()
