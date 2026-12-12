#!/usr/bin/env python3
"""
mine_canon_patterns.py — extract TRANSFERABLE PATTERNS from the canon, not its text.

The key realization (verified): of 127,640 canon passages, ~0% contain Arabic digits, and
exactly 0 contain latin acronyms, markdown headings, tables or percent signs. So the canon
holds NO example of our actual task — rendering MODERN content (JWST, 3.85%, "## 概述") into
classical grammar while preserving those tokens verbatim.

Training on canon text as the target therefore teaches the wrong task ("write about ancient
things in ancient style"); that is why re-train #5 regressed. What the canon IS unmatched for
is the *machinery* of classical Chinese:

  1. FRAME templates — the 虚词 skeletons that carry classical syntax
                       (X者，X也 / 非X也，乃X耳 / 所以X者 / 虽X，然X)
  2. VERB inventory  — the monosyllabic verbs the canon actually uses (鬻/挟/觊/杀…),
                       with frequencies, so we prefer attested words over modern disyllables
  3. PARTICLE rates  — how often 之其而也 appear, and clause length distribution
  4. BINOME list     — attested two-character literary compounds

These are content-free and therefore transferable to modern material. The output pattern bank
feeds (a) canon_eval's authenticity axis and (b) DPO pairs whose BOTH sides are modern content —
chosen uses an attested frame, rejected uses a modern/unattested equivalent.

  python3 mine_canon_patterns.py --out canon_patterns.json
"""
import argparse, collections, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
CANON = os.path.join(HERE, "data_longform", "longform.jsonl")

FW = set("之其而以於于也矣焉乎哉者所则則乃与與夫故且若為为耳耶邪歟欤斯亦弗勿莫未非毋惟唯即既皆咸胥并並")
CJK = re.compile(r"[一-鿿]")
CLAUSE = re.compile(r"[。，、；：！？]")


def skeleton(clause):
    """Replace content chars with X, keep function words -> a syntactic frame."""
    out = []
    for ch in clause:
        if not CJK.match(ch):
            continue
        out.append(ch if ch in FW else "X")
    s = "".join(out)
    s = re.sub(r"X{2,}", "X", s)          # collapse content runs
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "canon_patterns.json"))
    args = ap.parse_args()

    frames = collections.Counter()
    verbs = collections.Counter()
    binomes = collections.Counter()
    chars = collections.Counter()
    clause_lens = []
    n = 0

    for i, line in enumerate(open(CANON, encoding="utf-8")):
        if args.limit and i >= args.limit:
            break
        try:
            c = json.loads(line)["classical"]
        except Exception:
            continue
        n += 1
        for cl in CLAUSE.split(c):
            cl = "".join(CJK.findall(cl))
            if not (2 <= len(cl) <= 14):
                continue
            clause_lens.append(len(cl))
            sk = skeleton(cl)
            if any(f in sk for f in FW) and 2 <= len(sk) <= 10:
                frames[sk] += 1
            # monosyllabic verb heuristic: a content char directly after a frame particle
            for m in re.finditer(r"[而乃则則遂即]([一-鿿])", cl):
                verbs[m.group(1)] += 1
            for j in range(len(cl) - 1):
                a, b = cl[j], cl[j + 1]
                if a not in FW and b not in FW:
                    binomes[a + b] += 1
        chars.update(x for x in c if CJK.match(x))

    total_chars = sum(chars.values()) or 1
    bank = {
        "passages": n,
        "frames": [{"frame": f, "count": c} for f, c in frames.most_common(300)],
        "verbs_after_connective": [{"verb": v, "count": c} for v, c in verbs.most_common(400)],
        "binomes": [{"binome": b, "count": c} for b, c in binomes.most_common(500)],
        "particle_rate": {ch: chars[ch] / total_chars for ch in "之其而以於于也矣焉乎者所则乃"},
        "fw_rate": sum(chars[c] for c in FW if c in chars) / total_chars,
        "clause_len_mean": sum(clause_lens) / max(1, len(clause_lens)),
        "clause_len_p50": sorted(clause_lens)[len(clause_lens) // 2] if clause_lens else 0,
    }
    json.dump(bank, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[canon] {n} passages mined")
    print(f"[frames] top: " + " · ".join(f['frame'] for f in bank['frames'][:10]))
    print(f"[verbs ] top: " + " ".join(v['verb'] for v in bank['verbs_after_connective'][:20]))
    print(f"[binome] top: " + " ".join(b['binome'] for b in bank['binomes'][:12]))
    print(f"[rates ] 虚词 {bank['fw_rate']:.4f} | clause mean {bank['clause_len_mean']:.2f} "
          f"p50 {bank['clause_len_p50']}")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
