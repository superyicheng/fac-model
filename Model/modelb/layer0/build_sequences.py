#!/usr/bin/env python3
"""
build_sequences.py — assemble interleaved training sequences for the discrete (Emu3) formulation.

Each clip becomes ONE token sequence in which the world model and the language model are the same
objective:

    <bov> [256 codes: frame_a] <eov>  <act> 注  <nextobs>
    <bov> [256 codes: frame_b] <eov>  <say> 注水於器  <eos>

Predicting the frame_b codes, conditioned on frame_a and the action, IS forward dynamics — there is
no separate latent loss to weight against the language loss, no EMA target and no anti-collapse
regulariser, because there is no continuous branch to collapse.

WHAT GETS SUPERVISED, AND WHY THAT MATTERS. 24,676 of 27,408 frames carry an action concept
(kinetics/ssv2/epic are entirely `kind: motion`; video contributes its motion subset). In the old
architecture that label was only a naming target and the ACTION had to be inferred unsupervised —
which measured `action_gain = 0.0000`. Here the same label is simply a token in the stream, so the
action pathway is supervised by construction rather than by a mechanism we have to make work.

Clips with no action label (field/object concepts such as 山, 河) still contribute: they get an
`<obs> ... <say>` sequence with no `<act>` span, which is exactly the unlabeled-video case the
discrete formulation makes usable.

  python3 build_sequences.py --tokens ../data/tokens --out ../data/seq
"""
import argparse, json, os, random, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
VOCAB = os.path.join(HERE, "..", "tokenizer", "vocab.json")
PHRASES = os.path.join(DATA, "layer1_phrases.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default=os.path.join(DATA, "tokens"))
    ap.add_argument("--out", default=os.path.join(DATA, "seq"))
    ap.add_argument("--phrase-prob", type=float, default=0.5,
                    help="probability of using a Layer-1 phrase instead of the bare concept")
    ap.add_argument("--max-frames", type=int, default=8,
                    help="frames per sequence; 8 is what every source now holds")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    man = json.load(open(os.path.join(args.tokens, "manifest.json"), encoding="utf-8"))
    V = json.load(open(VOCAB, encoding="utf-8"))
    ctrl = man["control"]
    BOV, EOV = ctrl["<bov>"], ctrl["<eov>"]
    ACT, SAY, NXT = ctrl["<act>"], ctrl["<say>"], ctrl["<nextobs>"]
    BOS, EOS, PAD, UNK = V["<bos>"], V["<eos>"], V["<pad>"], V["<unk>"]
    TOTAL = man["total_vocab"]

    phrases = {}
    if os.path.exists(PHRASES):
        for p in json.load(open(PHRASES, encoding="utf-8")):
            phrases.setdefault(p["concept"], []).append(p["phrase"])
    print(f"[phrases] {sum(len(v) for v in phrases.values())} across {len(phrases)} concepts")

    def enc_text(s):
        return [V.get(c, UNK) for c in s]

    seqs, stats = [], {"with_action": 0, "with_phrase": 0, "unk": 0}
    for src in ["video", "kinetics", "ssv2", "epic"]:
        cf = os.path.join(args.tokens, f"{src}_codes.npy")
        mf = os.path.join(args.tokens, f"{src}_meta.json")
        if not (os.path.exists(cf) and os.path.exists(mf)):
            print(f"[skip] {src}")
            continue
        codes = np.load(cf)
        meta = json.load(open(mf, encoding="utf-8"))
        if len(codes) != len(meta):
            sys.exit(f"[fatal] {src}: {len(codes)} code rows vs {len(meta)} meta rows")
        # GROUP BY CLIP, not by pairs.
        # The old walk stepped through meta two rows at a time assuming tags "a"/"b" — one
        # transition per clip. Every source now stores 8 frames with integer tags 0..7, so a clip
        # is a TRAJECTORY. Emitting it as a trajectory is the whole point of the re-ingest: a pair
        # gives one next-frame decision, a trajectory gives seven, and only the latter is a
        # sequence a world model can roll forward.
        by_clip = {}
        for i, m in enumerate(meta):
            by_clip.setdefault(m.get("clip", i // 8), []).append(i)
        n = 0
        for key, idxs in by_clip.items():
            idxs = sorted(idxs, key=lambda i: meta[i].get("tag", 0))
            if len(idxs) < 2:
                continue
            m0 = meta[idxs[0]]
            wy = m0["wy"]
            body = [BOS]
            for pos, i in enumerate(idxs[:args.max_frames]):
                body += [BOV] + codes[i].tolist() + [EOV]
                if pos == 0 and m0.get("action"):
                    body += [ACT] + enc_text(m0["action"])
                    stats["with_action"] += 1
                elif pos < len(idxs) - 1:
                    body.append(NXT)
            body.append(SAY)
            if phrases.get(wy) and rng.random() < args.phrase_prob:
                txt = rng.choice(phrases[wy]); stats["with_phrase"] += 1
            else:
                txt = wy
            t = enc_text(txt)
            stats["unk"] += t.count(UNK)
            body += t + [EOS]
            seqs.append({"src": src, "wy": wy, "len": len(body), "ids": body})
            n += 1
        print(f"[{src}] {n} sequences")

    if not seqs:
        sys.exit("[fatal] no sequences built")

    lens = np.array([s["len"] for s in seqs])
    L = int(lens.max())
    arr = np.full((len(seqs), L), PAD, dtype=np.int32)
    for i, s in enumerate(seqs):
        arr[i, :s["len"]] = s["ids"]

    bad = int(((arr < 0) | (arr >= TOTAL)).sum())
    if bad:
        sys.exit(f"[fatal] {bad} token ids outside [0,{TOTAL})")

    np.save(os.path.join(args.out, "sequences.npy"), arr)
    json.dump({"n": len(seqs), "max_len": L, "mean_len": float(lens.mean()),
               "total_vocab": TOTAL, "control": ctrl, "pad": PAD,
               "with_action": stats["with_action"], "with_phrase": stats["with_phrase"],
               "unk_tokens": stats["unk"],
               "by_src": {k: sum(1 for s in seqs if s["src"] == k)
                          for k in {s["src"] for s in seqs}}},
              open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print(f"\n[done] {len(seqs)} sequences | len mean {lens.mean():.1f} max {L}")
    print(f"  with <act> : {stats['with_action']} ({stats['with_action']/len(seqs):.1%})")
    print(f"  with phrase: {stats['with_phrase']} ({stats['with_phrase']/len(seqs):.1%})")
    print(f"  <unk> text tokens: {stats['unk']}  (must be 0 — a 文言 char outside the vocab)")
    print(f"  ids all within [0,{TOTAL}) : OK")
    print(f"  -> {args.out}/sequences.npy  {arr.shape}  {arr.nbytes/1e6:.1f} MB")


if __name__ == "__main__":
    main()
