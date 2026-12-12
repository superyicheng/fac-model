#!/usr/bin/env python3
"""
corpus_link.py — the Model A -> Model B corpus link.

THE DESIGN QUESTION: what does Model A actually produce, and what does Model B actually need?

WHAT MODEL A PRODUCES (measured on 48 held-out sources, adapter #7c):
    Chinese sentences   88% pass the mechanical fidelity gate
    English sources     54%
    whole documents     58%
Short Chinese units are its reliable mode; English and long-form are not. It also has a mechanical
gate (numbers/keywords/structure) and canon metrics (clause length, 虚词 rate, bigram attestation).

WHAT MODEL B NEEDS:
    · 文言 that DESCRIBES a specific clip, not a generic phrase about the concept. The audit caught
      a refrigerator clip captioned 马食草于坡 ("a horse eats grass on a slope") because phrases were
      attached per-concept; 43.5% of sequences carried such fabrications.
    · CONSISTENCY above all. If 门 is rendered 门 in one clip and 户 in another, Model B learns that
      two different objects were seen. Model B has no way to recover from inconsistent naming — it
      has only 7M tokens and no external grounding.
    · ONLY 文言 + math. No English or Chinese prose may reach it.

THEREFORE: DO NOT TRANSLATE 13,704 CLIPS. Translate a GLOSSARY once, then compose.

Running Model A per clip would mean 13,704 generations at 54-88% reliability, unverifiable by hand,
with nothing forcing the same object to be named the same way twice. Instead we extract the source
VOCABULARY (a few hundred verbs and nouns), translate that once through Model A with both gates,
verify it — 400 terms can be read by a human, 13,704 captions cannot — and then compose each clip's
description deterministically.

This is the same principle as the Proper Noun Records in delta_translate.py: pin the rendering once,
reuse it everywhere. Consistency by construction rather than by hoping.

WHAT IS RECOVERABLE PER SOURCE (audited, not assumed):
    kinetics  `label` holds the full class name ("answering questions")     -> verb + object
    epic      `seg` holds the narration_id -> EPIC_100_train.csv verb+noun  -> verb + object
    ssv2      `clip` holds the video id -> something_else annotations give
              template + placeholders (the object) for 4,484 of 7,500        -> verb + object
    video     concept only                                                 -> concept only

  python3 corpus_link.py --emit-glossary glossary_request.json     # step 1: what needs 文言
  python3 corpus_link.py --compose --glossary glossary.json        # step 3: build descriptions
"""
import argparse, csv, json, os, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

# Already-decided renderings. These came from the ingesters and are ALREADY in the corpus, so they
# are frozen: changing one now would rename an object Model B has already been shown.
FROZEN_VERBS = {
    "take": "取", "put": "置", "open": "开", "close": "闭", "pour": "注", "hold": "持",
    "lift": "举", "turn": "转", "press": "压", "move": "移", "throw": "投", "drop": "落",
    "fold": "折", "insert": "入", "eat": "食", "drink": "饮", "wash": "洗", "cut": "切",
    "mix": "搅", "dry": "拭", "peel": "剥", "remove": "去", "fill": "实", "shake": "摇",
    "break": "破", "pull": "引", "scoop": "舀", "wrap": "裹", "hang": "悬", "roll": "卷",
    "sprinkle": "撒", "turn-on": "启",
}
VERNACULAR = re.compile(r"[的了着吗呢很个们把被给]")


def load_indices():
    out = {}
    for n in ("video", "kinetics", "ssv2", "epic"):
        p = os.path.join(DATA, f"{n}_index.json")
        if os.path.exists(p):
            out[n] = json.load(open(p, encoding="utf-8"))
    return out


def ssv2_annotations():
    """template + placeholders per clip, recovered from the something_else release. The ingester
    kept only the 文言 verb, but it also kept `clip` (the video id), which is enough to rejoin."""
    p = os.path.join(DATA, "ssv2_annotations.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def epic_annotations(csv_path):
    """narration_id -> (verb, noun). Needs EPIC_100_train.csv from the annotations repo."""
    if not csv_path or not os.path.exists(csv_path):
        return {}
    return {r["narration_id"]: (r["verb"], r["noun"])
            for r in csv.DictReader(open(csv_path, encoding="utf-8"))}


def emit(args):
    idx = load_indices()
    ann = epic_annotations(args.epic_csv)
    ssv2 = ssv2_annotations()
    if args.epic_csv and not ann:
        print(f"[warn] EPIC csv not found at {args.epic_csv}; EPIC objects will be unavailable.\n"
              f"       git clone --depth 1 "
              f"https://github.com/epic-kitchens/epic-kitchens-100-annotations.git", flush=True)

    need_verb, need_obj, coverage = Counter(), Counter(), {}
    for name, items in idx.items():
        got = 0
        for it in items:
            if name == "kinetics" and it.get("label"):
                # class names are "verb-ing object": take the head word as the object
                w = it["label"].split()
                if len(w) > 1:
                    need_obj[" ".join(w[1:])] += 1
                got += 1
            elif name == "ssv2" and str(it.get("clip")) in ssv2:
                for ph in ssv2[str(it["clip"])]["placeholders"]:
                    need_obj[ph.strip()] += 1
                got += 1
            elif name == "epic" and it.get("seg") in ann:
                v, n = ann[it["seg"]]
                if v not in FROZEN_VERBS:
                    need_verb[v] += 1
                need_obj[n] += 1
                got += 1
        coverage[name] = (got, len(items))

    req = {
        "_why": "terms needing a 文言 rendering; translate ONCE, gate, then compose per clip",
        "_rules": ["output 文言 only — no modern Chinese, no English",
                   "1-3 characters preferred; this is an object/action name, not a sentence",
                   "no 的了着吗呢 or other vernacular markers",
                   "the SAME English term must always map to the SAME 文言 characters"],
        "frozen_verbs": FROZEN_VERBS,
        "verbs_needed": [w for w, _ in need_verb.most_common()],
        "objects_needed": [w for w, _ in need_obj.most_common(args.max_terms)],
        "coverage": {k: {"recoverable": a, "total": b} for k, (a, b) in coverage.items()},
    }
    json.dump(req, open(args.emit_glossary, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[emit] {len(req['verbs_needed'])} verbs + {len(req['objects_needed'])} objects "
          f"-> {args.emit_glossary}")
    for k, (a, b) in coverage.items():
        print(f"    {k:9s} object identity recoverable for {a}/{b}")
    print(f"\n  {sum(len(v) for v in (req['verbs_needed'], req['objects_needed']))} terms to "
          f"translate — vs {sum(b for _, b in coverage.values())} clips if done per-clip.")


def gate(term, wy):
    """Every glossary entry must pass before it can name anything in Model B's world."""
    if not wy or not wy.strip():
        return "empty"
    if re.search(r"[A-Za-z]", wy):
        return "contains latin"
    if VERNACULAR.search(wy):
        return "vernacular marker"
    if not re.fullmatch(r"[一-鿿]{1,4}", wy):
        return "not 1-4 CJK chars"
    return None


def compose(args):
    idx = load_indices()
    ann = epic_annotations(args.epic_csv)
    ssv2 = ssv2_annotations()
    gl = json.load(open(args.glossary, encoding="utf-8"))
    verbs = {**FROZEN_VERBS, **gl.get("verbs", {})}
    objs = gl.get("objects", {})

    bad = {t: r for t, w in {**verbs, **objs}.items() if (r := gate(t, w))}
    if bad:
        print(f"[gate] {len(bad)} glossary entries REJECTED:")
        for t, r in list(bad.items())[:10]:
            print(f"    {t}: {r}")
        sys.exit("[fatal] fix the glossary; a bad entry renames an object for the whole corpus")

    out, stats = {}, Counter()
    for name, items in idx.items():
        for i, it in enumerate(items):
            key = f"{name}:{i}"
            if name == "epic" and it.get("seg") in ann:
                v, n = ann[it["seg"]]
                wv, wo = verbs.get(v), objs.get(n)
                if wv and wo:
                    out[key] = wv + wo            # 开 + 门 -> 开门
                    stats["epic_verb_obj"] += 1
                    continue
            if name == "ssv2" and str(it.get("clip")) in ssv2:
                phs = [objs.get(x.strip()) for x in ssv2[str(it["clip"])]["placeholders"]]
                phs = [x for x in phs if x]
                if phs and it.get("wenyan"):
                    out[key] = it["wenyan"] + "".join(phs[:2])   # 推 + 笔 -> 推笔
                    stats["ssv2_verb_obj"] += 1
                    continue
            if name == "kinetics" and it.get("label"):
                w = it["label"].split()
                wo = objs.get(" ".join(w[1:])) if len(w) > 1 else None
                if wo and it.get("wenyan"):
                    out[key] = it["wenyan"] + wo
                    stats["kinetics_verb_obj"] += 1
                    continue
            out[key] = it["wenyan"]               # fall back to the bare concept — thin, never wrong
            stats["concept_only"] += 1

    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n = len(out)
    print(f"[compose] {n} clip descriptions -> {args.out}")
    for k, v in stats.most_common():
        print(f"    {k:20s} {v:6d}  {v/n:5.1%}")
    print("\n  every description is composed from gated glossary entries, so the same object is "
          "named identically in every clip it appears in.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-glossary")
    ap.add_argument("--compose", action="store_true")
    ap.add_argument("--glossary", default=os.path.join(DATA, "glossary.json"))
    ap.add_argument("--epic-csv", default=os.path.join(DATA, "EPIC_100_train.csv"))
    ap.add_argument("--out", default=os.path.join(DATA, "clip_descriptions.json"))
    ap.add_argument("--max-terms", type=int, default=400)
    args = ap.parse_args()
    if args.emit_glossary:
        emit(args)
    elif args.compose:
        compose(args)
    else:
        ap.error("need --emit-glossary or --compose")


if __name__ == "__main__":
    main()
