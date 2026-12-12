#!/usr/bin/env python3
"""
acquire_objaverse.py — download 3D models for a validation set of Layer-0 concepts.

Objaverse (pip, no license form) gives concept-labeled 3D meshes via LVIS categories.
We render these to multi-view (render_multiview.py) → the real material the hybrid Z needs
(slots + geometry). Each object is tied to its 文言 label from the Layer-0 inventory.

  python3 acquire_objaverse.py --per 3 --out /workspace/modelb/data
Writes <out>/objaverse_manifest.json : [{concept, wenyan, uid, glb}]
"""
import argparse, json, os

# Layer-0 concepts that map to Objaverse-LVIS 3D models (rigid objects + creature forms).
# (concept -> 文言, [LVIS category-name candidates, tried in order]). The matcher also
# falls back to head-word/substring, so approximate names are fine.
# NOTE: field concepts (sun/water/fire… → scene-video) and pure-motion (actions) are NOT here
# — they need scene/creature VIDEO, a separate acquisition (see MATERIAL_PLAN.md).
CONCEPTS = {
    # --- home / made objects ---
    "apple": ("苹果", ["apple"]),        "book": ("书", ["book"]),
    "car":   ("车",   ["car_(automobile)", "car"]),  "bed": ("床", ["bed"]),
    "bell":  ("钟",   ["bell"]),         "boat": ("舟", ["boat", "ship"]),
    "cart":  ("车",   ["handcart", "cart"]),          "door": ("门", ["door", "doorknob"]),
    "clothes": ("衣", ["shirt", "dress", "jacket"]),  "chair": ("椅", ["chair"]),
    "cup":   ("杯",   ["cup", "mug"]),   "bottle": ("瓶", ["bottle", "water_bottle"]),
    "bowl":  ("碗",   ["bowl"]),         "table": ("案", ["table", "dining_table"]),
    "clock": ("钟",   ["clock", "wall_clock"]),       "umbrella": ("伞", ["umbrella"]),
    "knife": ("刀",   ["knife"]),        "hat": ("冠", ["hat", "cowboy_hat"]),
    # --- food (rigid) ---
    "banana": ("蕉",  ["banana"]),       "orange": ("橙", ["orange_(fruit)", "orange"]),
    "teapot": ("壶",  ["teapot"]),
    # --- nature objects ---
    "tree":  ("木",   ["tree", "christmas_tree", "plant"]),  "flower": ("花", ["flower_arrangement", "flower"]),
    # --- creatures (3D form; motion is a separate VIDEO acquisition) ---
    "dog":   ("犬",   ["dog"]),          "cat": ("猫", ["cat"]),
    "bird":  ("鸟",   ["bird"]),         "horse": ("马", ["horse"]),
    "cow":   ("牛",   ["cow", "bull"]),  "sheep": ("羊", ["sheep"]),
    "pig":   ("豕",   ["pig", "hog"]),   "chicken": ("鸡", ["chicken", "rooster"]),
    "fish":  ("鱼",   ["fish", "goldfish"]),  "rabbit": ("兔", ["rabbit", "bunny"]),
    "tiger": ("虎",   ["tiger"]),        "mouse": ("鼠", ["mouse_(animal)", "rat"]),
    "frog":  ("蛙",   ["frog"]),         "snake": ("蛇", ["snake"]),
    "turtle": ("龟",  ["turtle", "tortoise"]),  "elephant": ("象", ["elephant"]),
}


def pick_uids(lvis, cands, k):
    keys = list(lvis.keys())
    for cand in cands:                       # exact match first
        if cand in lvis and lvis[cand]:
            return lvis[cand][:k], cand
    for cand in cands:                       # then head-word / substring
        for key in keys:
            if key.split("_")[0] == cand or cand == key or cand in key.split("_"):
                if lvis[key]:
                    return lvis[key][:k], key
    return [], None


def main():
    import objaverse
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=3, help="models per concept")
    ap.add_argument("--out", default="/workspace/modelb/data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("[lvis] loading annotations …", flush=True)
    lvis = objaverse.load_lvis_annotations()
    print(f"[lvis] {len(lvis)} categories", flush=True)

    picked = {}
    for c, (wy, cands) in CONCEPTS.items():
        uids, matched = pick_uids(lvis, cands, args.per)
        picked[c] = (wy, uids, matched)
        print(f"  {c} ({wy}) -> LVIS '{matched}': {len(uids)} uids", flush=True)

    all_uids = [u for _, us, _ in picked.values() for u in us]
    print(f"[download] {len(all_uids)} GLBs …", flush=True)
    objs = objaverse.load_objects(all_uids, download_processes=8)

    man = []
    for c, (wy, uids, _) in picked.items():
        for u in uids:
            if u in objs:
                man.append({"concept": c, "wenyan": wy, "uid": u, "glb": objs[u]})
    out = os.path.join(args.out, "objaverse_manifest.json")
    json.dump(man, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[done] {len(man)} GLBs across {len(CONCEPTS)} concepts -> {out}", flush=True)


if __name__ == "__main__":
    main()
