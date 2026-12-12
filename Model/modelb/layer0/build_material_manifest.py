#!/usr/bin/env python3
"""
build_material_manifest.py — Model B material sourcing plan for Layer 0.

The hybrid world-state (slots + field, see MODEL_B_DESIGN.md §0/§2) implies the DATA
splits the same way. This classifies each Layer-0 concept by the capture that grounds it:

  MULTI-VIEW  (rigid object)      -> grounds SLOTS + geometry   [CO3D / MVImgNet / Objaverse-render]
  VIDEO       (creature / action) -> grounds SLOTS + DYNAMICS    [Kinetics-700 / Something-Something / Animal Kingdom]
  SCENE-VIDEO (stuff / phenomenon)-> grounds the FIELD           [nature/time-lapse footage]
  RELATIONAL  (number/position/color/kinship) -> grounded COMPOSITIONALLY, no direct capture

The last class is the important honest finding: ~a third of Layer-0 "concepts" are not
percepts at all — they are relations/attributes that EMERGE from arrangements of the
captured concepts (counting slots, spatial geometry, color features, social relations).
We do not capture them; the model composes them.

Writes: layer0/material_manifest.jsonl  and  layer0/MATERIAL_PLAN.md
"""
import json, os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
INV = os.path.join(HERE, "layer0_dataset.jsonl")

# CO3D's 51 everyday-object categories (real multi-view video of objects)
CO3D = {"apple","ball","book","bottle","bowl","broccoli","cake","carrot","cup","donut",
        "hairdryer","handbag","hotdog","hydrant","keyboard","laptop","mouse","orange",
        "pizza","plant","remote","sandwich","suitcase","teddybear","toaster","toilet",
        "toybus","toyplane","toytrain","toytruck","tv","umbrella","vase","wineglass",
        "bench","bicycle","car","chair","couch","motorcycle","skateboard","kite"}

# concept-level routing that overrides the category default
NATURE_STUFF = {"sun","moon","star","sky","earth","water","fire","cloud","rain","wind",
                "snow","thunder","sea","river"}           # continuous -> FIELD
NATURE_OBJECT = {"tree","stone","flower","grass"}          # rigid-ish -> SLOTS
FOOD_STUFF = {"rice","meat","vegetable","tea"}             # prepared -> object-ish but soft

def classify(c):
    name, cat = c["concept"], c.get("category", "?")
    if cat == "action":
        return ("VIDEO", "Kinetics-700 / Something-Something-v2", "slots+dynamics",
                "verb: motion clip; grounds prediction (§3.3)")
    if cat == "animal":
        return ("VIDEO", "Animal Kingdom / Kinetics-animal (+Objaverse model for static form)",
                "slots+dynamics", "animate/non-rigid: real motion video")
    if cat == "body":
        return ("MULTI-VIEW", "3D human model render (SMPL-X / Objaverse human), part crop",
                "slots(part)", "body PART, not a free object — render + crop from a 3D body")
    if cat == "color":
        return ("ATTRIBUTE", "— (feature across many colored objects)", "attribute",
                "not a percept-object; a feature dimension of slots/field")
    if cat == "family":
        if name == "person":
            return ("VIDEO", "human-motion / people video (Kinetics, human3.6M)", "slots+dynamics",
                    "the one capturable member")
        return ("RELATIONAL", "— (social relation over 'person' slots)", "relational",
                "kinship is relational, not visual")
    if cat == "food":
        if name in FOOD_STUFF:
            return ("MULTI-VIEW", "Objaverse-render / MVImgNet", "slots",
                    "soft/stuff-like food; multi-view still works")
        return ("MULTI-VIEW", "CO3D" if name in CO3D or name == "fruit" else "Objaverse-render",
                "slots+geometry", "rigid food object")
    if cat == "home":
        if name == "house":
            return ("SCENE-VIDEO", "scene walkthrough (ScanNet++ / video)", "field+slots",
                    "scene-scale, not a hand-held object")
        src = "CO3D" if name in CO3D else "Objaverse / ShapeNet / ABO (render multi-view)"
        return ("MULTI-VIEW", src, "slots+geometry", "rigid man-made object — clean 3DGS target")
    if cat == "nature":
        if name in NATURE_STUFF:
            return ("SCENE-VIDEO", "nature / time-lapse footage", "field",
                    "continuous stuff/phenomenon — grounds the FIELD, not a slot")
        if name in NATURE_OBJECT:
            return ("MULTI-VIEW", "CO3D(plant) / Objaverse-render", "slots+geometry",
                    "rigid-ish natural object")
        return ("SCENE-VIDEO", "nature footage", "field", "phenomenon")
    if cat == "number":
        return ("RELATIONAL", "— (cardinality over slots)", "relational",
                "count of slots in a scene; composed, not captured")
    if cat == "position":
        if name in ("big", "small"):
            return ("RELATIONAL", "— (relative slot extent/geometry)", "geometry",
                    "relative size = slot geometry comparison")
        return ("RELATIONAL", "— (spatial arrangement of slots)", "geometry",
                "spatial relation lives in Z's geometry (§2)")
    if cat == "time":
        return ("SCENE-VIDEO", "time-lapse / seasonal footage", "field+temporal",
                "scene appearance over time")
    return ("MULTI-VIEW", "Objaverse-render", "slots", "default")


def main():
    rows = [json.loads(l) for l in open(INV, encoding="utf-8") if l.strip()]
    man = []
    for c in rows:
        capture, source, grounds, note = classify(c)
        man.append({"concept": c["concept"], "wenyan": c["wenyan"], "category": c.get("category"),
                    "capture_type": capture, "primary_source": source,
                    "grounds": grounds, "note": note})
    with open(os.path.join(HERE, "material_manifest.jsonl"), "w", encoding="utf-8") as f:
        for m in man:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    by_cap = Counter(m["capture_type"] for m in man)
    by_ground = Counter(m["grounds"].split("+")[0] for m in man)
    directly_capturable = sum(1 for m in man if m["capture_type"] in ("MULTI-VIEW", "VIDEO", "SCENE-VIDEO"))

    # markdown plan
    lines = ["# Model B — Layer-0 Material Sourcing Plan\n",
             "*Generated from `layer0_dataset.jsonl`. The data splits the way the hybrid `Z` does.*\n",
             f"**{len(man)} concepts.** Directly capturable: **{directly_capturable}**; "
             f"relational/attribute (composed, not captured): **{len(man)-directly_capturable}**.\n",
             "## By capture type\n",
             "| Capture | Count | Grounds | Sources |",
             "|---|---|---|---|"]
    cap_src = {
        "MULTI-VIEW": ("slots + geometry", "CO3D · MVImgNet · Objaverse/ShapeNet/ABO (render)"),
        "VIDEO": ("slots + dynamics", "Kinetics-700 · Something-Something-v2 · Animal Kingdom"),
        "SCENE-VIDEO": ("the field", "nature / time-lapse footage · ScanNet++"),
        "RELATIONAL": ("composed over slots", "— none (emerges from arrangements)"),
        "ATTRIBUTE": ("slot/field feature", "— none (feature across colored objects)"),
    }
    for cap, n in by_cap.most_common():
        g, s = cap_src.get(cap, ("", ""))
        lines.append(f"| {cap} | {n} | {g} | {s} |")
    lines += ["\n## Acquisition order (fill the *field* gap first — it's the new need)\n",
              "1. **MULTI-VIEW rigid objects** (grounds slots): start with CO3D categories we already match "
              "(apple, book, ball, plant…), then Objaverse-render the rest of `home`/`food`.",
              "2. **SCENE-VIDEO phenomena** (grounds the FIELD — the capability single photos lacked): "
              "nature/time-lapse footage for sun/water/fire/cloud/rain/sea/river + seasons.",
              "3. **VIDEO creatures & actions** (grounds dynamics): animal + action clips.",
              "4. **RELATIONAL/ATTRIBUTE**: no capture — generated by *arranging* captured concepts "
              "(count → number, layout → position, recolor → color, two people → kinship).\n",
              "## Honest gaps\n",
              "- Single photos in the current inventory ground **slots only**; every SCENE-VIDEO / MULTI-VIEW "
              "row above is *new* capture we still need.",
              "- Creatures are non-rigid → 3DGS geometry is harder; lean on video + coarse 3D form.",
              "- Body parts need a 3D human model, not free-object multi-view."]
    open(os.path.join(HERE, "MATERIAL_PLAN.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    print(f"[manifest] {len(man)} concepts -> material_manifest.jsonl")
    print(f"[capture]  {dict(by_cap)}")
    print(f"[grounds]  {dict(by_ground)}")
    print(f"[capturable] {directly_capturable}/{len(man)} direct; {len(man)-directly_capturable} composed")
    print("[plan] MATERIAL_PLAN.md written")


if __name__ == "__main__":
    main()
