#!/usr/bin/env python3
"""
Assemble the Layer-0 multimodal dataset SPEC — format-agnostic, so any Model B ingestion architecture
can consume it. For each concept: 文言 word + a natural 文言 mini-phrase, the English/modern label, a
DISAMBIGUATED image query (fixes apple->computer), and the actual ESC-50 sound clips (if downloaded).

  python3 assemble_layer0.py  ->  layer0_dataset.jsonl
"""
from __future__ import annotations
import csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))

# natural 文言 mini-phrase binding a concept to its perceptual event (esp. for sound concepts)
PHRASE = {
    "dog": "犬吠", "cat": "猫鸣", "cow": "牛鸣", "chicken": "鸡鸣", "bird": "鸟鸣", "sheep": "羊咩",
    "pig": "豕嚎", "frog": "蛙鸣", "insect": "虫鸣", "rain": "雨落", "wind": "风起", "water": "水流",
    "fire": "火燃", "thunder": "雷震", "sun": "日出", "moon": "月明", "star": "星明", "flower": "花开",
    "grass": "草生", "sea": "海涛", "river": "水流", "child": "儿啼", "person": "人语", "foot": "足步",
    "eat": "而食", "drink": "而饮", "walk": "徐行", "run": "疾走", "sleep": "而寝", "laugh": "而笑",
    "cry": "而泣", "morning": "朝旦", "bell": "钟鸣", "door": "叩门",
}
# disambiguation suffix for noisy image queries
IMG_DISAMBIG = {"apple": "apple fruit", "star": "star night sky", "spring": "spring season nature",
                "fall": "autumn season", "orange": "orange fruit", "mouse": "mouse animal rodent",
                "bird": "bird animal", "cat": "cat animal", "book": "book reading"}


def esc50_clips():
    """concept sound_key -> list of ESC-50 wav filenames (if the dataset was downloaded)."""
    meta = os.path.join(HERE, "media", "ESC-50-master", "meta", "esc50.csv")
    by_cat = {}
    if os.path.exists(meta):
        for row in csv.DictReader(open(meta, encoding="utf-8")):
            by_cat.setdefault(row["category"], []).append(row["filename"])
    return by_cat


def main():
    inv = [json.loads(l) for l in open(os.path.join(HERE, "layer0_inventory.jsonl"), encoding="utf-8")]
    clips = esc50_clips()
    out = os.path.join(HERE, "layer0_dataset.jsonl")
    n_snd = 0
    with open(out, "w", encoding="utf-8") as f:
        for r in inv:
            en = r["en"]
            sound_files = []
            if r.get("sound_src", "") and r["sound_src"].startswith("esc50:"):
                key = r["sound_src"].split(":", 1)[1]
                sound_files = [f"media/ESC-50-master/audio/{c}" for c in clips.get(key, [])][:8]
                if sound_files:
                    n_snd += 1
            rec = {
                "concept": en,
                "wenyan": r["wenyan"],
                "wenyan_phrase": PHRASE.get(en, r["wenyan"]),
                "modern_zh": r["modern_zh"],
                "category": r["category"], "tier": r["tier"],
                "image_query": IMG_DISAMBIG.get(en, en),
                "image_src": r["image_src"],
                "sound_files": sound_files,
                "speech": r.get("sound_src") == "common_voice",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Layer-0 dataset: {len(inv)} concepts -> {out}")
    print(f"  concepts with real ESC-50 clips bound: {n_snd}")
    print(f"  (image files to be fetched next; ESC-50 present: {bool(clips)})")


if __name__ == "__main__":
    raise SystemExit(main())
