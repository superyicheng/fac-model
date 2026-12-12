#!/usr/bin/env python3
"""
Model B — Layer 0 concept inventory.

The most basic "how the world is" concepts an infant learns first, in children's-education order
(concrete before abstract, high-frequency first), anchored by 千字文/三字经. Each concept maps
English (for media matching) <-> modern Chinese <-> 文言, and is tagged with which open dataset supplies
its image (Open Images 600 classes) and its sound (ESC-50 50 classes) / speech (Common Voice).

The 文言 column is the lesson: many everyday words differ in classical form (目 not 眼睛, 犬 not 狗,
足 not 脚) — exactly the basic vocabulary a 文言-native model must ground in perception.

  python3 build_layer0.py   ->  layer0_inventory.jsonl  + summary
"""
from __future__ import annotations
import csv, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))

# ESC-50's 50 sound classes (for sound grounding)
ESC50 = {
    "dog", "rooster", "pig", "cow", "frog", "cat", "hen", "insects", "sheep", "crow",
    "rain", "sea_waves", "crackling_fire", "crickets", "chirping_birds", "water_drops",
    "wind", "pouring_water", "thunderstorm", "crying_baby", "sneezing", "clapping",
    "breathing", "coughing", "footsteps", "laughing", "drinking_sipping", "snoring",
    "door_knock", "clock_tick", "clock_alarm", "glass_breaking", "helicopter", "chainsaw",
    "siren", "car_horn", "engine", "train", "church_bells", "airplane", "fireworks",
}

# (category, tier, en, modern_zh, wenyan, sound_key)   sound_key -> ESC-50 class or "speech"/None
CONCEPTS = [
    # tier 1 — body (身)
    ("body", 1, "eye", "眼睛", "目", None), ("body", 1, "ear", "耳朵", "耳", None),
    ("body", 1, "mouth", "嘴", "口", None), ("body", 1, "nose", "鼻子", "鼻", None),
    ("body", 1, "head", "头", "首", None), ("body", 1, "hand", "手", "手", "clapping"),
    ("body", 1, "foot", "脚", "足", "footsteps"), ("body", 1, "hair", "头发", "发", None),
    ("body", 1, "tooth", "牙齿", "齿", None), ("body", 1, "heart", "心", "心", "breathing"),
    # tier 1 — family (亲)
    ("family", 1, "mother", "妈妈", "母", None), ("family", 1, "father", "爸爸", "父", None),
    ("family", 1, "child", "孩子", "子", "crying_baby"), ("family", 1, "elder brother", "哥哥", "兄", None),
    ("family", 1, "younger brother", "弟弟", "弟", None), ("family", 1, "elder sister", "姐姐", "姊", None),
    ("family", 1, "person", "人", "人", "speech"),
    # tier 1 — animals (兽)
    ("animal", 1, "dog", "狗", "犬", "dog"), ("animal", 1, "cat", "猫", "猫", "cat"),
    ("animal", 1, "cow", "牛", "牛", "cow"), ("animal", 1, "horse", "马", "马", None),
    ("animal", 1, "sheep", "羊", "羊", "sheep"), ("animal", 1, "pig", "猪", "豕", "pig"),
    ("animal", 1, "chicken", "鸡", "鸡", "hen"), ("animal", 1, "bird", "鸟", "鸟", "chirping_birds"),
    ("animal", 1, "fish", "鱼", "鱼", None), ("animal", 2, "tiger", "老虎", "虎", None),
    ("animal", 2, "rabbit", "兔子", "兔", None), ("animal", 2, "mouse", "老鼠", "鼠", None),
    ("animal", 2, "frog", "青蛙", "蛙", "frog"), ("animal", 2, "snake", "蛇", "蛇", None),
    ("animal", 2, "insect", "虫子", "虫", "insects"), ("animal", 2, "tortoise", "乌龟", "龟", None),
    # tier 1 — nature (天地)
    ("nature", 1, "sun", "太阳", "日", None), ("nature", 1, "moon", "月亮", "月", None),
    ("nature", 1, "star", "星星", "星", None), ("nature", 1, "sky", "天空", "天", None),
    ("nature", 1, "earth", "大地", "地", None), ("nature", 1, "mountain", "山", "山", None),
    ("nature", 1, "water", "水", "水", "water_drops"), ("nature", 1, "fire", "火", "火", "crackling_fire"),
    ("nature", 1, "tree", "树", "木", None), ("nature", 1, "stone", "石头", "石", None),
    ("nature", 2, "cloud", "云", "云", None), ("nature", 1, "rain", "雨", "雨", "rain"),
    ("nature", 1, "wind", "风", "风", "wind"), ("nature", 2, "snow", "雪", "雪", None),
    ("nature", 2, "thunder", "雷", "雷", "thunderstorm"), ("nature", 1, "flower", "花", "花", None),
    ("nature", 1, "grass", "草", "草", "crickets"), ("nature", 2, "sea", "海", "海", "sea_waves"),
    ("nature", 2, "river", "河", "河", "pouring_water"),
    # tier 2 — time / seasons (时)
    ("time", 2, "spring", "春天", "春", None), ("time", 2, "summer", "夏天", "夏", None),
    ("time", 2, "autumn", "秋天", "秋", None), ("time", 2, "winter", "冬天", "冬", None),
    ("time", 2, "day", "白天", "昼", None), ("time", 2, "night", "夜晚", "夜", None),
    ("time", 2, "morning", "早晨", "朝", "rooster"), ("time", 2, "evening", "傍晚", "暮", None),
    # tier 2 — home / things (居器)
    ("home", 2, "door", "门", "门", "door_knock"), ("home", 2, "house", "房子", "室", None),
    ("home", 2, "bed", "床", "床", None), ("home", 2, "boat", "船", "舟", None),
    ("home", 2, "cart", "车", "车", None), ("home", 2, "book", "书", "书", None),
    ("home", 2, "clothes", "衣服", "衣", None), ("home", 2, "bell", "钟", "钟", "church_bells"),
    # tier 2 — food (食)
    ("food", 2, "rice", "米饭", "饭", None), ("food", 2, "fruit", "水果", "果", None),
    ("food", 2, "meat", "肉", "肉", None), ("food", 2, "vegetable", "蔬菜", "菜", None),
    ("food", 2, "tea", "茶", "茶", "drinking_sipping"), ("food", 2, "apple", "苹果", "苹果", None),
    # tier 2 — colors (色)
    ("color", 2, "red", "红色", "赤", None), ("color", 2, "yellow", "黄色", "黄", None),
    ("color", 2, "blue", "蓝色", "青", None), ("color", 2, "white", "白色", "白", None),
    ("color", 2, "black", "黑色", "黑", None), ("color", 2, "green", "绿色", "绿", None),
    # tier 1 — numbers (数)
    ("number", 1, "one", "一", "一", None), ("number", 1, "two", "二", "二", None),
    ("number", 1, "three", "三", "三", None), ("number", 1, "four", "四", "四", None),
    ("number", 1, "five", "五", "五", None), ("number", 1, "six", "六", "六", None),
    ("number", 1, "seven", "七", "七", None), ("number", 1, "eight", "八", "八", None),
    ("number", 1, "nine", "九", "九", None), ("number", 1, "ten", "十", "十", None),
    # tier 2 — actions (动)
    ("action", 2, "eat", "吃", "食", None), ("action", 2, "drink", "喝", "饮", "drinking_sipping"),
    ("action", 2, "walk", "走", "行", "footsteps"), ("action", 2, "run", "跑", "走", None),
    ("action", 2, "sleep", "睡觉", "寝", "snoring"), ("action", 2, "see", "看", "视", None),
    ("action", 2, "hear", "听", "听", None), ("action", 2, "speak", "说", "言", "speech"),
    ("action", 2, "stand", "站", "立", None), ("action", 2, "sit", "坐", "坐", None),
    ("action", 2, "come", "来", "来", None), ("action", 2, "go", "去", "去", None),
    ("action", 2, "laugh", "笑", "笑", "laughing"), ("action", 2, "cry", "哭", "泣", "crying_baby"),
    # tier 2 — position / attribute (方)
    ("position", 2, "up", "上", "上", None), ("position", 2, "down", "下", "下", None),
    ("position", 2, "left", "左", "左", None), ("position", 2, "right", "右", "右", None),
    ("position", 2, "front", "前", "前", None), ("position", 2, "back", "后", "后", None),
    ("position", 2, "middle", "中间", "中", None), ("position", 2, "big", "大", "大", None),
    ("position", 2, "small", "小", "小", None),
]


def load_openimages():
    names = {}
    p = os.path.join(HERE, "openimages_classes.csv")
    if os.path.exists(p):
        for row in csv.reader(open(p, encoding="utf-8")):
            if len(row) == 2:
                names[row[1].strip().lower()] = row[0]
    return names


# manual EN concept -> Open Images class name (where they differ)
OI_ALIAS = {"cow": "cattle", "eye": "human eye", "ear": "human ear", "child": "boy",
            "mother": "woman", "father": "man", "person": "person", "cart": "cart",
            "boat": "boat", "clothes": "clothing", "bell": "bell", "rice": "rice",
            "meat": "meat", "book": "book", "house": "house", "tree": "tree"}


def main():
    oi = load_openimages()

    def image_src(en):
        for key in (en, OI_ALIAS.get(en, "")):
            if key and key.lower() in oi:
                return f"open_images:{key.lower()}"
        return "wikimedia"     # fallback for concepts Open Images lacks (sun, moon, colors, numbers…)

    def sound_src(sk):
        if sk == "speech":
            return "common_voice"
        if sk and sk in ESC50:
            return f"esc50:{sk}"
        return None

    out = os.path.join(HERE, "layer0_inventory.jsonl")
    rows = []
    for cat, tier, en, mod, wy, sk in CONCEPTS:
        rows.append({"category": cat, "tier": tier, "en": en, "modern_zh": mod, "wenyan": wy,
                     "image_src": image_src(en), "sound_src": sound_src(sk)})
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    import collections
    cats = collections.Counter(r["category"] for r in rows)
    print(f"Layer-0 inventory: {len(rows)} concepts across {len(cats)} categories -> {out}")
    print("  by category:", dict(cats))
    img = sum(1 for r in rows if r["image_src"].startswith("open_images"))
    snd = sum(1 for r in rows if r["sound_src"] and r["sound_src"].startswith("esc50"))
    spk = sum(1 for r in rows if r["sound_src"] == "common_voice")
    print(f"  media coverage: {img} have Open-Images image · {snd} have ESC-50 sound · {spk} speech · "
          f"{len(rows)-img} need Wikimedia image")
    wy_diff = sum(1 for r in rows if r["wenyan"] != r["modern_zh"])
    print(f"  文言≠modern (the vocabulary lesson): {wy_diff}/{len(rows)} concepts")


if __name__ == "__main__":
    raise SystemExit(main())
