"""Quick static head-to-head: my (Claude) 文言文 vs. Baidu 文言文 mode, scored by the
documented-grammar rule engine (rules.py). Baidu outputs captured from fanyi.baidu.com 2026-07-10.

This checks only the S (authenticity) layer. The full 3-layer evaluation of Model A (incl. A
meaning-adequacy and G register) is in evaluate_model.py.
"""
from rules import evaluate_rules

cases = [
    {
        "name": "narrative",
        "source": "他推开门，看见桌上放着一封信，心里突然感到一阵不安。",
        "claude": "推户而入，见几上置一书，心忽惕然不宁。",
        "baidu":  "启户，见桌上放一信，意忽不自安。",
    },
    {
        "name": "AI / abstract",
        "source": "人工智能正在迅速改变世界，它能从海量数据中学习，并像人一样思考、创造。",
        "claude": "人工智能倏忽易世；能括浩繁之数以自学，拟人而思，且能创制。",
        "baidu":  "徒智始速变世，能从海量立中学者，并如人思之，作而成之。",
    },
]

for c in cases:
    print("=" * 80)
    print(f"[{c['name']}]  source: {c['source']}")
    for sys_name in ("claude", "baidu"):
        v = evaluate_rules(c[sys_name])
        print(f"  {sys_name:7s}: {c[sys_name]}")
        print(f"           PASS={v.passed}  score={v.score}  fw={v.features['fw_density']}  "
              f"patterns={list(v.patterns) or '—'}  register={v.register['register_guess']}"
              + (f"  HARD_FAILS={v.hard_fails}" if v.hard_fails else ""))
