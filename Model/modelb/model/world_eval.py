#!/usr/bin/env python3
"""
world_eval.py — measure whether the WORLD MODEL works, separately from whether the tokens are right.

WHY THIS EXISTS. Every judgement we have made about the latent world-model term was made from token
loss — i.e. from how well it helped the model NAME things. That is the wrong instrument, and it
produced a wrong conclusion: at 600 steps and the wrong model size, `lat_w=0` looked 1.9% better
than `lat_w=1` and I reported that the world-model term HURTS. Re-run at the correct size, correct
length and correct LR scaling, the gap is 0.5% — a tie. The term was never hurting; the measurement
was.

Token loss remains the HEADLINE metric: predicting the right future tokens is the actual output, and
it is what makes this comparable to any other model. But it cannot tell us whether the world model
predicts *states* well, and a world model that never improves the tokens is a component we cannot
justify. So we measure both, and the state metrics explain movement in the token metric.

THE FOUR NUMBERS, and why each is needed:

  pred_vs_true   cos(predicted next state, actual next state)
                 — raw predictive quality. Meaningless on its own: representations of frames from
                   the same dataset are broadly similar, so this is high even for a broken model.

  pred_vs_other  cos(predicted next state, a DIFFERENT clip's next state)
                 — the CHANCE floor. Phase 0.2 established this control is essential: at token level
                   within-clip and cross-clip were indistinguishable (99.8% vs 100.0%) and only the
                   control revealed it.

  copy_vs_true   cos(CURRENT state, actual next state)
                 — the "nothing changes" baseline, and the one that actually matters. A model can
                   score high on pred_vs_true by learning the identity function. If prediction does
                   not beat copying, the model has learned no dynamics at all.

  world_gain     pred_vs_true − copy_vs_true
                 — THE number. Positive means the model predicts CHANGE, not just persistence.
                   This is the world-model analogue of `action_gain`, and it is deliberately built
                   as a difference against a baseline for the same reason: an absolute score with no
                   baseline is how `action_gain = 0` hid for months behind a plausible-looking loss.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def world_metrics(model, clips, make_batch, tok, args, dev, rng, ema=None, rounds=8):
    """Returns dict of state-prediction metrics on held-out clips."""
    model.eval()
    tgt_model = ema if ema is not None else model
    acc = {"pred_vs_true": 0.0, "pred_vs_other": 0.0, "copy_vs_true": 0.0, "slot_sim": 0.0}
    n = 0
    for _ in range(rounds):
        bt = make_batch(clips, min(64, len(clips)), args.res, dev, rng,
                        args.layer1, tok, args.plen, None)
        a, b = bt[0], bt[1]
        cur = F.normalize(model(a, None)["state"], dim=-1)
        nxt = F.normalize(tgt_model(b, None)["state"], dim=-1)
        pred = F.normalize(model.pred_head(model(a, None)["state"]), dim=-1)

        # roll the batch by one so every prediction is scored against a DIFFERENT clip's future
        other = torch.roll(nxt, 1, dims=0)

        # SLOT BINDING — the precondition for slot-level actions to mean anything. If every slot
        # learns the same representation, "condition per slot" is just "condition globally" with
        # extra steps. Mean pairwise cosine between slots within a sample: ~1.0 means degenerate,
        # lower means the slots have specialised.
        sl = F.normalize(model(a, None)["slots"], dim=-1)         # (B,K,D)
        sim = torch.einsum("bkd,bjd->bkj", sl, sl)
        K = sl.size(1)
        off = ~torch.eye(K, dtype=torch.bool, device=sl.device)
        acc["slot_sim"] = acc.get("slot_sim", 0.0) + sim[:, off].mean().item()

        acc["pred_vs_true"] += F.cosine_similarity(pred, nxt).mean().item()
        acc["pred_vs_other"] += F.cosine_similarity(pred, other).mean().item()
        acc["copy_vs_true"] += F.cosine_similarity(cur, nxt).mean().item()
        n += 1
    model.train()
    out = {k: v / max(1, n) for k, v in acc.items()}
    out["world_gain"] = out["pred_vs_true"] - out["copy_vs_true"]
    out["above_chance"] = out["pred_vs_true"] - out["pred_vs_other"]
    return out


def format_world(m):
    return (f"pred/true {m['pred_vs_true']:+.4f}  copy/true {m['copy_vs_true']:+.4f}  "
            f"chance {m['pred_vs_other']:+.4f} | WORLD_GAIN {m['world_gain']:+.4f}  "
            f"above_chance {m['above_chance']:+.4f}  slot_sim {m.get('slot_sim', 0):.3f}")
