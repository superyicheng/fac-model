#!/usr/bin/env python3
"""
kda.py — Kimi Delta Attention: a gated delta-rule linear attention layer.

WHY THIS IS HERE, and why it is not a bolt-on.

Our 8-frame materials produce 2,051-token sequences (8 x 256 visual codes + control + text). Frame
0's codes sit ~1,800 tokens from frame 7's. That is squarely the regime where attention is measured
to fail: "lost in the middle" reports >30% accuracy loss for mid-context material across six model
families, and every frontier model degrades with length. The cause is architectural — RoPE's
long-term decay lowers attention between distant pairs and softmax concentrates what is left on
primacy/recency. Training does not fix it; pretraining under cross-entropy is what CREATES the
U-shape. Our own Model A data reproduces it exactly (English documents 50% vs sentences 83%).

So the 8-frame decision creates a problem, and KDA is the published answer to it. But there is a
second reason, and it is the one that makes this cooperation rather than stacking:

    THE DELTA RULE IS A WORLD-STATE UPDATE.

        S <- S + beta * (v - S k) k^T

    The written quantity is (v - S k): the difference between the true value and what memory
    ALREADY PREDICTS for key k. That is predictive coding — the same principle the old architecture
    expressed with a precision-weighted error head. A world model wants exactly this: carry a state,
    predict from it, correct by the error.

    And the gate is CHANNEL-WISE, so each feature decays at its own rate. That is the cat-and-leaves
    problem in structural form: the cat's identity must persist across frames while the leaves'
    positions churn. One scalar gate cannot express that; a per-channel gate can.

HYBRID, NOT PURE. Kimi Linear interleaves 3 KDA layers to 1 full-attention layer. Linear state is a
fixed-size summary and cannot do exact recall; the full-attention layers keep that. We follow the
same ratio rather than inventing one.

CHUNKED EXECUTION. The recurrence is sequential per token, which at 2,078 tokens is unusable in a
Python loop. We process in chunks: within a chunk, queries read the chunk-start state plus a causal
intra-chunk term; between chunks, the state is carried. This is the standard chunkwise form and
makes the sequential depth len/chunk instead of len.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class KDA(nn.Module):
    def __init__(self, dim, heads, chunk=64, drop=0.0):
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh, self.chunk = heads, dim // heads, chunk
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        # beta: how strongly to write this token's correction (scalar per head)
        self.beta = nn.Linear(dim, heads, bias=True)
        # alpha: CHANNEL-WISE decay, one gate per value dimension per head
        self.alpha = nn.Linear(dim, dim, bias=True)
        # DECAY INIT MUST BE SET AGAINST SEQUENCE LENGTH, not "close to 1" by eye.
        # sigmoid(2)=0.881 looks like mild decay; over our 2,078-token sequences it retains
        # 0.881^2078 ~ 1e-115, i.e. the state is gone after ~50 tokens and the layer added for LONG
        # context forgets faster than the attention it replaces. Measured retention at init:
        #     bias 2 -> 1.7e-14 after 250 tokens      bias 7 -> 0.80 after 250, 0.15 after 2078
        # 7.0 keeps information across a whole 8-frame trajectory while still letting the gate
        # LEARN to forget per channel, which is the point of channel-wise decay.
        nn.init.constant_(self.alpha.bias, 7.0)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        """Exact per-token recurrence.

        NO CHUNKED APPROXIMATION. A first version read the chunk-start state and added a plain
        linear-attention term inside each chunk. Validated against a reference recurrence it was
        not an approximation but a different function (relative error 1.73) — the intra-chunk term
        used raw v with no decay and no error correction, which is not the delta rule. Chunking also
        bought nothing here: the state update is per-token regardless, so the inner loop dominates
        and the exact form costs the same 0.12 s at T=2078.

        INDEX CONVENTION, which the same validation caught: the state is built as S[d,e] = err[d]k[e],
        mapping KEY index e to VALUE index d. Reading must therefore contract q against e (the last
        axis). Writing `q @ S` contracts against d instead and silently computes the transpose.
        """
        B, T, D = x.shape
        H, Dh = self.h, self.dh

        def split(t):
            return t.view(B, T, H, Dh).transpose(1, 2)          # (B,H,T,Dh)

        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        beta = torch.sigmoid(self.beta(x)).transpose(1, 2).unsqueeze(-1)      # (B,H,T,1)
        alpha = torch.sigmoid(self.alpha(x)).view(B, T, H, Dh).transpose(1, 2)

        S = x.new_zeros(B, H, Dh, Dh)     # S[d,e]: key index e -> value index d
        out = []
        for t in range(T):
            # READ the state as it stands BEFORE this token is written (strict causality)
            out.append(torch.einsum("bhde,bhe->bhd", S, q[:, :, t]))
            ki, vi = k[:, :, t], v[:, :, t]
            pred = torch.einsum("bhde,bhe->bhd", S, ki)         # what memory predicts for this key
            err = vi - pred                                     # the DELTA: predictive-coding error
            S = S * alpha[:, :, t].unsqueeze(-1)                # channel-wise decay (per value dim)
            S = S + beta[:, :, t:t + 1] * torch.einsum("bhd,bhe->bhde", err, ki)

        y = torch.stack(out, 2).transpose(1, 2).reshape(B, T, D)
        return self.drop(self.o(y))
