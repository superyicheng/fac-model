#!/usr/bin/env python3
"""
predictive_world_model.py — Model B v2. One predictive hierarchy.

Implements ARCHITECTURE_V2.md. The design goal is NOT Layer-0 accuracy; it is an architecture
whose ceiling is unlimited — able to grow into correct, creative, complex thought.

THE ONE OBJECTIVE (predictive coding, not two losses bolted together)
    sequence:  [percept latents] … [state latent] … 文 言 之 字 …
               └─ fast, concrete ─────────────► slow, abstract ─┘
    task:      predict THE NEXT ELEMENT, whatever kind it is
                 · next latent → in REPRESENTATION space (JEPA-style, never pixels)
                 · next token  → cross-entropy over 文言+math
    Same autoregressive step; only the output head differs. Because world-state latents sit in
    the SAME stream as 文言 tokens, "what happens next in the world" and "what character comes
    next" are one operation at two time-scales — language is a LEVEL of the hierarchy, not a
    module attached to a vision model.

WHY NOT "name the concept": naming saturates (63 concepts → no more signal) and forces an
objective switch to grow. Next-token conditioned on percept is the SAME objective at Layer 0
(one char), Layer 1 (phrase), Layer 3 (sentence), Layer 10 (a proof). Naming becomes a PROBE.

THE THREE PROPERTIES THAT FLUENCY ALONE NEVER GIVES
    correctness  — predict the world-state and check it against what actually happened
                   (token prediction teaches what is PLAUSIBLE; this teaches what is TRUE)
    creativity   — entity-factored slots: you cannot recombine what was never separated
    complex thought — `ponder` steps: recur on the latent before emitting. More compute on hard
                   inputs, none on easy ones. A fixed-depth pass has a hard reasoning ceiling.

PRIMARY METRIC: the scaling-law slope. Train ≥3 sizes on identical data, fit loss ≈ a·N^-α.
A clean power law means the design will grow; a bend exposes a bottleneck now, while cheap.

  python3 predictive_world_model.py            # smoke: all heads + a scaling-law dry run
"""
import json, math, os
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB = os.path.join(HERE, "..", "tokenizer", "vocab.json")

MOD_PATCH, MOD_SLOT, MOD_FIELD, MOD_STATE, MOD_TEXT = 0, 1, 2, 3, 4
N_MOD = 5

# Control tokens live IN the vocabulary, so "what to emit next" is itself a prediction:
#   <obs> → attend/emit a percept   <say> → emit 文言   <think> → recur silently   <act> → an action
# This is the Chameleon/Gemini-style fix for modality routing. Without it the model can only
# continue whatever modality it was given; with it, either input can produce either output —
# which is what a brain does (a sight evokes a word; a word evokes an expected sight).
CTRL = ["<obs>", "<say>", "<think>", "<act>"]


class Block(nn.Module):
    def __init__(self, dim, heads, mlp=4.0):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        h = int(dim * mlp)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x, mask=None):
        y = self.n1(x)
        x = x + self.attn(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class PredictiveWorldModel(nn.Module):
    def __init__(self, vocab, dim=384, depth=6, heads=6, n_slots=12, n_field=16,
                 patch=8, img=64, max_text=64, ponder=0, n_act=8, slot_compete=False,
                 slot_rand=False, slot_update="gru"):
        super().__init__()
        self.dim, self.K, self.N = dim, n_slots, n_field
        self.slot_compete = bool(slot_compete)
        self.slot_compete_mode = slot_compete if isinstance(slot_compete, str) else "patches"
        self.slot_rand = slot_rand
        self.slot_update = slot_update
        self.patch, self.img, self.ponder = patch, img, ponder
        self.n_patch = (img // patch) ** 2

        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        self.slot_tok = nn.Parameter(torch.randn(n_slots, dim) * .02)   # nameable entities
        self.field_tok = nn.Parameter(torch.randn(n_field, dim) * .02)  # continuous space
        self.state_tok = nn.Parameter(torch.randn(1, dim) * .02)        # the abstract summary
        self.text_embed = nn.Embedding(vocab, dim)
        self.mod = nn.Embedding(N_MOD, dim)
        self.pos_patch = nn.Parameter(torch.randn(1, self.n_patch, dim) * .02)
        self.pos_text = nn.Parameter(torch.randn(1, max_text, dim) * .02)

        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        # ---- INSERTABLE MEMORY (harness-owned knowledge, per the memory design) ----
        # The core model holds procedural/"muscle" memory and language in its weights. Factual
        # knowledge CHANGES, so it lives OUTSIDE, in adapters that can be inserted, swapped and
        # updated per use-case. The residual stream is the natural interface: an adapter is a
        # zero-initialized side-branch after any block, so inserting one is a no-op until trained
        # and removing one restores the base model exactly.
        self.adapters = nn.ModuleDict()     # name -> ModuleList aligned to blocks

        self.ponder_block = Block(dim, heads)          # variable-depth thinking

        self.lm_head = nn.Linear(dim, vocab)           # next TOKEN
        self.pred_head = nn.Sequential(                # next LATENT (representation space)
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        # PRECISION head: predicts how RELIABLE each latent dimension's prediction should be.
        # Predictive coding weights every error by precision (inverse variance). Without this the
        # model is punished for failing to predict genuinely unpredictable things (leaves blowing
        # behind a cat) and wastes capacity on noise. With it, it learns "this is unpredictable,
        # ignore it" while keeping HIGH precision on what matters (the cat) — so when something
        # must be tracked, its error still counts fully. Precision IS attention.
        self.logvar_head = nn.Linear(dim, dim)

        # ---- AGENCY: latent action model (the cerebellum's forward model) ----
        # A passive observer learns CORRELATION; causality is learned by INTERVENING. We have no
        # action labels, but we can recover them: an INVERSE DYNAMICS model infers "what was done"
        # between two frames, and a FORWARD model predicts the next state from (state, action).
        # Factoring change into an explicit action variable is what turns "these frames follow
        # each other" into "this act caused that outcome" (Genie / LAPO). SSv2 is ideal — every
        # clip is a hand acting on an object (推/落/投/置), so the action IS the content.
        # 8 was right for UNSUPERVISED latent codes (a small discrete bottleneck the model invents).
        # With real labels the vocabulary is the actual 文言 action set (~45 verbs across
        # epic/ssv2/kinetics), so this has to be settable or supervised training cannot index it.
        self.n_act = n_act
        self.inverse_dyn = nn.Sequential(                         # (s_t, s_t+1) -> action logits
            nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, self.n_act))
        self.act_embed = nn.Embedding(self.n_act, dim)
        # PROBE: predict the action from the CURRENT state only (no future frame). If this is as
        # accurate as inverse dynamics, which sees (s_t, s_t+1), then the action is a deterministic
        # function of the present scene and carries no information about the transition — which
        # would explain action_gain == 0 as a property of the DATA, not a flaw in the model.
        self.act_from_state = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, self.n_act))
        # Forward model predicts the DELTA, not the absolute next state. Predicting s_{t+1}
        # directly lets the model ignore the action entirely (s_t alone is a good predictor —
        # measured: action term contributed 0.004, i.e. nothing). Predicting the CHANGE makes the
        # action the only thing that can explain it.
        self.forward_dyn = nn.Sequential(                         # (s_t, action) -> Δ
            nn.Linear(dim * 2, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.forward_null = nn.Sequential(                        # (s_t) -> Δ   [baseline]
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.geom_head = nn.Linear(dim, 9)             # slot geometry (math channel)

        # SLOT REFINEMENT LAYER.
        # NAMED FROM THE MEASUREMENT, not from the intent. This was added as "slot competition"
        # (softmax over slots, Locatello et al. 2020). Ablated at equal parameters:
        #     no block          above_chance +0.1158, slot_sim 0.906
        #     softmax over SLOTS   (competition)  +0.1335, slot_sim 0.999
        #     softmax over PATCHES (plain x-attn) +0.1488, slot_sim 1.000
        # Plain cross-attention BEATS competition, so the gain comes from the extra patch->slot
        # read and the GRU update, not from slots competing. Default is therefore "patches".
        # Measured: without it, mean pairwise cosine between slots is 0.98 — six slots all learning
        # the same thing. That is why per-slot action conditioning changed nothing; "per slot" was
        # "global, six times". Plain transformer attention normalises over KEYS, so every slot may
        # independently attend to the whole scene and nothing pushes them apart. Slot Attention
        # normalises over SLOTS instead, so patches are a contested resource: a patch attended by
        # one slot is unavailable to the others, which is what forces specialisation.
        self.slot_q = nn.Linear(dim, dim, bias=False)
        self.slot_k = nn.Linear(dim, dim, bias=False)
        self.slot_v = nn.Linear(dim, dim, bias=False)
        self.slot_norm = nn.LayerNorm(dim)
        self.slot_gru = nn.GRUCell(dim, dim)
        # DELTA-RULE SLOT UPDATE (Kimi Delta Attention / Gated DeltaNet form).
        # The ablation showed the refinement block's gain comes from "read the percept, then gate
        # how much to write into the slot state" — i.e. it is a STATE UPDATE RULE, and the GRU is a
        # generic version of one. KDA is the principled version: write the DELTA (read - stored)
        # rather than the raw read, and gate it CHANNEL-WISE so each feature decays at its own rate.
        # Channel-wise decay is also the cat-and-leaves problem: object identity must persist while
        # positions churn, which one scalar gate cannot express. Writing the error rather than the
        # value is the same predictive-coding principle already used by the precision head.
        self.slot_delta_gate = nn.Linear(dim * 2, dim)
        # PER-SLOT FUTURE PREDICTION — a JEPA-compatible binding pressure.
        # Slot Attention makes slots specialise via a per-slot DECODER: each slot must reconstruct
        # a region, so covering the same region twice is wasted capacity. We reject pixel
        # reconstruction by design, which is why competition and random init both failed to bind
        # anything (measured slot_sim 0.90-1.00 in every variant).
        # The substitute: make each slot individually accountable for predicting ITS OWN future
        # representation. A slot that duplicates another contributes no prediction the other does
        # not already make, so duplication stops being free — the same economic pressure as the
        # decoder, but in representation space rather than pixel space.
        self.slot_pred = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        # RANDOM PER-SAMPLE SLOT INIT. `slot_tok` is one shared parameter, so every input starts
        # from the SAME K vectors; identical slots then receive identical gradients and can never
        # differentiate, whatever the attention does. Locatello et al. sample slots from a learned
        # Gaussian per input precisely to break that symmetry. Measured slot_sim 0.90-1.00 without
        # it — the slots were never going to bind.
        self.slot_logsigma = nn.Parameter(torch.zeros(n_slots, dim) - 2.0)

        # ---- initialization (a real gap vs. production training recipes) ----
        # Residual-scaled init: without dividing the output projections by sqrt(2*depth), the
        # residual stream's variance grows with depth and deep models train unstably. This is
        # standard in every serious LM codebase and costs nothing.
        self.apply(self._init)
        for n, prm in self.named_parameters():
            if n.endswith("mlp.2.weight") or n.endswith("out_proj.weight"):
                nn.init.normal_(prm, std=0.02 / math.sqrt(2 * depth))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def add_memory(self, name, rank=16, at=None):
        """Insert a knowledge module. Zero-init => identity at insertion time."""
        at = at if at is not None else list(range(len(self.blocks)))
        mods = nn.ModuleList()
        for i in range(len(self.blocks)):
            if i in at:
                down = nn.Linear(self.dim, rank, bias=False)
                up = nn.Linear(rank, self.dim, bias=False)
                nn.init.zeros_(up.weight)                  # identity at init
                mods.append(nn.Sequential(down, nn.GELU(), up))
            else:
                mods.append(nn.Identity())
        self.adapters[name] = mods
        return self


    # ---------- one mixed sequence ----------
    def _percept(self, img):
        B = img.size(0)
        p = self.patch_embed(img).flatten(2).transpose(1, 2) + self.pos_patch + self.mod.weight[MOD_PATCH]
        s = self.slot_tok.unsqueeze(0).expand(B, -1, -1) + self.mod.weight[MOD_SLOT]
        f = self.field_tok.unsqueeze(0).expand(B, -1, -1) + self.mod.weight[MOD_FIELD]
        if self.slot_rand and self.training:
            s = s + torch.randn_like(s) * self.slot_logsigma.exp().unsqueeze(0)
        st = self.state_tok.unsqueeze(0).expand(B, -1, -1) + self.mod.weight[MOD_STATE]
        return torch.cat([p, s, f, st], 1)

    def _compete(self, slots, patches):
        """One round of Slot Attention: softmax over SLOTS, so slots compete for patches."""
        q = self.slot_q(self.slot_norm(slots))                 # (B,K,D)
        k = self.slot_k(patches)                               # (B,P,D)
        v = self.slot_v(patches)
        logits = torch.einsum("bkd,bpd->bkp", q, k) * (self.dim ** -0.5)
        # dim=1 -> softmax over SLOTS (competition). dim=-1 -> over PATCHES (ordinary
        # cross-attention, no competition). The flag exists to ATTRIBUTE the measured gain: the
        # block adds competition AND an extra patch->slot read AND a GRU update at once, so without
        # this ablation "competition helped" is an untested story about which of the three did it.
        attn = logits.softmax(dim=1 if self.slot_compete_mode == "slots" else -1)
        attn = attn / (attn.sum(-1, keepdim=True) + 1e-8)      # renormalise per slot
        read = torch.einsum("bkp,bpd->bkd", attn, v)
        B, K, D = slots.shape
        if self.slot_update == "delta":
            g = torch.sigmoid(self.slot_delta_gate(torch.cat([slots, read], -1)))   # (B,K,D)
            return slots + g * (read - slots)          # gated error correction, per channel
        return self.slot_gru(read.reshape(-1, D), slots.reshape(-1, D)).view(B, K, D)

    def forward(self, img=None, tokens=None):
        parts, n_perc = [], 0
        if img is not None:
            z = self._percept(img); parts.append(z); n_perc = z.size(1)
        if tokens is not None:
            t = self.text_embed(tokens) + self.pos_text[:, :tokens.size(1)] + self.mod.weight[MOD_TEXT]
            parts.append(t)
        x = torch.cat(parts, 1)
        T = x.size(1)
        mask = None
        if tokens is not None:
            mask = torch.zeros(T, T, device=x.device, dtype=torch.bool)
            nt = tokens.size(1)
            mask[n_perc:, n_perc:] = torch.ones(nt, nt, device=x.device, dtype=torch.bool).triu(1)
            # PERCEPT MUST NOT SEE THE TEXT. Without this the state latent can copy the answer
            # straight out of the label tokens, making grounding and next-latent prediction
            # trivial in training and worthless at inference (where no label exists).
            # Percept: bidirectional among itself. Text: causal, and may read the percept.
            mask[:n_perc, n_perc:] = True
        for i, b in enumerate(self.blocks):
            x = b(x, mask)
            for mods in self.adapters.values():            # inserted memory, if any
                m = mods[i]
                if not isinstance(m, nn.Identity):
                    x = x + m(x)
        for _ in range(self.ponder):                  # think longer before answering
            x = self.ponder_block(x, mask)
        x = self.norm(x)
        out = {"n_perc": n_perc}
        if img is not None:
            i = self.n_patch
            out["patches"] = x[:, :i]
            out["slots"] = x[:, i:i + self.K]
            if self.slot_compete:
                out["slots"] = self._compete(out["slots"], out["patches"])
            out["field"] = x[:, i + self.K:i + self.K + self.N]
            out["state"] = x[:, i + self.K + self.N]
            out["slot_geom"] = self.geom_head(out["slots"])
        if tokens is not None:
            out["text"] = x[:, n_perc:]
            out["logits"] = self.lm_head(out["text"])
        return out

    # ---------- the single objective, at two scales ----------
    def losses(self, img_t, img_next, tokens, pad_id, target_encoder=None, use_action=False,
               lat_w=1.0, action_ids=None, slot_action=False, slot_pred_w=0.0):
        """next-element prediction: next LATENT (representation space) + next TOKEN."""
        o = self(img_t, tokens)
        # (a) next TOKEN — language level of the hierarchy
        lm = F.cross_entropy(o["logits"][:, :-1].reshape(-1, o["logits"].size(-1)),
                             tokens[:, 1:].reshape(-1), ignore_index=pad_id)
        # (b) next LATENT — world level. JEPA-style: predict the TARGET ENCODER's representation
        #     of the future frame, never its pixels. An EMA target avoids collapse.
        with torch.no_grad():
            tgt_model = target_encoder if target_encoder is not None else self
            tgt_out = tgt_model(img_next, None)
            tgt = F.normalize(tgt_out["state"], dim=-1)
        pred = F.normalize(self.pred_head(o["state"]), dim=-1)
        logvar = self.logvar_head(o["state"]).clamp(-2, 4)   # bounded precision: cannot
        # purchase loss by declaring certainty; the range still spans 55x in weight.
        # precision-weighted error: exp(-logvar)*err^2 + logvar
        #   high precision (low var) -> error counts fully   (the cat: must be right)
        #   low precision (high var) -> error discounted, but paying `logvar` stops the model
        #                               from declaring EVERYTHING unpredictable (the leaves)
        err = (pred - tgt) ** 2
        lat = (torch.exp(-logvar) * err + logvar).mean()

        # ---- ANTI-COLLAPSE (VICReg-style variance + covariance) ----
        # Without this the model discovers the degenerate optimum: emit a CONSTANT latent so the
        # prediction error is ~0, then declare maximum precision. Measured exactly that — logvar
        # pinned at its floor, precision 403, action term dead. An EMA target alone does not stop
        # it. Two explicit terms fix it:
        #   variance   — every latent dimension must vary across the batch (std >= 1)
        #   covariance — dimensions must not duplicate each other (decorrelate off-diagonals)
        z = o["state"]
        z = z - z.mean(0, keepdim=True)
        std = torch.sqrt(z.var(0) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        B, D = z.shape
        cov = (z.T @ z) / max(1, B - 1)
        cov_loss = (cov.pow(2).sum() - cov.pow(2).diagonal().sum()) / D
        lat = lat + 2.0 * var_loss + 0.05 * cov_loss

        # ---- PER-SLOT FUTURE PREDICTION (binding pressure) ----
        slot_loss = lat.new_zeros(())
        if slot_pred_w > 0 and "slots" in o:
            s_now = F.normalize(o["slots"], dim=-1)                     # (B,K,D)
            s_fut = F.normalize(tgt_out["slots"], dim=-1)               # (B,K,D)
            s_hat = F.normalize(self.slot_pred(o["slots"]), dim=-1)
            slot_loss = (1.0 - F.cosine_similarity(s_hat, s_fut, dim=-1)).mean()
            # decorrelate slots so "all slots predict the scene mean" is not the easy optimum
            z = s_now - s_now.mean(1, keepdim=True)
            g = torch.einsum("bkd,bjd->bkj", F.normalize(z, dim=-1), F.normalize(z, dim=-1))
            K = s_now.size(1)
            eye = torch.eye(K, device=z.device, dtype=torch.bool)
            slot_loss = slot_loss + 0.5 * g[:, ~eye].pow(2).mean()

        # ---- ACTION-CONDITIONED prediction (agency / causality) ----
        # 1) infer WHAT WAS DONE between the two states (inverse dynamics, no labels needed)
        s_t = F.normalize(o["state"], dim=-1)
        delta = tgt - s_t                                           # what actually changed
        a_logits = self.inverse_dyn(torch.cat([s_t, tgt], -1))
        if action_ids is not None:
            # SUPERVISED ACTION. `action_gain = 0.0000` was measured with the action INFERRED from
            # passive video, which V-JEPA 2 indicates is not recoverable unsupervised at our scale.
            # 12,338 of 13,704 clips now carry a ground-truth action label, so the action can simply
            # be given. The inverse-dynamics head is still trained (cross-entropy against the label)
            # so it remains usable where labels are absent, but the forward model is conditioned on
            # the TRUE action — which is what actually tests whether actions help prediction.
            a_emb = self.act_embed(action_ids)
            a_soft = F.one_hot(action_ids, self.act_embed.num_embeddings).float()
            inv_loss = F.cross_entropy(a_logits, action_ids)
            pri_logits = self.act_from_state(o["state"])
            inv_loss = inv_loss + F.cross_entropy(pri_logits, action_ids)
        else:
            a_soft = F.gumbel_softmax(a_logits, tau=1.0, hard=True)  # discrete, differentiable
            a_emb = a_soft @ self.act_embed.weight
            inv_loss = a_logits.new_zeros(())
        # 2) predict the CHANGE from (state, action) — cerebellum-style forward model.
        #
        # SLOT-LEVEL vs GLOBAL. `action_gain` read 0.0000 for the whole project, and supervision did
        # not fix it (with true labels: gain +0.000028, while the inverse model recovered the label
        # at 7x chance — so the label IS informative, it just explains nothing about the global
        # delta). The reason is structural and was predicted in this file's own comments: an action
        # acts on ONE OBJECT, while the global state vector is dominated by camera motion,
        # background and lighting. 取 changes the cup, not the kitchen.
        #
        # So condition per SLOT. The slots already exist in forward(); the action pathway simply
        # never used them. The dynamics heads are Linear stacks, so they broadcast over (B,K,D)
        # with no new parameters — this is a re-wiring, not a bigger model.
        if slot_action and "slots" in o:
            s_unit = F.normalize(o["slots"], dim=-1)                      # (B,K,D)
            t_unit = F.normalize(tgt_out["slots"], dim=-1)                # (B,K,D)
            d_target = t_unit - s_unit
            a_broadcast = a_emb.unsqueeze(1).expand(-1, s_unit.size(1), -1)
            d_pred = self.forward_dyn(torch.cat([s_unit, a_broadcast], -1))
            d_null = self.forward_null(s_unit.detach())
        else:
            d_pred = self.forward_dyn(torch.cat([s_t, a_emb], -1))
            d_null = self.forward_null(s_t.detach())
            d_target = delta
        act_err = F.smooth_l1_loss(d_pred, d_target)
        # 3) BASELINE: predict the change from the state ALONE. The action is only meaningful if
        #    it beats this. Reported as `action_gain`; if it hovers at 0 the action is decorative.
        with torch.no_grad():
            pass
        null_err = F.smooth_l1_loss(d_null, d_target.detach())

        # ---- DIAGNOSTICS FOR action_gain == 0 ----------------------------------------------
        # action_gain = null_err - act_err has read EXACTLY 0.0000 across supervised/unsupervised,
        # global/slot, bound/unbound slots. A difference that never moves under changes that should
        # matter usually means both branches sit on the same floor, not that the action is useless.
        # Three probes separate the hypotheses:
        #   trivial_err  — smooth_l1(0, delta): the error from predicting NO CHANGE at all. If
        #                  null_err ~= trivial_err then the forward model predicts nothing and the
        #                  gain is comparing two non-predictors; the task is dead, not the action.
        #   shuf_err     — act_err with the action labels SHUFFLED across the batch. If this equals
        #                  act_err, the action is being ignored (plumbing bug or dead embedding).
        #   act_grad     — L2 norm of the gradient reaching act_embed. Zero means it is not trained.
        with torch.no_grad():
            trivial_err = F.smooth_l1_loss(torch.zeros_like(d_target), d_target)
            if action_ids is not None:
                sh = action_ids[torch.randperm(action_ids.size(0), device=action_ids.device)]
                a_sh = self.act_embed(sh)
                if slot_action and "slots" in o:
                    a_sh = a_sh.unsqueeze(1).expand(-1, d_pred.size(1), -1)
                    inp = torch.cat([F.normalize(o["slots"], dim=-1), a_sh], -1)
                else:
                    inp = torch.cat([s_t, a_sh], -1)
                shuf_err = F.smooth_l1_loss(self.forward_dyn(inp), d_target)
            else:
                shuf_err = act_err.detach()
        # entropy bonus keeps the action code from collapsing to one symbol
        p = a_logits.softmax(-1).mean(0)
        act_loss = act_err + null_err + 0.1 * (p * p.clamp_min(1e-8).log()).sum() + inv_loss

        # ACTION IS OPT-IN AND OFF BY DEFAULT. Measured action_gain = 0.0000 on real SSv2 data:
        # the inferred action explains nothing that the state alone does not. Shipping a component
        # that provably contributes nothing only adds noise and compute, so it stays behind a flag
        # until it earns its place. LIKELY CAUSE: our action is inferred from the single GLOBAL
        # state vector, but real actions act on PARTICULAR OBJECTS — the fix to try next is
        # slot-level actions (infer per-slot change, predict per-slot delta), which is also how
        # SSv2 is structured (a hand acts on one object).
        # lat_w weights the auxiliary latent-prediction term. TIWM (arXiv 2511.05540) reports
        # that adding an auxiliary reconstruction loss to a task objective DEGRADES planning
        # (ADE 0.382 -> 0.492) — the auxiliary competes with the task gradient. Our latent term is
        # the analogous auxiliary, so it must be testable at 0. Keep the knob, decide by measurement.
        total = lm + lat_w * lat + slot_pred_w * slot_loss + (act_loss if use_action else 0.0)
        return total, {"lm": lm.item(), "latent": lat.item(),
                       "action": float(act_loss.detach()),
                       "action_gain": float((null_err - act_err).detach()),   # >0 = action helps
                       "mean_precision": float(torch.exp(-logvar).mean().detach()),
                       "slot_loss": float(slot_loss.detach()),
                "trivial_err": float(trivial_err), "act_err": float(act_err.detach()),
                "null_err": float(null_err.detach()), "shuf_err": float(shuf_err),
                "action_usage": int(a_soft.argmax(-1).unique().numel()),
                "inv_acc": float((a_logits.argmax(-1) == action_ids).float().mean().detach())
                           if action_ids is not None else 0.0,
                "prior_acc": float((self.act_from_state(o["state"]).argmax(-1) == action_ids)
                                   .float().mean().detach()) if action_ids is not None else 0.0}

    def state_from_text(self, tokens):
        """LANGUAGE -> world-state. The inverse of describing a scene: reading 文言 should
        instantiate the same Z that seeing the scene would. Needed for cycle-consistency
        evaluation (GenCeption-style), and it is the direction that makes grounding bidirectional
        rather than one-way captioning."""
        t = self.text_embed(tokens) + self.pos_text[:, :tokens.size(1)] + self.mod.weight[MOD_TEXT]
        st = self.state_tok.unsqueeze(0).expand(t.size(0), -1, -1) + self.mod.weight[MOD_STATE]
        x = torch.cat([st, t], 1)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)[:, 0]

    @torch.no_grad()
    def cycle_drift(self, img, bos, eos, maxlen=8, rounds=2):
        """GenCeption-style, adapted. Their benchmark measures semantic drift through
        image->describe->regenerate cycles with NO labels. We cannot synthesize images, but the
        same drift is measurable in latent space, which needs no annotation either:

            image -> Z0 -> 文言 -> Z1 -> 文言' -> Z2 ...

        A model whose language and world-state genuinely correspond returns to the same place;
        one that hallucinates drifts. Reported as cosine similarity per round (1.0 = no drift)
        plus token stability between successive descriptions."""
        z0 = F.normalize(self(img, None)["state"], dim=-1)
        sims, texts = [], []
        z = z0
        for _ in range(rounds):
            seq = torch.full((img.size(0), 1), bos, device=img.device, dtype=torch.long)
            for _ in range(maxlen):                      # describe from the CURRENT state
                t = self.text_embed(seq) + self.pos_text[:, :seq.size(1)] + self.mod.weight[MOD_TEXT]
                x = torch.cat([z.unsqueeze(1), t], 1)
                for b in self.blocks:
                    x = b(x)
                seq = torch.cat([seq, self.lm_head(self.norm(x))[:, -1].argmax(-1, keepdim=True)], 1)
            texts.append(seq[:, 1:])
            z = F.normalize(self.state_from_text(seq), dim=-1)      # language -> state
            sims.append(float((z0 * z).sum(-1).mean()))
        stab = None
        if len(texts) > 1:
            stab = float((texts[0][:, :maxlen] == texts[1][:, :maxlen]).float().mean())
        return {"cycle_sim": sims, "text_stability": stab}

    @torch.no_grad()
    def generate(self, img, bos, maxlen=8):
        seq = torch.full((img.size(0), 1), bos, device=img.device, dtype=torch.long)
        for _ in range(maxlen):
            seq = torch.cat([seq, self(img, seq)["logits"][:, -1].argmax(-1, keepdim=True)], 1)
        return seq


PRESETS = {   # scaling-law ladder: same design, three sizes
    # xs added 2026-08-05. Every previous run used s/m/l, i.e. 9.7M-60M parameters on a corpus that
    # Chinchilla says supports ~360K non-embedding. The flat N^(0.002) slope was measured entirely
    # inside that over-parameterised regime, so it never tested this architecture's scaling at all.
    "xs": dict(dim=128, depth=3,  heads=4,  n_slots=6,  n_field=8),
    "s":  dict(dim=256, depth=4,  heads=4,  n_slots=8,  n_field=12),
    "m":  dict(dim=384, depth=6,  heads=6,  n_slots=12, n_field=16),
    "l":  dict(dim=576, depth=10, heads=8,  n_slots=16, n_field=24),
    "xl": dict(dim=768, depth=14, heads=12, n_slots=24, n_field=32),
}


def main():
    vocab = len(json.load(open(VOCAB, encoding="utf-8")))
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[vocab] {vocab} (文言+math) | device {dev}\n")
    for name, cfg in PRESETS.items():
        m = PredictiveWorldModel(vocab, **cfg)
        print(f"  [{name:2s}] {cfg} -> {sum(p.numel() for p in m.parameters())/1e6:6.1f}M")
    print()
    m = PredictiveWorldModel(vocab, **PRESETS["m"], ponder=2).to(dev)
    a = torch.randn(4, 3, 64, 64, device=dev)
    b = torch.randn(4, 3, 64, 64, device=dev)
    tk = torch.randint(5, vocab, (4, 8), device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    for s in range(3):
        opt.zero_grad()
        loss, parts = m.losses(a, b, tk, 0)
        loss.backward(); opt.step()
        print(f"  step {s}: total={loss.item():.3f}  next-token={parts['lm']:.3f}  "
              f"next-latent={parts['latent']:.4f}")
    o = m(a, tk)
    print(f"\n[shapes] patches={tuple(o['patches'].shape)} slots={tuple(o['slots'].shape)} "
          f"field={tuple(o['field'].shape)} state={tuple(o['state'].shape)} "
          f"logits={tuple(o['logits'].shape)}")
    print("[ok] one predictive hierarchy trains: next-token + next-latent as ONE objective,")
    print("     with ponder steps for variable-depth thought.")


if __name__ == "__main__":
    main()
