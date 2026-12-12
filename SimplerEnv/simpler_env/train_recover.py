"""Training the recovery policy R: BC warm start + PPO (option: grasp, carry, place).

See the design doc "recovery_policy_R_structure_and_training.md". Key points:
    - R is an option: each closed-loop step emits the same 7-DoF action as pi (EE delta xyz+rpy + gripper),
        running "approach->descend->close gripper->lift->carry->lower->release"; no interruption, no reset, and no C evaluation inside a segment.
    - Input = text embedding(4096) + image embedding(2176, 2 stacked frames) + proprio
        (qpos-qpos_home(8) + tcp_p-tcp_home(3)); no object/container coordinates and no C.
    - Reward only at segment end: dC = C_after - C_before (with dead zone), minus segment cost lambda and failure penalty.
    - Two stages: --stage bc runs behavior cloning on dcap/bc/carrot_XX/demos/**/*.npz;
                       --stage ppo initializes from bc.pt and runs PPO with its own rollouts in ManiSkill.

Usage:
    # Stage 1: BC (offline, VLA not loaded); --carrot_idx accepts several objects for joint training,
    #   weights are saved to <out_subdir>/carrot_multi/bc.pt, text uses each sample's own object text_emb.
  CUDA_VISIBLE_DEVICES=0 python simpler_env/train_recover.py --stage bc \
    --carrot_idx 0 2 4 8 --record_dir dcap --out_subdir recover
    # Stage 2: PPO (initialized from the BC weights)
  CUDA_VISIBLE_DEVICES=0 python simpler_env/train_recover.py --stage ppo \
    --carrot_idx 0 --record_dir dcap --out_subdir recover \
    --vla_path ../openvla-7b-rlvla-rl --vla_unnorm_key bridge_orig
"""
import copy
import glob
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
import yaml

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Action scale (matching the magnitude of demo actions): xyz <=0.05 m per step, rpy <=0.25 rad, gripper +-1
ACT_SCALE = (0.05, 0.05, 0.05, 0.25, 0.25, 0.25, 1.0)


# ======================================================================================
# Capability model C (same architecture as train_capability.py, only loads a ckpt for forward passes)
#   C only takes the text-instruction embedding + image embedding (no position/orientation/geometry)
# ======================================================================================
class _CBranch(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(d_in, d_out)
        self.ln = nn.LayerNorm(d_out)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.ln(self.fc(x))))


class CapabilityNet(nn.Module):
    def __init__(self, d_text=0, d_img=0, use_text=True, use_image=True,
                 d_text_proj=64, d_img_proj=128,
                 dropout_text=0.3, dropout_img=0.4,
                 hidden=(256, 128), dropout_head=0.1):
        super().__init__()
        self.use_text, self.use_image = use_text, use_image
        d_cat = 0
        if use_text:
            self.text = _CBranch(d_text, d_text_proj, dropout_text)
            d_cat += d_text_proj
        if use_image:
            self.img = _CBranch(d_img, d_img_proj, dropout_img)
            d_cat += d_img_proj
        layers, prev = [], d_cat
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout_head)]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.head = nn.Sequential(*layers)

    def forward(self, text=None, img=None) -> torch.Tensor:
        xs = []
        if self.use_text:
            xs.append(self.text(text))
        if self.use_image:
            xs.append(self.img(img))
        return self.head(torch.cat(xs, dim=-1)).squeeze(-1)


class CapabilityScorer:
    """Wraps C: the output is a 0-1 success probability (new weights have no temperature scaling; old weights are still scaled by temperature)."""

    def __init__(self, ckpt_path: str, device: torch.device):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        a = ck["arch"]
        self.net = CapabilityNet(
            d_text=a["d_text"], d_img=a["d_img"],
            use_text=a["use_text"], use_image=a["use_image"],
            d_text_proj=a["d_text_proj"], d_img_proj=a["d_img_proj"],
            hidden=tuple(a["hidden"]),
        ).to(device)
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.temperature = float(ck.get("temperature", 1.0))
        self.device = device

    @torch.no_grad()
    def __call__(self, text: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        logit = self.net(text if self.net.use_text else None,
                         img if self.net.use_image else None)
        return torch.sigmoid(logit / self.temperature)


def carrot_ids(args) -> Tuple[int, ...]:
    """Objects used for training (--stage bc may pass several)."""
    ids = tuple(int(i) for i in args.carrot_idx)
    assert ids, "--carrot_idx must not be empty"
    return ids


def one_carrot(args, stage: str) -> int:
    """Closed-loop stages such as ppo/eval target a single object."""
    ids = carrot_ids(args)
    if len(ids) != 1:
        raise SystemExit(
            f"--stage {stage} accepts exactly one object at a time (got --carrot_idx={list(ids)});"
            "multiple objects only take effect for --stage bc.")
    return ids[0]


def resolve_cap_ckpt(record_dir, carrot_idx: int, cap_ckpt: str = "") -> str:
    """Path to the C weights: explicit value > merged multi-object carrot_multi > this object's own carrot_XX."""
    if cap_ckpt:
        return str(cap_ckpt)
    shared = Path(record_dir) / "capability" / "carrot_multi" / "capability.pt"
    if shared.exists():
        return str(shared)
    return str(Path(record_dir) / "capability" / f"carrot_{int(carrot_idx):02d}" / "capability.pt")


# ======================================================================================
# R: actor-critic (frozen encoders + modality projections + MLP trunk + 7-DoF Gaussian head + value)
# ======================================================================================
class _Branch(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(d_in, d_out)
        self.ln = nn.LayerNorm(d_out)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.ln(self.fc(x))))


class RNet(nn.Module):
    """Policy-value network of R. Observation = image embedding (multi-frame history) + text embedding + proprio.

        Two ways to encode visual history (--temporal):
            - "none": the frames embeddings are concatenated and passed through one _Branch (old design, implicit temporal).
            - "attn": each frame is projected to d_img_proj + learnable frame positional encoding -> a small TransformerEncoder
                                (1-2 layers, num_heads=4) -> take the newest frame token. Explicit temporal modeling, output is still a **single-step** 7-dim action.
                                The input tensor layout stays [B, frames*d_img] (frame order = current frame first) and is reshaped internally to [B, frames, d_img].

        Two action-head parameterizations (--act_mode):
            - "delta" : regress the 7-dim action directly (same convention as demo actions, the original design).
            - "target": regress the **segment end target** T_hat first (world frame), then the translation action is computed as
                                    mu[:3] = clamp(T_hat - tcp_now, +-scale_xyz) / scale_xyz on the fly.
                                    Demo actions are themselves a clamp of (target - tcp) in base frame (see dcap_bc_demo.drive),
                                    so both are equivalent on the demo manifold; they differ only in closed loop: the target point is
                                    recomputed each step from the **current measured TCP** => self-correcting, so when the arm drifts the action pulls back to the target instead of replaying a scripted delta.
    """

    def __init__(self, d_text: int = 4096, d_img: int = 2176, d_prop: int = 11,
                 frames: int = 2, use_text: bool = True, use_proprio: bool = True,
                 d_text_proj: int = 256, d_img_proj: int = 256, d_prop_proj: int = 64,
                 hidden: int = 512, n_hidden: int = 3, dropout: float = 0.0,
                 n_act: int = 7, init_std: float = -1.0,
                 act_mode: str = "delta", aux_geo: bool = False, scale_xyz: float = 0.05,
                 chunk: int = 1, grip_cls: bool = False,
                 temporal: str = "none", t_layers: int = 1, t_heads: int = 4,
                 prop_frames: int = 1, phase_head: bool = False, n_phase: int = 9,
                 phase_adv: bool = False, phase_min_age: Tuple[int, ...] = (),
                 phase_gate_arrive: Tuple[float, ...] = (), trunk_groups: int = 3,
                 res_phases: Tuple[int, ...] = (), corr_head: bool = False,
                 corr_logstd_init: float = 0.0, phase_lock: Tuple[str, ...] = (),
                 wp_from: int = 4, trunk_split: Tuple[int, ...] = ()):
        super().__init__()
        self.use_text, self.use_proprio = use_text, use_proprio
        self.frames, self.n_hidden = frames, max(1, n_hidden)
        self.d_img_in = int(d_img)
        self.prop_frames = max(1, int(prop_frames))
        self.temporal = str(temporal)
        self.t_layers, self.t_heads = max(1, int(t_layers)), max(1, int(t_heads))
        self.act_mode, self.scale_xyz = act_mode, float(scale_xyz)
        self.chunk, self.grip_cls = max(1, int(chunk)), bool(grip_cls)
        # grip_cls: action-chunk mode. mu emits only 6 x chunk continuous arm values, the gripper emits a separate chunk of binary logits
        #   (the gripper is a +-1 bimodal/event-like quantity; using the sign of the Gaussian mean as a switch flips too early at phase boundaries,
        #     see the eval diagnosis "dz ~ +17mm when closing the gripper").
        d_arm = 6 * self.chunk if self.grip_cls else n_act
        assert not (self.grip_cls and act_mode == "target"), "chunk mode and target parameterization are mutually exclusive"
        d_cat = 0
        if use_text:
            self.text = _Branch(d_text, d_text_proj)
            d_cat += d_text_proj
        self.img = _Branch(d_img if self.temporal == "attn" else d_img * frames,
                           d_img_proj, dropout)
        d_cat += d_img_proj
        if self.temporal == "attn":
            # Frame positional encoding: frame order [current, t-1, t-2, ...] so attention knows how old a frame is
            self.pos = nn.Parameter(torch.zeros(1, frames, d_img_proj))
            heads = max(1, min(self.t_heads, d_img_proj))
            while heads > 1 and d_img_proj % heads:
                heads -= 1
            self.t_heads = heads
            layer = nn.TransformerEncoderLayer(
                d_model=d_img_proj, nhead=heads, dim_feedforward=2 * d_img_proj,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
            self.t_enc = nn.TransformerEncoder(layer, num_layers=self.t_layers)
        else:
            self.pos, self.t_enc = None, None
        if use_proprio:
            self.prop = _Branch(d_prop, d_prop_proj)
            d_cat += d_prop_proj
        # Steps already spent in the current phase (age): boundaries like 1->2 (descend->close) are **not identifiable from static frames**
        # (images of "just arrived" and "standing still" are almost identical); once the closed loop misreads it as "stay", the arm stops and
        # the image stops changing => the phase is stuck forever (recover_ph2 actually died at 1->2). So age is fed into the trunk explicitly.
        self.age = _Branch(1, 32) if phase_head else None
        if self.age is not None:
            d_cat += 32
        # Current phase (one-hot->embedding): actions must be **split by phase**. Letting a 3x512
        # MLP alone tell "lifting" from "moving sideways" lets the move phase leak large displacements into the lift phase
        # (recover_ph3 amplified lift actions ~10x and dragged the TCP away).
        self.ph_emb = nn.Embedding(int(n_phase), 32) if phase_head else None
        if self.ph_emb is not None:
            d_cat += 32
        # ---- 3 trunk groups (split by skill family) ----
        #   0/1/2 = approach (hover/descend/close), 3/4/5 = transport (lift/raise/move),
        #   6/7/8 = place (lower/open/retreat); phase divided by phases-per-group decides which trunk is used.
        #   Only the trunks (feature backbones) are split; the readout layers (mu/value/wp/adv/phase) stay shared: all three groups output
        #   hidden dims, and a shared readout both saves parameters and keeps GAE's value consistent across all phases
        #   (a per-phase value would make bootstrap across phases inconsistent).
        #   Demo sample counts per group: approach 49.5k, transport 20.0k, place 16.1k (95.5k steps total).
        #   --trunk_groups 1 degrades to the original "single shared trunk" (an equivalent implementation of the old design).
        n_grp = max(1, int(trunk_groups))
        if trunk_split:
            # Explicit boundaries (end phase of each group): e.g. (3,5) => 0/1/2 | 3/4 | 5/6/7
            self.trunk_split = tuple(int(v) for v in trunk_split)
            self.trunk_groups = len(self.trunk_split) + 1
        elif n_grp == 3 and int(n_phase) >= 6:
            # 3 groups split by skill family: first 3 phases = approach, middle = transport, last 3 = place.
            #   n_phase=9 -> (3,6); n_phase=8 (raise removed) -> (3,5), i.e. trunk[1] only covers lift+move.
            self.trunk_split = (3, int(n_phase) - 3)
            self.trunk_groups = 3
        else:
            self.trunk_split = ()
            self.phase_per_group = int(math.ceil(int(n_phase) / n_grp))
            self.trunk_groups = max(1, int(math.ceil(int(n_phase) / self.phase_per_group)))
        # Phase -> trunk lookup table (forward gathers directly, no division/boundary arithmetic)
        _gm = torch.zeros(int(n_phase), dtype=torch.long)
        _start = 0
        if self.trunk_groups == 1:
            pass
        elif self.trunk_split:
            for _gi, _e in enumerate(list(self.trunk_split) + [int(n_phase)]):
                _gm[_start:int(_e)] = _gi
                _start = int(_e)
        else:
            for _p in range(int(n_phase)):
                _gm[_p] = min(_p // self.phase_per_group, self.trunk_groups - 1)
        self.register_buffer("group_of_phase", _gm, persistent=False)

        def _mk_trunk():
            layers, prev = [], d_cat
            for _ in range(max(1, n_hidden)):
                layers += [nn.Linear(prev, hidden), nn.LayerNorm(hidden), nn.GELU()]
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                prev = hidden
            return nn.Sequential(*layers)

        self.trunks = nn.ModuleList([_mk_trunk() for _ in range(self.trunk_groups)])
        self.mu = nn.Linear(hidden, d_arm)
        self.value = nn.Linear(hidden, 1)
        self.grip = nn.Linear(hidden, self.chunk) if self.grip_cls else None
        self.log_std = nn.Parameter(torch.full((d_arm,), float(init_std)))
        # BC uses -3.0 (NLL needs a sharp enough std); PPO does not change this lower bound => std stays at BC's ~5mm,
        # exploration comes from a small lr rather than a higher std (raising it to -1.0 gives 1.8cm noise and drops the grasp rate to 0.12).
        self.log_std_min = -3.0
        self.tgt = nn.Linear(hidden, 3) if act_mode == "target" else None
        self.geo = nn.Linear(hidden, 3) if aux_geo else None
        if self.tgt is not None:
            # The target head outputs **absolute world coordinates** (~1m magnitude); anchor it with the training-set target mean,
            # otherwise (x/0.05)^2 reaches hundreds and the auxiliary loss crushes the NLL. The measured mean is copied in at BC time.
            self.register_buffer("tgt_ref", torch.zeros(3))
        # Phase head: 9-way logits + one absolute world waypoint per phase (anchor = mean TCP of that phase)
        self.use_phase = bool(phase_head)
        self.n_phase = int(n_phase)
        self.phase_adv = bool(phase_adv)
        assert not (self.use_phase and self.grip_cls), "phase head and chunk/grip_cls are mutually exclusive"
        if self.use_phase:
            self.phase_fc = nn.Linear(hidden, 1 if self.phase_adv else self.n_phase)
            # adv mode: advance decision = f(h, remaining distance to this phase's end, direction to that end).
            # With scalar distance only, "close but moving away" is not identifiable; with direction only, distance must be computed by the MLP,
            # and any LayerNorm normalizes per sample and wipes out "magnitude = distance" (measured to make the closed loop linger in
            # the move phase) => give both; when tcp is missing, distance still carries positional meaning.
            self.adv_mlp = (nn.Sequential(nn.Linear(hidden + 4, 128), nn.LayerNorm(128),
                                          nn.GELU(), nn.Linear(128, 1))
                            if self.phase_adv else None)
            # wp: outputs the **residual relative to the persistent anchor `wp_ref`** (wp = wp_raw + wp_ref). Absolute coordinate regression
            # measured to raise val_wp_mae from 2.1mm to 5mm, and move/lower xyz actions are decided directly by wp
            # => worse landing points, so the residual form is kept; supervision still covers all phases 0-8.
            self.wp = nn.Linear(hidden, self.n_phase * 3)
            self.register_buffer("wp_ref", torch.zeros(self.n_phase, 3))
            # **Segment length p90** of each phase in the demos (written from data at BC time): if age exceeds it in closed loop and
            # the decision is still "stay" => force one phase advance to avoid a static deadlock (no gradients, closed loop only).
            # p90 instead of max: max accumulates the worst-case steps of phases 0+1+2+...+6 beyond T_R,
            # so the open phase is never reached (recover_ph4 thus failed to release in 174/174 runs).
            self.register_buffer("phase_deadline", torch.zeros(self.n_phase))
            # Closed-loop gates (not a new classifier, just decision-layer masks: even when the adv head says "go", these must pass):
            #   phase_min_age[p]     = minimum steps to stay in phase p (prevents chain-skipping)
            #   phase_gate_arrive[p] = "arrived" criterion, arrive = distance to this phase's end / 0.3,
            #                          >1 (arrive caps at 1) means no gate is set
            # Phases 1 (descend->close) and 6 (lower->open) need this most: the former grasps air when closing too early,
            # the latter flings the object from height if the gripper opens before lowering fully (this caused 7 measured failures).
            self.phase_min_age = tuple(int(v) for v in (phase_min_age if phase_min_age
                                                        else (1,) * self.n_phase))
            self.phase_gate_arrive = tuple(float(v) for v in (phase_gate_arrive if phase_gate_arrive
                                                              else (2.0,) * self.n_phase))
            assert len(self.phase_min_age) == self.n_phase
            assert len(self.phase_gate_arrive) == self.n_phase
            # Phase action mask [n_phase, 6]: 1 = this dim is learned, 0 = locked to 0.
            # Pure config (rebuilt from arch) => persistent=False so it does not pollute the state_dict of old ckpts.
            self.phase_lock = tuple(str(s) for s in phase_lock)
            if self.phase_lock:
                assert len(self.phase_lock) == self.n_phase, \
                    f"--phase_lock needs {self.n_phase} groups of 6-bit masks, got {len(self.phase_lock)}"
                am = torch.zeros(self.n_phase, 6)
                for k, s in enumerate(self.phase_lock):
                    assert len(s) == 6 and set(s) <= {"0", "1"}, \
                        f"--phase_lock group {k} must be a 6-char 0/1 string, got {s!r}"
                    am[k] = torch.tensor([float(c) for c in s])
                self.register_buffer("act_mask", am, persistent=False)
            else:
                self.act_mask = None
            # Budget gate: phase_need[p] = minimum steps still needed to finish phases p+1..8 (sum of min_age+1 per phase),
            # force the advance when the remaining budget is short; persistent=False => not in state_dict (old ckpts still strict-load)
            need = torch.zeros(self.n_phase)
            acc = 0.0
            for k in range(self.n_phase - 1, -1, -1):
                need[k] = acc
                acc += float(self.phase_min_age[k]) + 1.0
            self.register_buffer("phase_need", need, persistent=False)
            # Phases 0-3 (hover/descend/close/lift) are **local** actions: fine poses near the object,
            # absolute waypoint regression introduces 3-9cm localization error (which made the closed loop grasp air).
            # Only >=4 (raise/move/lower/open/retreat) are **global** targets (go above the plate),
            # where the "mean displacements" cancel each other (baseline net displacement is only 19mm), so absolute waypoints are used.
            self.wp_from = int(wp_from)
        # ---- Stage-1 residuals (PPO only learns phases 0/1; phase 2 uses the trunk[0] output directly) ----
        #   Phase 2 only emits "close gripper"; whether the grasp succeeds is already decided in that frame, so it gets no residual.
        #   All mu/log_std residuals are **zero-initialized** => after loading BC weights with strict=False, actions at training start are
        #   bit-identical to BC (equivalent to "attach a new parameter block to trunk[0] without touching BC-trained parameters").
        #   The advance head gets **no** residual: advancing is a deterministic decision, not a sampled action, so policy gradient has
        #   no direct signal for it; and flipping phase 1 changes the gripper outright -> a logp jump that triggers the target_kl early stop.
        #   Closing timing is therefore still decided by BC's adv head + gates, but shifts with the descent trajectory produced by the mu residual.
        #   value_s1: stage-1's own value head (the original value head is frozen), last layer zero-initialized.
        self.res_phases = tuple(int(p) for p in res_phases)
        if self.res_phases:
            self.mu_res = nn.ModuleDict(
                {str(p): nn.Linear(hidden, d_arm) for p in self.res_phases})
            for m in self.mu_res.values():
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
            self.log_std_res = nn.Parameter(torch.zeros(len(self.res_phases), d_arm))
        else:
            self.mu_res, self.log_std_res = None, None
        # ---- Stage-1 "correction step" head ----
        #   Semantics: when phase 1's advance head decides "go to phase 2", do **not** advance; insert one correction action
        #   a = BC(h) + delta(h) first, then force the advance to phase 2. delta only acts on the first 6 dims (arm); the gripper stays
        #   at phase 1's +1 (open). The last layer is zero-initialized => before training this step equals BC's last step bit for bit.
        #   This is exactly "the final alignment right before closing", and the only place where d3/g can be attributed to an action (single-step bandit:
        #   gamma=lambda=1, done=1 => adv = r - V(s), no longer averaged over the whole trajectory).
        self.corr_head = bool(corr_head)
        if self.corr_head:
            self.corr = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 2))
            nn.init.zeros_(self.corr[-1].weight)
            nn.init.zeros_(self.corr[-1].bias)
            self.log_std_corr = nn.Parameter(torch.full((d_arm,), float(corr_logstd_init)))
        else:
            self.corr, self.log_std_corr = None, None
        if self.res_phases or self.corr_head:
            self.value_s1 = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(),
                                          nn.Linear(64, 1))
            nn.init.zeros_(self.value_s1[-1].weight)
            nn.init.zeros_(self.value_s1[-1].bias)
        else:
            self.value_s1 = None

    def forward(self, img: torch.Tensor, text: torch.Tensor = None,
                prop: torch.Tensor = None, tcp: torch.Tensor = None,
                phase_now: torch.Tensor = None, phase_age: torch.Tensor = None,
                phase_force: bool = False, steps_left: torch.Tensor = None,
                stage1: bool = False, return_feat: bool = False):
        xs = []
        if self.use_text and text is not None:
            xs.append(self.text(text))
        if self.temporal == "attn":
            b = img.shape[0]
            seq = img.view(b, self.frames, self.d_img_in)      # [B, F, d_img], frame order = current frame first
            seq = self.img(seq) + self.pos[:, :self.frames]
            seq = self.t_enc(seq)
            xs.append(seq[:, 0])                               # take only the newest frame token
        else:
            xs.append(self.img(img))
        if self.use_proprio and prop is not None:
            xs.append(self.prop(prop))
        if self.age is not None:
            ag = (phase_age if phase_age is not None
                  else torch.zeros(img.shape[0], device=img.device))
            xs.append(self.age(ag.clamp(min=0, max=40).float().unsqueeze(-1) / 10.0))
            p_in = (phase_now if phase_now is not None
                    else torch.zeros(img.shape[0], dtype=torch.long, device=img.device))
            xs.append(self.ph_emb(p_in.clamp(0, self.n_phase - 1)))
        # Pick the trunk by phase (n_phase=9: 0/1/2->group 0, 3/4/5->group 1, 6/7/8->group 2; with raise removed
        # n_phase=8 gives 0/1/2 | 3/4 | 5/6/7). Phases differ across envs in a batch, so every trunk runs forward once
        # and the results are gathered by group id (512-dim MLP, negligible cost).
        _b = img.shape[0]
        _ar = torch.arange(_b, device=img.device)
        _p = (phase_now if phase_now is not None
              else torch.zeros(_b, dtype=torch.long, device=img.device)).clamp(0, self.n_phase - 1)
        _z = torch.cat(xs, dim=-1)
        if self.trunk_groups == 1:
            h = self.trunks[0](_z)
        else:
            _g = self.group_of_phase[_p]
            h = torch.stack([t(_z) for t in self.trunks], dim=1)[_ar, _g]
        # Lower bound keeps BC from driving std to 0 (PPO needs exploration); upper bound prevents divergence
        log_std = self.log_std
        mu = self.mu(h)
        val = self.value(h).squeeze(-1)
        if self.res_phases:
            # Add the zero-initialized residual only for res_phases; other phases are identical to BC.
            sel = (_p.unsqueeze(-1) == torch.as_tensor(
                self.res_phases, dtype=torch.long, device=h.device).unsqueeze(0))    # [B,R]
            sel_f = sel.unsqueeze(-1).float()
            mr = torch.stack([self.mu_res[str(p)](h) for p in self.res_phases], dim=1)
            mu = mu + (mr * sel_f).sum(dim=1)
            lsr = (self.log_std_res.unsqueeze(0) * sel.float().unsqueeze(-1)).sum(dim=1)
            log_std = log_std + lsr
        if self.value_s1 is not None and stage1:
            val = self.value_s1(h).squeeze(-1)
        log_std = log_std.clamp(min=self.log_std_min, max=0.5)
        out = {"log_std": log_std, "value": val}
        if self.tgt is not None:
            tgt = self.tgt(h) + self.tgt_ref        # segment end target (world frame)
            out["tgt"] = tgt
            if tcp is not None:
                d = torch.clamp(tgt - tcp, -self.scale_xyz, self.scale_xyz) / self.scale_xyz
                mu = torch.cat([d, mu[:, 3:]], dim=-1)
        if self.geo is not None:
            out["geo"] = self.geo(h)
        if self.grip is not None:
            out["grip"] = self.grip(h)
        if self.use_phase:
            wp = self.wp(h).view(-1, self.n_phase, 3) + self.wp_ref
            p_in = (phase_now if phase_now is not None
                    else torch.zeros(img.shape[0], dtype=torch.long, device=h.device))
            p_in = p_in.clamp(0, self.n_phase - 1)
            ar = torch.arange(wp.shape[0], device=h.device)
            if self.phase_adv:
                if tcp is not None:
                    dv = ((wp[ar, p_in] - tcp) / 0.3).clamp(-3.0, 3.0)
                    arrive = dv.norm(dim=-1, keepdim=True).clamp(max=1.0)
                else:
                    dv = torch.zeros(wp.shape[0], 3, device=h.device)
                    arrive = torch.zeros(wp.shape[0], 1, device=h.device)
                lg = self.adv_mlp(torch.cat([h, arrive, dv], dim=-1))
                ph = torch.where(lg.squeeze(-1) > 0, p_in + 1, p_in)
                ph = ph.clamp(max=self.n_phase - 1)
                ga = torch.as_tensor(self.phase_gate_arrive, device=h.device)
                cur_dist = arrive.squeeze(-1)
                allowed = cur_dist <= ga[p_in]
                if phase_age is not None:
                    ma = torch.as_tensor(self.phase_min_age, device=h.device)
                    over = phase_age >= self.phase_deadline[p_in]
                    allowed = allowed & ((phase_age >= ma[p_in]) | over)
                    ph = torch.where(allowed, ph, p_in)
                    ph = torch.where(over & allowed & (ph <= p_in),
                                     (p_in + 1).clamp(max=self.n_phase - 1), ph)
                    hard = phase_age >= (self.phase_deadline[p_in] + 4)
                    ph = torch.where(hard & (ph <= p_in),
                                     (p_in + 1).clamp(max=self.n_phase - 1), ph)
                else:
                    ph = torch.where(allowed, ph, p_in)
                if steps_left is not None:
                    force = steps_left <= self.phase_need[p_in]
                    ph = torch.where(force & (ph <= p_in),
                                     (p_in + 1).clamp(max=self.n_phase - 1), ph)
            else:
                lg = self.phase_fc(h)
                if phase_now is not None:
                    k = torch.arange(self.n_phase, device=h.device).unsqueeze(0)
                    ok = (k == phase_now.unsqueeze(1)) | (k == (phase_now + 1).unsqueeze(1))
                    lg = lg.masked_fill(~ok, -1e9)
                ph = lg.argmax(dim=-1)
                if phase_now is not None and phase_age is not None:
                    over = phase_age >= self.phase_deadline[phase_now]
                    ph = torch.where(over & (ph <= phase_now),
                                     (phase_now + 1).clamp(max=self.n_phase - 1), ph)
            ph_act = p_in if phase_force else ph
            out["phase_logits"], out["wp"], out["phase"] = lg, wp, ph
            mu = mu.clone()
            if tcp is not None:
                hi = ph_act >= self.wp_from
                if bool(hi.any()):
                    sel = wp[ar, ph_act]
                    mu[hi, :3] = torch.clamp(sel[hi] - tcp[hi], -self.scale_xyz,
                                             self.scale_xyz) / self.scale_xyz
            closed = (ph_act >= 2) & (ph_act <= self.n_phase - 3)
            mu[:, 6] = torch.where(closed, -1.0, 1.0)
            if self.act_mask is not None:
                mu[:, :6] = mu[:, :6] * self.act_mask[ph_act]
        if self.corr_head:
            mcor = mu.clone()
            mcor[:, :2] = mcor[:, :2] + self.corr(h)
            out["mu_corr"] = mcor
            out["log_std_corr"] = (self.log_std + self.log_std_corr).clamp(
                min=self.log_std_min, max=0.5)
        out["mu"] = mu
        if return_feat:
            out["h"] = h
        return out

    @property
    def arch(self):
        return dict(
            d_text=self.text.fc.in_features if self.use_text else 0,
            d_img=self.d_img_in,
            d_prop=self.prop.fc.in_features if self.use_proprio else 0,
            frames=self.frames, use_text=self.use_text, use_proprio=self.use_proprio,
            d_text_proj=self.text.fc.out_features if self.use_text else 0,
            d_img_proj=self.img.fc.out_features,
            d_prop_proj=self.prop.fc.out_features if self.use_proprio else 0,
            hidden=self.mu.in_features, n_hidden=self.n_hidden,
            n_act=self.mu.out_features,
            act_mode=self.act_mode, aux_geo=self.geo is not None, scale_xyz=self.scale_xyz,
            chunk=self.chunk, grip_cls=self.grip_cls,
            temporal=self.temporal, t_layers=self.t_layers, t_heads=self.t_heads,
            prop_frames=self.prop_frames,
            phase_head=self.use_phase, n_phase=self.n_phase, phase_adv=self.phase_adv,
            phase_min_age=self.phase_min_age, phase_gate_arrive=self.phase_gate_arrive,
            trunk_groups=self.trunk_groups, res_phases=self.res_phases,
            trunk_split=self.trunk_split,
            corr_head=self.corr_head, phase_lock=self.phase_lock,
            wp_from=self.wp_from,
        )


def gauss_logp(a: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    return (-0.5 * ((a - mu) / log_std.exp()) ** 2 - log_std
            - 0.5 * math.log(2 * math.pi)).sum(dim=-1)


def masked_nll(a: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor,
               mask: torch.Tensor) -> torch.Tensor:
    elem = 0.5 * ((a - mu) / log_std.exp()) ** 2 + log_std + 0.5 * math.log(2 * math.pi)
    return (elem * mask).sum() / mask.sum().clamp(min=1.0)


def gauss_kl(mu: torch.Tensor, log_std: torch.Tensor,
             mu_ref: torch.Tensor, log_std_ref: torch.Tensor) -> torch.Tensor:
    var = (2.0 * log_std).exp()
    var_ref = (2.0 * log_std_ref).exp()
    return (log_std_ref - log_std
            + (var + (mu - mu_ref) ** 2) / (2.0 * var_ref) - 0.5).sum(dim=-1)


# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def corr_tmpl_mu(j: torch.Tensor, mu_xy: torch.Tensor,
                 lift_n: float, press_n: float) -> torch.Tensor:
    B, dt = j.shape[0], mu_xy.dtype
    dev = mu_xy.device
    a = torch.zeros(B, 7, dtype=dt, device=dev)
    a[:, 6] = 1.0
    zero = torch.zeros(B, dtype=dt, device=dev)
    a[:, 2] = torch.where(j == 0, torch.full_like(zero, lift_n),
                          torch.where(j == 2, torch.full_like(zero, -(lift_n + press_n)),
                                      zero))
    a[:, :2] = torch.where((j == 1).unsqueeze(-1), mu_xy, torch.zeros_like(mu_xy))
    return a


def corr_tmpl_ls(j: torch.Tensor, ls_xy: torch.Tensor,
                 ls_fix: float = -8.0) -> torch.Tensor:
    ls = torch.full((j.shape[0], 7), ls_fix, dtype=ls_xy.dtype, device=ls_xy.device)
    ls[:, :2] = torch.where((j == 1).unsqueeze(-1), ls_xy, torch.full_like(ls_xy, ls_fix))
    return ls


def gauss_entropy(log_std: torch.Tensor) -> torch.Tensor:
    return (0.5 * math.log(2 * math.pi * math.e) + log_std).sum()


# ======================================================================================
# ======================================================================================
@dataclass
class Args:
    stage: str = "bc"
    env_id: str = "PutOnPlateInScene25Main-v3"
    carrot_idx: Tuple[int, ...] = (0,)
    t2_plate_dist: float = 0.09
    record_dir: str = "dcap"
    out_subdir: str = "recover"
    bc_dir: str = ""
    cap_ckpt: str = ""
    test_dir: str = ""
    test_only_fail: bool = True
    tau: float = 0.7
    filter_valid: bool = True
    episode_id: int = -1
    obj_set: str = "train"
    episode_len: int = 100000

    frame_stack: int = 4
    prop_hist: int = 1
    temporal: str = "attn"
    t_layers: int = 1
    t_heads: int = 4
    use_text: bool = True
    use_proprio: bool = True
    d_text_proj: int = 256
    d_img_proj: int = 256
    d_prop_proj: int = 64
    hidden: int = 512
    n_hidden: int = 3
    trunk_groups: int = 3
    trunk_split: Tuple[int, ...] = ()
    dropout: float = 0.0
    init_std: float = -1.0

    # ---- BC ----
    bc_epochs: int = 40
    bc_batch: int = 4096
    bc_lr: float = 1e-3
    bc_val_frac: float = 0.1
    bc_max_demos: int = 0
    bc_weight_decay: float = 1e-4

    act_mode: str = "delta"
    use_vel: bool = False
    aux_tgt_coef: float = 1.0
    aux_geo_coef: float = 0.0
    prop_dropout: float = 0.0

    chunk: int = 1
    off_decay: float = 0.9
    grip_cls: bool = False
    grip_coef: float = 1.0
    ens_m: float = 0.5
    exec_chunk: int = 1
    grip_close_thr: float = 0.6
    grip_open_thr: float = 0.4

    phase_head: bool = False
    drop_raise: bool = False
    phase_coef: float = 0.5
    phase_adv: bool = True
    wp_coef: float = 1.0
    wp_beta: float = 0.02
    wp_from: int = 4
    min_move_steps: int = 11
    min_lower_steps: int = 6
    phase_min_age: Tuple[int, ...] = (1, 1, 1, 1, 1, 1, 1, 1, 0)
    phase_gate_arrive: Tuple[float, ...] = (2.0, 0.25, 2.0, 2.0, 2.0, 2.0, 0.25, 2.0, 2.0)
    phase_lock: Tuple[str, ...] = ()
    # ---- PPO / option ----
    init_ckpt: str = ""
    ppo_tag: str = ""
    T_R: int = 60
    lam: float = 0.01
    c_deadband: float = 0.02
    fail_penalty: float = 0.2
    dense_w1: float = 0.0
    dense_w2: float = 0.0
    dense_w3: float = 0.0
    dense_step_cost: float = 0.0
    release_bonus: float = 0.0
    release_near: float = 0.06
    grasp_bonus: float = 0.0
    premature_close_pen: float = 0.0
    premature_dist: float = 0.06
    hold_near_pen: float = 0.0
    no_release_pen: float = 0.0
    num_envs: int = 32
    updates: int = 2000
    lr: float = 5e-6
    gamma: float = 1.0
    gae_lambda: float = 1.0                # λ=1 ⇒ A = r − V(s_t)
    clip: float = 0.2
    entropy_coef: float = 0.005
    value_coef: float = 0.5
    ppo_epochs: int = 4
    minibatch: int = 1024
    max_grad_norm: float = 0.5
    bc_kl_coef: float = 0.1
    target_kl: float = 0.15

    ppo_stage: int = 0
    s1_res_phases: Tuple[int, ...] = ()
    s1_grasp_rise: float = 0.005
    s1_grip_lag: float = 0.008
    s1_verify_steps: int = 3
    s1_w_d3: float = 0.3
    s1_d3_norm: float = 0.03
    s1_pen: float = 0.5
    s1_lr: float = 1e-4
    s1_accum: int = 2
    s1_corr_steps: int = 3
    s1_corr_mode: str = "res"
    s1_corr_lift: float = 0.02
    s1_corr_press: float = 0.0
    s1_logstd_init: float = 2.0
    s1_corr_lat: bool = False
    s1_reward: str = "grasp"
    s1_xy_clip: float = 20.0
    s1_xy_scale: float = 0.1
    s1_skip_mm: float = 0.0
    s1_alg: str = "reg"
    s1_reg_epochs: int = 3000
    s1_reg_beta: float = 0.05
    s1_reg_replay: int = 20
    s1_data_path: str = ""
    s1_data_tmax: int = 60
    s1_data_skip_val: bool = True
    s1_data_limit: int = 0
    s1_fit_epochs: int = 12000
    s1_fit_batch: int = 128
    s1_fit_lr: float = 3e-3

    eval_n: int = 0
    eval_stochastic: bool = False
    debug_steps: int = 0
    video_n: int = 0
    video_fps: int = 5
    video_slow: int = 3
    video_out: str = ""

    x_min: float = -0.4427
    x_max: float = -0.181
    y_min: float = -0.3235
    y_max: float = 0.1735

    settle_a: float = 0.5
    settle_b: float = 0.5
    settle_chunk: float = 0.25
    settle_max_iter: int = 4
    settle_lin_eps: float = 3e-3
    settle_ang_eps: float = 3e-2

    vla_path: str = "../openvla-7b-rlvla-rl"
    vla_unnorm_key: str = "bridge_orig"
    vla_load_path: str = ""
    vla_lora_rank: int = 32
    vla_temperature: float = 1.0
    vla_temperature_eval: float = 0.0
    vla_lr: float = 1e-4
    vla_vhlr: float = 3e-3
    vla_optim_beta1: float = 0.9
    vla_optim_beta2: float = 0.999
    infer_batch: int = 16

    device: str = "cuda"
    seed: int = 0
    smoke: bool = False
    log_every: int = 1
    save_every: int = 100


# ======================================================================================
# ======================================================================================
def gpu_sync(unwrapped):
    if unwrapped.gpu_sim_enabled:
        unwrapped.scene._gpu_apply_all()
        unwrapped.scene.px.gpu_update_articulation_kinematics()
        unwrapped.scene._gpu_fetch_all()


def snap_home(unwrapped, settle_a: float, settle_b: float):
    B = int(unwrapped.agent.robot.pose.p.shape[0])
    q0 = torch.as_tensor(np.asarray(unwrapped.initial_qpos), device=unwrapped.device,
                         dtype=torch.float32).reshape(1, -1)
    unwrapped.agent.robot.set_pose(unwrapped.initial_robot_pos)
    unwrapped.agent.reset(init_qpos=q0.repeat(B, 1))
    _reset_ctrl_targets(unwrapped)
    unwrapped._settle(settle_a)
    unwrapped._settle(settle_b)


def settle_object(unwrapped, carrot, args):
    for _ in range(max(1, int(args.settle_max_iter))):
        unwrapped._settle(args.settle_chunk)
        v = carrot.linear_velocity.to(torch.float32).norm(dim=1).max().item()
        w = carrot.angular_velocity.to(torch.float32).norm(dim=1).max().item()
        if v < args.settle_lin_eps and w < args.settle_ang_eps:
            break


def _reset_ctrl_targets(unwrapped):
    ctrl = unwrapped.agent.controller
    ctrl.reset()
    for c in ctrl.controllers.values():
        c.set_drive_targets(c.qpos)
    gpu_sync(unwrapped)


def _base_T(unwrapped, dtype):
    return unwrapped.agent.robot.pose.inv().to_transformation_matrix().to(dtype)


def world_to_base(unwrapped, p_w: torch.Tensor) -> torch.Tensor:
    T = _base_T(unwrapped, p_w.dtype)
    if p_w.dim() == 1:
        p_w = p_w.unsqueeze(0).expand(T.shape[0], -1)
    return torch.bmm(T[:, :3, :3], p_w.unsqueeze(-1)).squeeze(-1) + T[:, :3, 3]


def world_vec_to_base(unwrapped, v_w: torch.Tensor) -> torch.Tensor:
    T = _base_T(unwrapped, v_w.dtype)
    R = T[:, :3, :3]
    if R.shape[0] != v_w.shape[0]:
        R = R[:1].expand(v_w.shape[0], 3, 3)
    return torch.bmm(R, v_w.unsqueeze(-1)).squeeze(-1)


def render_rgb(unwrapped) -> torch.Tensor:
    obs = unwrapped.get_obs()
    return obs["sensor_data"]["3rd_view_camera"]["rgb"]


def to224(img: torch.Tensor, cv2) -> torch.Tensor:
    arr = img.detach().cpu().numpy()
    arr = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_AREA) for a in arr])
    return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.uint8)


@torch.no_grad()
def encode_image(policy, base_vla, imgs224: torch.Tensor, task_desc: str, infer_batch: int):
    from dcap_step1 import _compute_image_features

    outs = []
    M = imgs224.shape[0]
    for s in range(0, M, max(1, infer_batch)):
        chunk = imgs224[s:s + infer_batch]
        emb, _ = _compute_image_features(policy, base_vla, chunk, [task_desc] * len(chunk),
                                         np.float32, need_patch=False)
        outs.append(torch.as_tensor(emb, dtype=torch.float32, device=imgs224.device))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_text(policy, base_vla, instr: str, device) -> torch.Tensor:
    tok = policy.tokenizer([instr], return_tensors="pt", padding=True)
    ids = tok["input_ids"].to(device)
    attn = tok["attention_mask"].to(device)
    emb = base_vla.language_model.get_input_embeddings()(ids)
    m = attn.unsqueeze(-1).to(emb.dtype)
    pooled = (emb * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
    return pooled.float()


# ======================================================================================
# ======================================================================================
def read_episode_id(stats_path: Path, fallback: int) -> int:
    try:
        with open(stats_path) as f:
            for _ in range(40):
                line = f.readline()
                if not line:
                    break
                if line.startswith("episode_id:"):
                    return int(float(line.split(":", 1)[1].strip()))
    except OSError:
        pass
    return int(fallback)


def load_snapshot_text(record_dir: str, carrot_idx: int, dev) -> torch.Tensor:
    cid = f"carrot_{carrot_idx:02d}"
    snap = np.load(Path(record_dir) / "step1" / cid / "snapshots.npz", allow_pickle=True)
    t = np.asarray(snap["text_emb"][0], dtype=np.float32)
    return torch.as_tensor(t, device=dev).unsqueeze(0)


def load_pool(record_dir: str, carrot_idx: int, scorer: CapabilityScorer, tau: float,
              filter_valid: bool, device: torch.device, bc_dir: str = ""):
    cid = f"carrot_{carrot_idx:02d}"
    snap = np.load(Path(record_dir) / "step1" / cid / "snapshots.npz", allow_pickle=True)
    text = np.asarray(snap["text_emb"], dtype=np.float32)
    image = np.asarray(snap["image_emb"], dtype=np.float32)
    states = np.asarray(snap["states"], dtype=np.float32)
    valid = (snap["on_table"].astype(bool) & snap["in_frame"].astype(bool)) if filter_valid \
        else np.ones(len(text), dtype=bool)

    t_dev = torch.as_tensor(text, device=device)
    i_dev = torch.as_tensor(image, device=device)
    p = torch.empty(len(text), device=device)
    for s in range(0, len(text), 512):
        p[s:s + 512] = scorer(t_dev[s:s + 512], i_dev[s:s + 512])
    p = p.cpu().numpy()

    keep = valid & (p < tau)
    idx = np.nonzero(keep)[0]
    assert len(idx) > 0, f"τ={tau} 下池为空（valid&p<τ）"
    pk = p[idx]
    q = np.percentile(pk, [0, 25, 50, 75, 100])
    print(f"[池] 总快照={len(text)}  valid&(C<τ={tau})={len(idx)}  "
          f"池内 C: min={q[0]:.3f} p25={q[1]:.3f} med={q[2]:.3f} p75={q[3]:.3f} max={q[4]:.3f}",
          flush=True)
    if "plate_x" in snap and "plate_y" in snap:
        plate_xy = torch.as_tensor(
            np.stack([snap["plate_x"], snap["plate_y"]], axis=1).astype(np.float32),
            device=device)[idx]
    else:
        plate_xy = torch.zeros(len(idx), 2, device=device)
    demo_files = sorted(glob.glob(str(
        Path(bc_dir) if bc_dir else Path(record_dir) / "bc" / cid)
        + "/demos/**/demo_*.npz", recursive=True))
    goal = plate_xy.clone()
    have = torch.zeros(len(idx), dtype=torch.bool, device=device)
    fin_map = {}
    for f in demo_files:
        d = np.load(f)
        fin_map[int(d["snapshot_index"])] = (
            np.asarray(d["final_carrot_xy_rel"], np.float32)
            + np.asarray(d["base_xy"], np.float32))
    for j, r in enumerate(idx):
        v = fin_map.get(int(r))
        if v is not None:
            goal[j] = torch.as_tensor(v, device=device)
            have[j] = True
    print(f"[池] 搬运目标点=演示实际落点 n={int(have.sum())}/{len(idx)}，"
          f"无演示退化为盘心 n={int((~have).sum())}", flush=True)
    return dict(
        states=torch.as_tensor(states[idx], device=device),
        image=torch.as_tensor(image[idx], device=device),
        p=torch.as_tensor(p[idx], device=device),
        plate=plate_xy,
        goal=goal,
        has_goal=have,
        n_total=len(text), n_pool=len(idx),
        sid=torch.as_tensor(idx, device=device),
    )


# ======================================================================================
# ======================================================================================
def release_index(actions: np.ndarray) -> int:
    grip = actions[:, 6]
    closed = grip < 0
    if not closed.any():
        return len(actions) - 1
    first = int(np.argmax(closed))
    for t in range(first + 1, len(grip)):
        if grip[t] > 0:
            return t
    return len(actions) - 1


def select_t1_or_t2(t1_files, t2_files, near_plate: float):
    t1 = {}
    for f in t1_files:
        z = np.load(f, allow_pickle=True)
        si = int(z["snapshot_index"])
        d = float(np.linalg.norm(
            np.asarray(z["final_carrot_p"], np.float64)[:2]
            - np.asarray(z["final_plate_p"], np.float64)[:2]))
        t1[si] = (f, d < float(near_plate))
    t2 = {int(np.load(f, allow_pickle=True)["snapshot_index"]): f for f in t2_files}

    out, n_t1, n_t2, n_drop = [], 0, 0, 0
    for si in sorted(set(t1) | set(t2)):
        if si in t2:
            out.append(t2[si])
            n_t2 += 1
        elif si in t1:
            f, near = t1[si]
            if near:
                n_drop += 1
            else:
                out.append(f)
                n_t1 += 1
    return out, (n_t1, n_t2, n_drop)


def load_demos(args: Args):
    ids = carrot_ids(args)
    if args.bc_dir and len(ids) > 1:
        raise SystemExit("--bc_dir 只适用于单物体；多物体请用 <record_dir>/bc/carrot_XX 自动发现")
    dirs = []
    for oi, ci in enumerate(ids):
        bc_dir = Path(args.bc_dir) if args.bc_dir \
            else Path(args.record_dir) / "bc" / f"carrot_{ci:02d}"
        pod = bc_dir / "demos"
        t1_files = sorted(glob.glob(str(pod / "t1" / "**" / "demo_*.npz"), recursive=True))
        t2_files = sorted(glob.glob(str(pod / "t2" / "**" / "demo_*.npz"), recursive=True))
        if not t1_files and not t2_files:
            t1_files = sorted(glob.glob(str(pod / "**" / "demo_*.npz"), recursive=True))
        assert t1_files or t2_files, f"没有找到演示：{pod}/t1|t2/**/demo_*.npz"
        files, sel = select_t1_or_t2(t1_files, t2_files, args.t2_plate_dist)
        if args.bc_max_demos > 0:
            files = files[:args.bc_max_demos]
        dirs.append((oi, ci, bc_dir, files, sel))

    embs, props, acts, snips, objs = [], [], [], [], []
    tcps, tgts, tgt_rels, geos = [], [], [], []
    phs, ages, advs = [], [], []
    achunks, gchunks = [], []
    H = max(1, int(args.chunk)) if args.grip_cls else 1
    c_before, c_after = [], []
    n_phase = 1
    for _, _, _, files, _ in dirs:
        ph_peek = np.asarray(np.load(files[0], allow_pickle=True)["phase"], dtype=np.int64)
        if args.drop_raise:
            assert int(ph_peek.max()) + 1 == 9, \
                f"--drop_raise 只适用于 9 相位（含 raise）的旧演示，当前数据是 {int(ph_peek.max()) + 1} 相位"
            n_phase = 8
        else:
            n_phase = max(n_phase, int(ph_peek.max()) + 1)
    run_lens = [[] for _ in range(n_phase)]
    txt_parts = []
    total_files = sum(len(f) for _, _, _, f, _ in dirs)
    k = 0
    for oi, ci, bc_dir, files, sel in dirs:
        print(f"  [BC数据] carrot_{ci:02d}: 选 T1 {sel[0]} / T2 {sel[1]}，"
              f"丢弃（T2 缺失）{sel[2]}，实际载入 {len(files)} 条", flush=True)
        tvec = load_snapshot_text(args.record_dir, ci, torch.device("cpu"))[0].float()
        txt_parts.append(tvec)
        instr_set = set()
        for f in files:
            k += 1
            d = np.load(f, allow_pickle=True)
            a = np.asarray(d["actions"], dtype=np.float32)
            T = len(a)
            cut = release_index(a)
            emb = np.asarray(d["image_emb"], dtype=np.float16)             # [T,2176]
            q = np.asarray(d["qpos"], dtype=np.float32)                    # [T,8]
            tcp = np.asarray(d["tcp_p"], dtype=np.float32)                 # [T,3]
            obj = np.asarray(d["carrot_p"], dtype=np.float32)              # [T,3]
            ph = np.asarray(d["phase"], dtype=np.int64) if "phase" in d.files \
                else np.zeros(T, dtype=np.int64)
            if args.drop_raise:
                ph = np.where(ph >= 4, ph - 1, ph)
            age = np.zeros(T, dtype=np.int64)
            s = 0
            for t in range(1, cut + 2):
                if t > cut or ph[t] != ph[s]:
                    run_lens[int(ph[s])].append(t - s)
                    s = t
                if t <= cut:
                    age[t] = t - s
            A = np.concatenate([a, np.repeat(a[-1:], H, 0)], 0)
            tgt = _phase_end_tcp(tcp, ph)                                  # [T,3]
            prop = np.concatenate([q - q[0], tcp - tcp[0]], axis=1)        # [T,11]
            if args.use_vel:
                vel = np.zeros_like(tcp)
                vel[1:] = tcp[1:] - tcp[:-1]
                prop = np.concatenate([prop, vel], axis=1)                 # [T,14]
            sid = int(d["snapshot_index"]) + 100000 * oi
            instr_set.add(str(d["instruction"]))
            P = max(1, int(args.prop_hist or args.frame_stack))
            for t in range(cut + 1):
                stack = [emb[max(t - i, 0)] for i in range(max(1, args.frame_stack))]
                embs.append(np.concatenate(stack, axis=0))
                props.append(np.concatenate([prop[max(t - i, 0)] for i in range(P)], axis=0))
                acts.append(a[t])
                snips.append(sid)
                objs.append(oi)
                tcps.append(tcp[t])
                tgts.append(tgt[t])
                tgt_rels.append(tgt[t] - tcp[t])
                geos.append(obj[t] - tcp[t])
                phs.append(int(ph[t]))
                ages.append(int(age[t]))
                advs.append(int(t + 1 <= cut and int(ph[t + 1]) > int(ph[t])))
                if args.grip_cls:
                    achunks.append(A[t:t + H].reshape(-1))
                    gchunks.append((A[t:t + H, 6] < 0).astype(np.float32))
            c_before.append(float(d["c_before"]))
            c_after.append(float(d["c_after"]))
            if k % 200 == 0:
                print(f"  [BC数据] {k}/{total_files} 条演示，累计样本 {len(acts)}", flush=True)
        assert len(instr_set) == 1 or not args.use_text, (
            f"carrot_{ci:02d} 演示指令不唯一：{instr_set}")
        print(f"  [BC数据] carrot_{ci:02d}: {len(files)} 条演示，指令={instr_set}", flush=True)

    print(f"[BC数据] 演示={total_files}  样本={len(acts)}  物体={list(ids)}  n_phase={n_phase}"
          f"{'（旧 9 相位已去掉 raise）' if args.drop_raise else ''}", flush=True)
    plen = torch.full((n_phase,), 20.0)
    for p in range(n_phase):
        if run_lens[p]:
            plen[p] = max(1.0, float(np.percentile(
                np.asarray(run_lens[p], dtype=np.float32), 90)))

    img = torch.from_numpy(np.stack(embs))
    prop = torch.from_numpy(np.stack(props).astype(np.float32))
    act = torch.from_numpy(np.stack(acts).astype(np.float32))
    sid = torch.as_tensor(np.asarray(snips), dtype=torch.long)
    out = dict(img=img, prop=prop, act=act, sid=sid,
               txt=torch.stack(txt_parts) if txt_parts else torch.zeros(0, 1),
               obj=torch.as_tensor(np.asarray(objs), dtype=torch.long),
               tcp=torch.from_numpy(np.stack(tcps).astype(np.float32)),
               tgt=torch.from_numpy(np.stack(tgts).astype(np.float32)),
               tgt_rel=torch.from_numpy(np.stack(tgt_rels).astype(np.float32)),
               geo=torch.from_numpy(np.stack(geos).astype(np.float32)),
               phase=torch.as_tensor(np.asarray(phs), dtype=torch.long),
               phase_age=torch.as_tensor(np.asarray(ages), dtype=torch.long),
               advance=torch.as_tensor(np.asarray(advs), dtype=torch.float32),
               phase_len=plen, n_phase=n_phase,
               c_before=np.asarray(c_before), c_after=np.asarray(c_after),
               n_demo=total_files, carrot_ids=ids)
    if args.grip_cls:
        out["act_chunk"] = torch.from_numpy(np.stack(achunks).astype(np.float32))   # [N,7H]
        out["grip_chunk"] = torch.from_numpy(np.stack(gchunks).astype(np.float32))  # [N,H]
    return out


def _phase_end_tcp(tcp: np.ndarray, ph: np.ndarray) -> np.ndarray:
    T = len(tcp)
    out = np.asarray(tcp, dtype=np.float32).copy()
    s = 0
    for t in range(T):
        if t + 1 == T or ph[t + 1] != ph[s]:
            out[s:t + 1] = tcp[min(t + 1, T - 1)]
            s = t + 1
    return out


def split_train_val(sid: torch.Tensor, val_frac: float):
    step = max(2, int(round(1.0 / max(val_frac, 1e-6))))
    val = (sid % step) == 0
    if val_frac <= 0 or val.all() or (~val).all():
        val = torch.zeros_like(sid, dtype=torch.bool)
    return val


# ======================================================================================
# ======================================================================================
def train_bc(args: Args, dev: torch.device):
    ids = carrot_ids(args)
    tag = f"carrot_{ids[0]:02d}" if len(ids) == 1 else "carrot_multi"
    out_dir = Path(args.record_dir) / args.out_subdir / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_demos(args)
    img, prop, act, sid = data["img"], data["prop"], data["act"], data["sid"]
    N = len(act)
    val_mask = split_train_val(sid, args.bc_val_frac)
    tr = (~val_mask).nonzero(as_tuple=False).squeeze(-1)
    va = val_mask.nonzero(as_tuple=False).squeeze(-1)
    if args.smoke:
        tr = tr[:2000]
        va = va[:500]

    scale = torch.tensor(ACT_SCALE, dtype=torch.float32, device=dev)
    prop_mean = prop[tr].mean(dim=0, keepdim=True).to(dev)
    prop_std = prop[tr].std(dim=0, keepdim=True).clamp(min=1e-4).to(dev)
    act_n = act / scale.cpu()
    scale_xyz = float(ACT_SCALE[0])
    H = int(args.chunk) if args.grip_cls else 1
    act_chunk, grip_chunk = data.get("act_chunk"), data.get("grip_chunk")
    arm_idx = torch.tensor([i for i in range(7 * H) if i % 7 < 6], dtype=torch.long)
    arm_idx_dev = arm_idx.to(dev)
    if args.grip_cls:
        act_chunk_n = act_chunk / scale.cpu().repeat(H)
    tcp_all, tgt_all = data["tcp"], data["tgt"]
    phase_all = data["phase"]
    age_all = data["phase_age"]
    adv_all = data["advance"]
    tgt_rels, geo_all = data["tgt_rel"], data["geo"]
    if args.act_mode == "target":
        act_n[:, :3] = torch.clamp(tgt_rels, -scale_xyz, scale_xyz) / scale_xyz
    txt_part, obj_all = data["txt"].to(dev), data["obj"].to(dev)
    text = txt_part[:1]

    net = RNet(
        d_text=text.shape[1], d_img=img.shape[1] // args.frame_stack, d_prop=prop.shape[1],
        frames=args.frame_stack, use_text=args.use_text, use_proprio=args.use_proprio,
        d_text_proj=args.d_text_proj, d_img_proj=args.d_img_proj,
        d_prop_proj=args.d_prop_proj, hidden=args.hidden, n_hidden=args.n_hidden,
        dropout=args.dropout, init_std=args.init_std,
        act_mode=args.act_mode, aux_geo=args.aux_geo_coef > 0, scale_xyz=scale_xyz,
        chunk=args.chunk, grip_cls=args.grip_cls,
        temporal=args.temporal, t_layers=args.t_layers, t_heads=args.t_heads,
        prop_frames=max(1, int(args.prop_hist or args.frame_stack)),
        trunk_groups=args.trunk_groups, trunk_split=tuple(args.trunk_split),
        phase_head=args.phase_head, n_phase=int(data["n_phase"]), phase_adv=args.phase_adv,
        phase_min_age=tuple(args.phase_min_age) if args.phase_adv else (),
        phase_gate_arrive=tuple(args.phase_gate_arrive) if args.phase_adv else (),
        phase_lock=tuple(args.phase_lock) if args.phase_lock else (),
        wp_from=int(args.wp_from),
    ).to(dev)
    if net.tgt is not None:
        net.tgt_ref.copy_(tgt_all[tr].mean(dim=0).to(dev))
        print(f"[R] 目标头锚点 tgt_ref={net.tgt_ref.tolist()}", flush=True)
    phase_w = None
    if net.use_phase:
        ph_tr = phase_all[tr]
        cnt = torch.bincount(ph_tr, minlength=net.n_phase).float().clamp(min=1.0)
        for k in range(net.n_phase):
            m = ph_tr == k
            net.wp_ref[k].copy_((tgt_all[tr][m].mean(dim=0) if m.any()
                                 else tgt_all[tr].mean(dim=0)).to(dev))
        w = cnt.rsqrt()
        phase_w = (w / w.mean()).to(dev)
        pos_p = float(adv_all[tr].mean())
        adv_pw = torch.tensor(max(1.0, (1.0 - pos_p) / max(pos_p, 1e-6)), device=dev)
        net.phase_deadline.copy_(data["phase_len"].to(dev))
        n_ph = net.n_phase
        net.phase_deadline[n_ph - 4] = max(float(net.phase_deadline[n_ph - 4]),
                                           float(args.min_move_steps))
        net.phase_deadline[n_ph - 3] = max(float(net.phase_deadline[n_ph - 3]),
                                           float(args.min_lower_steps))
        print(f"[R] 相位头：wp_ref=\n{np.round(net.wp_ref.cpu().numpy(), 3)}"
              f"\n    相位计数={cnt.long().tolist()} 权重={np.round(phase_w.cpu().numpy(),3).tolist()}"
              + (f"\n    advance 正类占比={pos_p:.3f} pos_weight={float(adv_pw):.2f}"
                 if net.phase_adv else "")
              + f"\n    段长p90={net.phase_deadline.tolist()}"
              + (f" min_age={list(net.phase_min_age)} gate_arrive={list(net.phase_gate_arrive)}"
                 f" 预算need={net.phase_need.tolist()}" if net.phase_adv else ""),
              flush=True)
    n_param = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"[R] 可训练参数 {n_param/1e6:.2f}M | train={len(tr)} val={len(va)} "
          f"| act_mode={args.act_mode} aux_geo={args.aux_geo_coef > 0} "
          f"prop_dropout={args.prop_dropout} use_vel={args.use_vel}", flush=True)
    if net.act_mask is not None:
        print("[R] 相位动作掩码（x,y,z,r,p,yaw；0=锁死为 0）:\n"
              + "\n".join(f"    相位{k}: {net.phase_lock[k]}"
                          for k in range(net.n_phase)), flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.bc_lr,
                            weight_decay=args.bc_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.bc_epochs))
    bs = args.bc_batch
    t0 = time.time()

    def _fwd(idx, drop: float):
        pn = ((prop[idx].to(dev) - prop_mean) / prop_std) if args.use_proprio else None
        if pn is not None and drop > 0:
            keep = (torch.rand(len(idx), 1, device=dev) >= drop).float()
            pn = pn * keep
        out = net(img[idx].to(dev).float(), txt_part[obj_all[idx]], pn,
                  tcp=tcp_all[idx].to(dev), phase_age=age_all[idx].to(dev),
                  phase_now=phase_all[idx].to(dev),
                  phase_force=True)
        parts = {}
        if args.grip_cls:
            w_k = torch.tensor([args.off_decay ** k for k in range(H)], device=dev)
            w_off = w_k / w_k.mean()
            w_arm = w_off.repeat_interleave(6)
            arm_lab = act_chunk_n[idx].to(dev)[:, arm_idx_dev]
            elem = (0.5 * ((arm_lab - out["mu"]) / out["log_std"].exp()) ** 2
                    + out["log_std"] + 0.5 * math.log(2 * math.pi))
            nll = (elem * w_arm).sum(dim=-1).div(w_arm.sum()).mean() * arm_lab.shape[1]
            bce = (F.binary_cross_entropy_with_logits(
                out["grip"], grip_chunk[idx].to(dev), reduction="none") * w_off).mean()
            loss = nll + args.grip_coef * bce
            parts["nll"] = nll.detach()
            parts["bce"] = bce.detach()
        else:
            if net.use_phase:
                ph_lab = phase_all[idx].to(dev)
                ce = (F.binary_cross_entropy_with_logits(
                          out["phase_logits"].squeeze(-1), adv_all[idx].to(dev), pos_weight=adv_pw)
                      if net.phase_adv else
                      F.cross_entropy(out["phase_logits"], ph_lab, weight=phase_w))
                lab = act_n[idx].to(dev)
                ar = torch.arange(len(idx), device=dev)
                pm = (net.act_mask[ph_lab] if net.act_mask is not None
                      else torch.ones(len(idx), 6, device=dev))
                nll = masked_nll(lab[:, 3:6], out["mu"][:, 3:6],
                                 out["log_std"][3:6], pm[:, 3:6])
                lo = ph_lab < net.wp_from
                nll_xyz = torch.zeros((), device=dev)
                if bool(lo.any()):
                    nll_xyz = masked_nll(lab[lo, :3], out["mu"][lo, :3],
                                         out["log_std"][:3], pm[lo, :3])
                wp_loss = F.smooth_l1_loss(out["wp"][ar, ph_lab],
                                           tgt_all[idx].to(dev), beta=args.wp_beta)
                loss = nll + nll_xyz + args.wp_coef * wp_loss + args.phase_coef * ce
                parts["nll"] = nll.detach()
                parts["xyz"] = nll_xyz.detach()
                parts["wp"] = wp_loss.detach()
                parts["ce"] = ce.detach()
            else:
                nll = -gauss_logp(act_n[idx].to(dev), out["mu"], out["log_std"]).mean()
                loss = nll
                parts["nll"] = nll.detach()
        if args.aux_tgt_coef > 0 and "tgt" in out:
            at = args.aux_tgt_coef * F.smooth_l1_loss(
                out["tgt"], tgt_all[idx].to(dev), beta=scale_xyz)
            loss = loss + at
            parts["tgt"] = at.detach()
        if "geo" in out and args.aux_geo_coef > 0:
            ag = args.aux_geo_coef * F.smooth_l1_loss(
                out["geo"], geo_all[idx].to(dev), beta=scale_xyz)
            loss = loss + ag
            parts["geo"] = ag.detach()
        return out, loss, parts

    for ep in range(args.bc_epochs):
        net.train()
        perm = tr[torch.randperm(len(tr))]
        acc, nb = {}, 0
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            _, loss, parts = _fwd(idx, args.prop_dropout)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + float(v)
            nb += 1
        sched.step()

        net.eval()
        with torch.no_grad():
            vl, mae, nvb, gacc, pacc, wpmae, wpmae_all = 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0
            prate = 0.0
            for s in range(0, max(1, len(va)), max(bs, 1)):
                idx = va[s:s + bs]
                if len(idx) == 0:
                    continue
                out, _, _ = _fwd(idx, 0.0)
                if args.grip_cls:
                    lab = act_chunk_n[idx].to(dev)[:, arm_idx_dev]
                    gacc += (torch.sigmoid(out["grip"]) > 0.5).float().eq(
                        grip_chunk[idx].to(dev)).float().mean().item()
                    vl += -gauss_logp(lab, out["mu"], out["log_std"]).mean().item()
                    mae += (out["mu"] - lab).abs().mean().item()
                elif net.use_phase:
                    lab = act_n[idx].to(dev)
                    ph_lab = phase_all[idx].to(dev)
                    ar = torch.arange(len(idx), device=dev)
                    tgt_dev = tgt_all[idx].to(dev)
                    ce = (F.binary_cross_entropy_with_logits(
                              out["phase_logits"].squeeze(-1), adv_all[idx].to(dev),
                              pos_weight=adv_pw)
                          if net.phase_adv else
                          F.cross_entropy(out["phase_logits"], ph_lab, weight=phase_w))
                    lo = ph_lab < net.wp_from
                    pm = (net.act_mask[ph_lab] if net.act_mask is not None
                          else torch.ones(len(idx), 6, device=dev))
                    v = masked_nll(lab[:, 3:6], out["mu"][:, 3:6],
                                   out["log_std"][3:6], pm[:, 3:6])
                    if bool(lo.any()):
                        v = v + masked_nll(lab[lo, :3], out["mu"][lo, :3],
                                           out["log_std"][:3], pm[lo, :3])
                    v = v + args.wp_coef * F.smooth_l1_loss(
                        out["wp"][ar, ph_lab], tgt_dev, beta=args.wp_beta)
                    vl += (v + args.phase_coef * ce).item()
                    mae += ((out["mu"][:, 3:6] - lab[:, 3:6]).abs() * pm[:, 3:6]
                            ).sum().item() / max(1.0, float(pm[:, 3:6].sum()))
                    if net.phase_adv:
                        pa = out["phase_logits"].squeeze(-1) > 0
                        pacc += (pa == (adv_all[idx].to(dev) > 0.5)).float().mean().item()
                        prate += pa.float().mean().item()
                    else:
                        pacc += (out["phase"] == ph_lab).float().mean().item()
                    hi = ~lo
                    if bool(hi.any()):
                        wpmae += (out["wp"][ar[hi], ph_lab[hi]] - tgt_dev[hi]).abs().mean().item()
                    wpmae_all += (out["wp"][ar, ph_lab] - tgt_dev).abs().mean().item()
                else:
                    lab = act_n[idx].to(dev)
                    vl += -gauss_logp(lab, out["mu"], out["log_std"]).mean().item()
                    mae += (out["mu"] - lab).abs().mean().item()
                nvb += 1
            vl /= max(1, nvb)
            mae /= max(1, nvb)
            gacc /= max(1, nvb)
            pacc /= max(1, nvb)
            prate /= max(1, nvb)
            wpmae /= max(1, nvb)
            wpmae_all /= max(1, nvb)
        extra = " ".join(f"{k}={v/max(nb,1):.3f}" for k, v in acc.items() if k != "nll")
        print(f"[BC {ep+1}/{args.bc_epochs}] train(nll={acc.get('nll',0.0)/max(nb,1):+.4f} {extra}) "
              f"val_nll={vl:+.4f} val_mae(norm)={mae:.4f}"
              + (f" val_grip_acc={gacc:.3f}" if args.grip_cls else "")
              + ((f" val_adv_acc={pacc:.3f} val_adv_rate={prate:.3f}" if net.phase_adv
                  else f" val_ph_acc={pacc:.3f}") if net.use_phase else "")
              + (f" val_wp_mae(m)={wpmae:.4f}(>=wp_from) val_wp_mae_all(m)={wpmae_all:.4f}"
                 if net.use_phase else "")
              + f" {time.time()-t0:.0f}s", flush=True)
        if args.smoke:
            break

    ck = {
        "state_dict": net.state_dict(),
        "arch": net.arch,
        "act_scale": list(ACT_SCALE),
        "prop_mean": prop_mean.cpu(), "prop_std": prop_std.cpu(),
        "text": text.cpu(),
        "tau": args.tau,
        "n_demo": data["n_demo"],
        "c_before": data["c_before"], "c_after": data["c_after"],
        "args": vars(args),
    }
    torch.save(ck, out_dir / "bc.pt")
    print(f"[BC完成] → {out_dir/'bc.pt'}  演示 C_after med={np.median(data['c_after']):.3f} "
          f">=τ 占比={np.mean(np.asarray(data['c_after'])>=args.tau):.3f}", flush=True)


# ======================================================================================
# ======================================================================================
def build_env(args: Args, device_ordinal: int = 0):
    import simpler_env
    from simpler_env.env.simpler_wrapper import SimlerWrapper
    from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy
    from simpler_env.dcap_step1 import _resolve_base_vla

    policy = OpenVLAPolicy(args, device_id=device_ordinal)
    policy.prep_rollout()
    base_vla = _resolve_base_vla(policy.vla)
    wrapper = SimlerWrapper(args, unnorm_state=None)
    env = wrapper.env
    try:
        env.unwrapped.agent.controller.controllers["arm"].config.use_target = False
    except Exception:
        pass
    return env, policy, base_vla


def read_proprio(unwrapped, q_home, tcp_home, prev_tcp=None, use_vel: bool = False):
    q = unwrapped.agent.robot.get_qpos().to(torch.float32)
    p = unwrapped.agent.tcp.pose.p.to(torch.float32)
    parts = [q - q_home, p - tcp_home]
    if use_vel:
        parts.append(p - p if prev_tcp is None else p - prev_tcp.to(torch.float32))
    return torch.cat(parts, dim=1)


def reset_pool(unwrapped, pool, B, dev, rng, q_home, tcp_home, frames: int,
               use_vel: bool = False, prop_frames: int = 1):
    pick = torch.as_tensor(rng.integers(0, pool["states"].shape[0], size=B), device=dev)
    unwrapped.set_state(pool["states"][pick])
    _reset_ctrl_targets(unwrapped)
    img = pool["image"][pick].clone()
    img_hist = img.repeat(1, max(1, frames))
    tcp_now = unwrapped.agent.tcp.pose.p.to(torch.float32)
    prop = read_proprio(unwrapped, q_home, tcp_home, prev_tcp=None, use_vel=use_vel)
    prop_hist = prop.repeat(1, max(1, prop_frames)) if prop_frames > 1 else prop
    return img, img_hist, prop, pool["p"][pick].clone(), tcp_now, prop_hist, pool["goal"][pick].clone()


def compute_gae(rew, val, done, gamma, lam):
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    last = torch.zeros(rew.shape[1], device=rew.device)
    for t in reversed(range(T)):
        nv = torch.zeros_like(last) if t == T - 1 else val[t + 1]
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nv * nonterm - val[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + val


def stage1_reg_rows(buf):
    T, B = buf["rew"].shape
    N = T * B
    m = (buf["corr"] & (buf["corr_j"] == 1)).reshape(N)
    idx = m.nonzero(as_tuple=False).squeeze(-1)
    flat = {k: v.reshape(N, *v.shape[2:]) for k, v in buf.items()}
    return {"img": flat["img"][idx], "prop": flat["prop"][idx], "tcp": flat["tcp"][idx],
            "phase": flat["phase"][idx], "age": flat["age"][idx], "lab": flat["lab"][idx]}


def reg_update_stage1(net, rows, opt, args, text, dev):
    rows = [r for r in rows if r["lab"].shape[0] > 0]
    if not rows:
        return {"loss": 0.0, "err": 0.0, "pred": 0.0, "lab": 0.0, "n": 0}
    cat = {k: torch.cat([r[k] for r in rows], dim=0) for k in rows[0]}
    n = cat["lab"].shape[0]
    loss = torch.zeros((), device=dev)
    for _ in range(max(1, int(args.s1_reg_epochs))):
        order = torch.randperm(n, device=dev)
        ep, n_mb = torch.zeros((), device=dev), 0
        for s in range(0, n, args.minibatch):
            mb = order[s:s + args.minibatch]
            tl = text.expand(len(mb), -1) if args.use_text else None
            pk = (dict(phase_now=cat["phase"][mb], phase_age=cat["age"][mb])
                  if getattr(net, "use_phase", False) else {})
            out = net(cat["img"][mb], tl, cat["prop"][mb], tcp=cat["tcp"][mb],
                      stage1=True, **pk)
            el = F.smooth_l1_loss(out["mu_corr"][:, :2], cat["lab"][mb],
                                  beta=float(args.s1_reg_beta))
            opt.zero_grad()
            el.backward()
            opt.step()
            ep, n_mb = ep + el.detach(), n_mb + 1
        loss = ep / max(n_mb, 1)
    with torch.no_grad():
        tl = text.expand(n, -1) if args.use_text else None
        pk = (dict(phase_now=cat["phase"], phase_age=cat["age"])
              if getattr(net, "use_phase", False) else {})
        out = net(cat["img"], tl, cat["prop"], tcp=cat["tcp"], stage1=True, **pk)
        pred = out["mu_corr"][:, :2]
    mm = ACT_SCALE[0] * 1000.0
    med = cat["lab"].median(dim=0).values
    return {"loss": float(loss), "n": n,
            "err": float((pred - cat["lab"]).norm(dim=1).median()) * mm,
            "pred": float(pred.norm(dim=1).median()) * mm,
            "lab": float(cat["lab"].norm(dim=1).median()) * mm,
            "sd": float((cat["lab"] - med).norm(dim=1).median()) * mm}


def ppo_update(net, bc_ref, opt, buf, adv, valid, args, text, dev, stage1: bool = False):
    T, B = buf["rew"].shape
    N = T * B
    flat = {k: v.reshape(N, *v.shape[2:]) for k, v in buf.items()}
    adv_f = adv.reshape(N).clone()
    ret_f = (adv + buf["val"]).reshape(N)
    idx_valid = valid.reshape(N).nonzero(as_tuple=False).squeeze(-1)
    a = adv_f[idx_valid]
    adv_f[idx_valid] = (a - a.mean()) / (a.std() + 1e-8)

    stats = {"pi": 0.0, "v": 0.0, "ent": 0.0, "kl": 0.0, "klbc": 0.0}
    n_mb = 0
    stop = False
    for _ in range(args.ppo_epochs):
        if stop:
            break
        order = idx_valid[torch.randperm(len(idx_valid), device=dev)]
        for s in range(0, len(order), args.minibatch):
            mb = order[s:s + args.minibatch]
            tl = text.expand(len(mb), -1) if args.use_text else None
            ph_kw = (dict(phase_now=flat["phase"][mb], phase_age=flat["age"][mb])
                     if getattr(net, "use_phase", False) else {})
            out = net(flat["img"][mb], tl, flat["prop"][mb], tcp=flat["tcp"][mb],
                      stage1=stage1, **ph_kw)
            mu_out, ls_out = out["mu"], out["log_std"]
            if "corr" in flat:
                cm = flat["corr"][mb].unsqueeze(-1)
                if args.s1_corr_mode == "template" and "corr_j" in flat:
                    mu_t = corr_tmpl_mu(flat["corr_j"][mb], out["mu_corr"][:, :2],
                                        float(args.s1_corr_lift) / ACT_SCALE[2],
                                        float(args.s1_corr_press) / ACT_SCALE[2])
                    ls_t = corr_tmpl_ls(flat["corr_j"][mb], out["log_std_corr"][:2])
                    mu_out = torch.where(cm, mu_t, mu_out)
                    ls_out = torch.where(cm, ls_t, ls_out)
                else:
                    mu_out = torch.where(cm, out["mu_corr"], mu_out)
                    ls_out = torch.where(cm, out["log_std_corr"], ls_out)
                    if args.s1_corr_lat:
                        lat = torch.ones_like(mu_out)
                        lat[:, 2] = 0.0
                        mu_out = torch.where(cm, mu_out * lat, mu_out)
            logp = gauss_logp(flat["a_n"][mb], mu_out, ls_out)
            ratio = torch.exp(logp - flat["logp"][mb])
            A = adv_f[mb]
            pi_loss = -torch.min(ratio * A,
                                 torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * A).mean()
            v_loss = F.mse_loss(out["value"], ret_f[mb])
            ent = gauss_entropy(out["log_std"])
            if bc_ref is None:
                kl_bc = torch.zeros((), device=dev)
            else:
                with torch.no_grad():
                    ref = bc_ref(flat["img"][mb], tl, flat["prop"][mb], tcp=flat["tcp"][mb],
                                 **ph_kw)
                kl_bc = gauss_kl(out["mu"], out["log_std"], ref["mu"], ref["log_std"]).mean()
            loss = (pi_loss + args.value_coef * v_loss
                    + args.bc_kl_coef * kl_bc - args.entropy_coef * ent)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
            opt.step()
            with torch.no_grad():
                approx_kl = (flat["logp"][mb] - logp).mean()
            stats["pi"] += pi_loss.item(); stats["v"] += v_loss.item()
            stats["ent"] += float(ent); stats["kl"] += float(approx_kl)
            stats["klbc"] += float(kl_bc)
            n_mb += 1
            if approx_kl > args.target_kl:
                stop = True
                break
    for k in stats:
        stats[k] /= max(n_mb, 1)
    stats["nmb"] = n_mb
    return stats


def stage1_reward(d3: torch.Tensor, grasped: torch.Tensor, args: Args) -> torch.Tensor:
    base = torch.where(grasped, torch.ones_like(d3), torch.full_like(d3, -args.s1_pen))
    shape = args.s1_w_d3 * (1.0 - torch.clamp(d3 / max(args.s1_d3_norm, 1e-6), max=1.0))
    return base + shape


def merge_stage1(bufs, ss):
    buf = {k: torch.cat([b[k] for b in bufs], dim=0) for k in bufs[0]}
    s1 = {}
    for k, v in ss[0].items():
        s1[k] = (torch.cat([s[k] for s in ss], dim=0) if torch.is_tensor(v) else v)
    s1["T"] = max(s["T"] for s in ss)
    s1["n_corr"] = sum(s["n_corr"] for s in ss)
    return buf, s1


def rollout_stage1(net, args, unwrapped, pool, rng, q_home, tcp_home, prop_mean, prop_std,
                   text, carrot_actor, scale, B, dev, T_R, d_img, use_vel, pf, frames,
                   policy, base_vla, instruction):
    import cv2

    img_cur, img_hist, prop, _, tcp_now, prop_hist, _ = reset_pool(
        unwrapped, pool, B, dev, rng, q_home, tcp_home, frames, use_vel, prop_frames=pf)
    z0 = carrot_actor.pose.p.to(torch.float32)[:, 2].clone()
    use_phase = bool(getattr(net, "use_phase", False))
    phase_cur = torch.zeros(B, dtype=torch.long, device=dev)
    phase_age = torch.zeros(B, dtype=torch.long, device=dev)
    done_b = torch.zeros(B, dtype=torch.bool, device=dev)
    closed_seen = torch.zeros(B, dtype=torch.bool, device=dev)
    d3_close = torch.full((B,), float("inf"), device=dev)
    tcp_z_close = torch.zeros(B, device=dev)
    t_close = torch.full((B,), -1, dtype=torch.long, device=dev)
    t_lift = torch.full((B,), -1, dtype=torch.long, device=dev)
    ph3_steps = torch.zeros(B, dtype=torch.long, device=dev)
    last_t = torch.zeros(B, dtype=torch.long, device=dev)
    g_fin = torch.zeros(B, dtype=torch.bool, device=dev)
    obj_rise_fin = torch.zeros(B, device=dev)
    tcp_rise_fin = torch.zeros(B, device=dev)
    rew_pend = torch.zeros(T_R, B, device=dev)
    done_pend = torch.zeros(T_R, B, device=dev)
    rec = {k: [] for k in ("img", "prop", "tcp", "a_n", "logp", "val", "phase", "age",
                           "valid", "corr", "corr_j", "lab")}
    obj_z = carrot_actor.pose.p.to(torch.float32)[:, 2]
    corr_done = torch.zeros(B, dtype=torch.bool, device=dev)
    corr_left = torch.zeros(B, dtype=torch.long, device=dev)
    corr_j = torch.zeros(B, dtype=torch.long, device=dev)
    K_corr = max(1, int(args.s1_corr_steps))
    tmpl = str(args.s1_corr_mode) == "template"
    lift_n = float(args.s1_corr_lift) / ACT_SCALE[2]
    press_n = float(args.s1_corr_press) / ACT_SCALE[2]
    need_mm = torch.zeros(B, device=dev)
    delta_mm = torch.zeros(B, device=dev)
    xy_mode = str(args.s1_reward) == "xy"
    reg_mode = str(args.s1_alg) == "reg"
    lab = torch.zeros(B, 2, device=dev)
    d_pre = torch.zeros(B, device=dev)
    d_post = torch.zeros(B, device=dev)
    skipped = torch.zeros(B, dtype=torch.bool, device=dev)
    disp_mm = torch.zeros(B, device=dev)
    cosv = torch.zeros(B, device=dev)
    objm_mm = torch.zeros(B, device=dev)
    obj_pre = torch.zeros(B, 3, device=dev)
    n_corr = 0
    for t in range(T_R):
        forced = corr_done & (corr_left == 0) & (phase_cur == 1)
        if bool(forced.any()):
            phase_cur = torch.where(forced, torch.full_like(phase_cur, 2), phase_cur)
            phase_age = torch.where(forced, torch.zeros_like(phase_age), phase_age)
        live = ~done_b
        obs_prop = (prop_hist - prop_mean) / prop_std if args.use_proprio else None
        ph_in, ag_in = phase_cur.clone(), phase_age.clone()
        with torch.no_grad():
            out = net(img_hist, text.expand(B, -1) if args.use_text else None, obs_prop,
                      tcp=tcp_now, phase_now=phase_cur if use_phase else None,
                      phase_age=phase_age if use_phase else None,
                      stage1=True)
            do_corr = torch.zeros(B, dtype=torch.bool, device=dev)
            cj = corr_j.clone()
            mu_use, ls_use = out["mu"], out["log_std"]
            if use_phase:
                new_ph = torch.minimum(out["phase"], torch.full_like(out["phase"], 3))
                if getattr(net, "corr_head", False):
                    enter = ((new_ph > phase_cur) & (phase_cur == 1)
                             & (corr_left == 0) & (~corr_done) & live)
                    if float(args.s1_skip_mm) > 0.0 and bool(enter.any()):
                        op0 = carrot_actor.pose.p.to(torch.float32)
                        dy0 = (op0[:, :2] - tcp_now[:, :2]).norm(dim=1) * 1000.0
                        skipped = skipped | (enter & (dy0 < float(args.s1_skip_mm)))
                        enter = enter & (dy0 >= float(args.s1_skip_mm))
                    do_corr = (corr_left > 0) | enter
                    corr_done = corr_done | enter | skipped
                    corr_left = torch.where(enter, torch.full_like(corr_left, K_corr - 1),
                                            torch.clamp(corr_left - 1, min=0))
                    corr_j = torch.where(enter, torch.zeros_like(corr_j), corr_j)
                    cj = corr_j.clone()
                    advp = (new_ph > phase_cur) & (~do_corr)
                    if tmpl:
                        mu_t = corr_tmpl_mu(cj, out["mu_corr"][:, :2], lift_n, press_n)
                        ls_t = corr_tmpl_ls(cj, out["log_std_corr"][:2])
                        mu_use = torch.where(do_corr.unsqueeze(-1), mu_t, out["mu"])
                        ls_use = torch.where(do_corr.unsqueeze(-1), ls_t, out["log_std"])
                    else:
                        mu_use = torch.where(do_corr.unsqueeze(-1), out["mu_corr"], out["mu"])
                        ls_use = torch.where(do_corr.unsqueeze(-1), out["log_std_corr"],
                                             out["log_std"])
                        if args.s1_corr_lat:
                            lat = torch.ones_like(mu_use)
                            lat[:, 2] = 0.0
                            mu_use = torch.where(do_corr.unsqueeze(-1), mu_use * lat, mu_use)
                    if bool(enter.any()):
                        op = carrot_actor.pose.p.to(torch.float32)
                        nd = (op[:, :2] - tcp_now[:, :2]).norm(dim=1) * 1000.0
                        need_mm = torch.where(enter, nd, need_mm)
                    if bool((cj == 1).any()):
                        op1 = carrot_actor.pose.p.to(torch.float32)
                        dp = (tcp_now[:, :2] - op1[:, :2]).norm(dim=1) * 1000.0
                        d_pre = torch.where(cj == 1, dp, d_pre)
                        obj_pre = torch.where((cj == 1).unsqueeze(-1), op1, obj_pre)
                        if reg_mode:
                            v_w = torch.zeros(B, 3, device=dev)
                            v_w[:, :2] = op1[:, :2] - tcp_now[:, :2]
                            bxy = world_vec_to_base(unwrapped, v_w)[:, :2] / ACT_SCALE[0]
                            lab = torch.where((cj == 1).unsqueeze(-1), bxy, lab)
                    corr_j = corr_j + do_corr.long()
                else:
                    advp = new_ph > phase_cur
                phase_cur = torch.where(advp, torch.maximum(phase_cur, new_ph), phase_cur)
                phase_age = torch.where(advp, torch.zeros_like(phase_age), phase_age + 1)
            std = ls_use.exp()
            a_n = mu_use + std * torch.randn_like(mu_use)
            if use_phase:
                a_n[:, 6] = mu_use[:, 6]
            if args.s1_corr_lat and not tmpl:
                a_n[:, 2] = torch.where(do_corr, torch.zeros_like(a_n[:, 2]), a_n[:, 2])
            if reg_mode:
                a_n = torch.where(do_corr.unsqueeze(-1), mu_use, a_n)
            if tmpl:
                lat_step = do_corr & (cj == 1)
                delta_mm = torch.where(lat_step, a_n[:, :2].norm(dim=1) * (ACT_SCALE[0] * 1000.0),
                                       delta_mm)
            a_n[done_b, :6] = 0.0
            a_n[done_b, 6] = 1.0
            logp = gauss_logp(a_n, mu_use, ls_use)
            val = out["value"]
        valid_t = do_corr
        last_t = torch.where(valid_t, torch.full_like(last_t, t), last_t)
        n_corr += int(do_corr.sum())
        a = a_n * scale
        if use_phase:
            hi = phase_cur >= net.wp_from
            if bool(hi.any()):
                a[hi, :3] = world_vec_to_base(unwrapped, a[hi, :3])
        unwrapped.step(a)

        obj_p = carrot_actor.pose.p.to(torch.float32)
        tcp_p = unwrapped.agent.tcp.pose.p.to(torch.float32)
        obj_z = obj_p[:, 2]
        live = ~done_b
        if int(args.debug_steps) > 0 and bool(do_corr.any()):
            e = int(do_corr.nonzero(as_tuple=False)[0, 0])
            dv = tcp_p[e, :2] - tcp_now[e, :2]
            print(f"  [dbg t={t}] env{e} ph={int(phase_cur[e])} cj={int(cj[e])} "
                  f"cmd=({float(a_n[e, 0] * scale[0]) * 1000:+.1f},"
                  f"{float(a_n[e, 1] * scale[1]) * 1000:+.1f},"
                  f"{float(a_n[e, 2] * scale[2]) * 1000:+.1f})mm "
                  f"act=({float(dv[0]) * 1000:+.1f},{float(dv[1]) * 1000:+.1f},"
                  f"{float(tcp_p[e, 2] - tcp_now[e, 2]) * 1000:+.1f})mm "
                  f"tcpz={float(tcp_p[e, 2]):.3f} objz={float(obj_p[e, 2]):.3f} "
                  f"objxy=({float(obj_p[e, 0] - obj_pre[e, 0]) * 1000:+.1f},"
                  f"{float(obj_p[e, 1] - obj_pre[e, 1]) * 1000:+.1f})mm", flush=True)

        closed = a[:, 6] < 0
        newly = live & (~closed_seen) & closed
        if bool(newly.any()):
            d3_close = torch.where(newly, (tcp_p - obj_p).norm(dim=1), d3_close)
            tcp_z_close = torch.where(newly, tcp_p[:, 2], tcp_z_close)
            t_close = torch.where(newly, torch.full_like(t_close, t), t_close)
            closed_seen = closed_seen | newly
        in3 = live & (phase_cur == 3)
        ph3_steps = ph3_steps + in3.long()
        risen = in3 & (obj_z - z0 >= args.s1_grasp_rise)
        t_lift = torch.where(risen & (t_lift < 0), torch.full_like(t_lift, t), t_lift)

        if xy_mode:
            win_end = live & do_corr & (cj == 1)
            if bool(win_end.any()):
                d_now = (tcp_p[:, :2] - obj_p[:, :2]).norm(dim=1) * 1000.0
                dd = torch.clamp(d_pre - d_now, -float(args.s1_xy_clip),
                                 float(args.s1_xy_clip)) * float(args.s1_xy_scale)
                e = win_end.nonzero(as_tuple=False).squeeze(-1)
                rew_pend[t, e] += dd[e]
                done_pend[t, e] = 1.0
                d_post = torch.where(win_end, d_now, d_post)
                done_b = done_b | win_end
                dv = tcp_p[:, :2] - tcp_now[:, :2]
                dw = torch.zeros(B, 3, device=dev)
                dw[:, :2] = dv
                db = world_vec_to_base(unwrapped, dw)[:, :2]
                disp_mm = torch.where(win_end, dv.norm(dim=1) * 1000.0, disp_mm)
                cs = ((db * lab).sum(dim=1)
                      / ((db.norm(dim=1) + 1e-6) * (lab.norm(dim=1) + 1e-6)))
                cosv = torch.where(win_end, cs, cosv)
                objm_mm = torch.where(win_end, (obj_p[:, :2] - obj_pre[:, :2]).norm(dim=1) * 1000.0,
                                      objm_mm)

        rec["img"].append(img_hist.detach())
        rec["prop"].append(obs_prop.detach() if obs_prop is not None
                           else torch.zeros(B, 1, device=dev))
        rec["tcp"].append(tcp_now.detach())
        rec["a_n"].append(a_n.detach())
        rec["logp"].append(logp.detach())
        rec["val"].append(val.detach())
        rec["phase"].append(ph_in)
        rec["age"].append(ag_in)
        rec["valid"].append(valid_t)
        rec["corr"].append(valid_t.clone())
        rec["corr_j"].append(cj.clone())
        rec["lab"].append(lab.clone())

        if bool(live.any()):
            idx = live.nonzero(as_tuple=False).squeeze(-1)
            rgb = render_rgb(unwrapped)
            new_emb = encode_image(policy, base_vla, to224(rgb[idx], cv2),
                                   instruction, args.infer_batch).to(dev)
            img_cur = img_cur.clone()
            img_cur[idx] = new_emb
            img_hist = torch.cat([img_cur, img_hist[:, :-d_img]], dim=1)
        prop = read_proprio(unwrapped, q_home, tcp_home, prev_tcp=tcp_now, use_vel=use_vel)
        dpp = prop.shape[1]
        prop_hist = torch.cat([prop, prop_hist[:, :-dpp]], dim=1) if pf > 1 else prop
        tcp_now = tcp_p

        obj_rise = obj_z - z0
        tcp_rise = tcp_p[:, 2] - tcp_z_close
        g_now = (closed_seen & (obj_rise >= args.s1_grasp_rise)
                 & (tcp_rise >= obj_rise - args.s1_grip_lag))
        fin = live & (phase_cur == 3) & (ph3_steps >= args.s1_verify_steps) & (~xy_mode)
        if bool(fin.any()):
            r = stage1_reward(d3_close, g_now, args)
            e = fin.nonzero(as_tuple=False).squeeze(-1)
            rew_pend[last_t[e], e] += r[e]
            done_pend[last_t[e], e] = 1.0
            g_fin = g_fin | (g_now & fin)
            obj_rise_fin = torch.where(fin, obj_rise, obj_rise_fin)
            tcp_rise_fin = torch.where(fin, tcp_rise, tcp_rise_fin)
            done_b = done_b | fin
        if bool(done_b.all()):
            break

    still = (~done_b) & corr_done & (~skipped)
    if bool(still.any()):
        g_now = (closed_seen & (obj_rise >= args.s1_grasp_rise)
                 & (tcp_rise >= obj_rise - args.s1_grip_lag))
        r = (torch.zeros_like(d3_close) if xy_mode
             else stage1_reward(d3_close, g_now, args))
        e = still.nonzero(as_tuple=False).squeeze(-1)
        rew_pend[last_t[e], e] += r[e]
        done_pend[last_t[e], e] = 1.0
        g_fin = g_fin | (g_now & still)
        obj_rise_fin = torch.where(still, obj_rise, obj_rise_fin)
        tcp_rise_fin = torch.where(still, tcp_rise, tcp_rise_fin)
    n_T = len(rec["img"])
    buf = {k: torch.stack(v, dim=0) for k, v in rec.items()}
    buf["rew"], buf["done"] = rew_pend[:n_T], done_pend[:n_T]
    s1 = {"d3": d3_close, "g": g_fin, "t_close": t_close, "t_lift": t_lift,
          "ph3": ph3_steps, "T": n_T, "obj_rise": obj_rise_fin, "tcp_rise": tcp_rise_fin,
          "closed": closed_seen, "n_corr": n_corr, "entered": corr_done & (~skipped),
          "need_mm": need_mm, "delta_mm": delta_mm,
          "d_pre": d_pre, "d_post": d_post, "skipped": skipped,
          "disp_mm": disp_mm, "cos": cosv, "objm_mm": objm_mm}
    return buf, s1


def collect_stage1_data(args: Args, dev: torch.device):
    import cv2

    assert str(args.s1_corr_mode) == "template", \
        "s1data 只支持 template 窗口（res 窗口的窗口步动作依赖尚未训练的 corr 头）"
    ci = one_carrot(args, "s1data")
    cid = f"carrot_{ci:02d}"
    out_dir = Path(args.record_dir) / args.out_subdir / cid
    save_dir = out_dir / "ppo" / args.ppo_tag if args.ppo_tag else out_dir / "ppo"
    save_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.s1_data_path) if args.s1_data_path else save_dir / "s1data.pt"

    ck_path = args.init_ckpt or str(out_dir / "bc.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    arch = ck["arch"]
    if int(arch.get("chunk", 1)) > 1 or bool(arch.get("grip_cls", False)):
        raise NotImplementedError("chunk/grip_cls 结构暂不支持阶段一（先做 BC 闭环验证）")
    net = RNet(**arch).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    assert bool(getattr(net, "use_phase", False)), "阶段一需要相位头（BC 的 phase_head=True）"

    scale = torch.tensor(ACT_SCALE, dtype=torch.float32, device=dev)
    prop_mean = ck["prop_mean"].to(dev)
    prop_std = ck["prop_std"].to(dev)
    text = load_snapshot_text(args.record_dir, ci, dev)
    cap_ckpt = resolve_cap_ckpt(args.record_dir, ci, args.cap_ckpt)
    scorer = CapabilityScorer(cap_ckpt, dev)
    pool = load_pool(args.record_dir, ci, scorer, args.tau, args.filter_valid, dev,
                     bc_dir=args.bc_dir)

    env, policy, base_vla = build_env(args, 0)
    unwrapped = env.unwrapped
    for p in base_vla.parameters():
        p.requires_grad_(False)
    B = int(args.num_envs)
    eid = args.episode_id if args.episode_id >= 0 else read_episode_id(
        Path(args.record_dir) / "step1" / cid / "stats.yaml", fallback=ci)
    unwrapped.reset(options={"obj_set": args.obj_set,
                             "episode_id": torch.full((B,), int(eid), dtype=torch.long, device=dev)})
    snap_home(unwrapped, args.settle_a, args.settle_b)
    instruction = unwrapped.get_language_instruction()[0]
    q_home = unwrapped.agent.robot.get_qpos().to(torch.float32)[0:1].clone()
    tcp_home = unwrapped.agent.tcp.pose.p.to(torch.float32)[0:1].clone()
    carrot_actor = unwrapped.objs_carrot[unwrapped.source_obj_name]

    frames = max(1, int(arch.get("frames", 4)))
    pf = max(1, int(arch.get("prop_frames", 1)))
    use_vel = (int(arch["d_prop"]) // pf) > 11
    d_img = int(pool["image"].shape[1])

    ids = torch.arange(pool["states"].shape[0], device=dev)
    if args.s1_data_skip_val and float(args.bc_val_frac) > 0:
        step = max(2, int(round(1.0 / float(args.bc_val_frac))))
        ids = ids[(pool["sid"].reshape(-1) % step) != 0]
    if int(args.s1_data_limit) > 0:
        ids = ids[:int(args.s1_data_limit)]
    n_ids = int(ids.shape[0])
    print(f"[s1data] 快照={pool['states'].shape[0]} 采集={n_ids}"
          f"（{'已排除' if args.s1_data_skip_val else '未排除'}验证快照）"
          f" | 确定性 μ | 窗口 {args.s1_corr_steps} 步 template | tmax={args.s1_data_tmax}"
          f" | 存到 {data_path}", flush=True)

    K_corr = max(1, int(args.s1_corr_steps))
    tmpl_lift = float(args.s1_corr_lift) / ACT_SCALE[2]
    tmpl_press = float(args.s1_corr_press) / ACT_SCALE[2]
    skip_mm = float(args.s1_skip_mm)
    rec = {k: [] for k in ("sid", "img", "prop", "tcp", "phase", "age", "lab",
                           "d_pre", "skipped")}
    n_enter, n_skip, n_drop = 0, 0, 0
    t0 = time.time()
    pad = (-n_ids) % B
    if pad:
        ids = torch.cat([ids, ids[:pad]])
    for s in range(0, int(ids.shape[0]), B):
        bid = ids[s:s + B]
        unwrapped.set_state(pool["states"][bid])
        _reset_ctrl_targets(unwrapped)
        img_cur = pool["image"][bid].clone()
        img_hist = img_cur.repeat(1, frames)
        tcp_now = unwrapped.agent.tcp.pose.p.to(torch.float32)
        prop = read_proprio(unwrapped, q_home, tcp_home, prev_tcp=None, use_vel=use_vel)
        prop_hist = prop.repeat(1, pf) if pf > 1 else prop
        phase_cur = torch.zeros(B, dtype=torch.long, device=dev)
        phase_age = torch.zeros(B, dtype=torch.long, device=dev)
        done_b = torch.zeros(B, dtype=torch.bool, device=dev)
        corr_done = torch.zeros(B, dtype=torch.bool, device=dev)
        corr_left = torch.zeros(B, dtype=torch.long, device=dev)
        corr_j = torch.zeros(B, dtype=torch.long, device=dev)
        skip_b = torch.zeros(B, dtype=torch.bool, device=dev)
        for t in range(max(2, int(args.s1_data_tmax))):
            if bool(done_b.all()):
                break
            forced = corr_done & (corr_left == 0) & (phase_cur == 1)
            phase_cur = torch.where(forced, torch.full_like(phase_cur, 2), phase_cur)
            phase_age = torch.where(forced, torch.zeros_like(phase_age), phase_age)
            live = ~done_b
            obs_prop = (prop_hist - prop_mean) / prop_std
            ph_in, ag_in = phase_cur.clone(), phase_age.clone()
            with torch.no_grad():
                out = net(img_hist, text.expand(B, -1) if net.use_text else None, obs_prop,
                          tcp=tcp_now, phase_now=phase_cur, phase_age=phase_age, stage1=True)
                new_ph = torch.minimum(out["phase"], torch.full_like(out["phase"], 3))
                enter = ((new_ph > phase_cur) & (phase_cur == 1)
                         & (corr_left == 0) & (~corr_done) & live)
                if bool(enter.any()) and skip_mm > 0.0:
                    op0 = carrot_actor.pose.p.to(torch.float32)
                    dy0 = (op0[:, :2] - tcp_now[:, :2]).norm(dim=1) * 1000.0
                    skip_b = torch.where(enter, dy0 < skip_mm, skip_b)
                do_corr = (corr_left > 0) | enter
                corr_done = corr_done | enter
                corr_left = torch.where(enter, torch.full_like(corr_left, K_corr - 1),
                                        torch.clamp(corr_left - 1, min=0))
                corr_j = torch.where(enter, torch.zeros_like(corr_j), corr_j)
                cj = corr_j.clone()
                advp = (new_ph > phase_cur) & (~do_corr)
                phase_cur = torch.where(advp, torch.maximum(phase_cur, new_ph), phase_cur)
                phase_age = torch.where(advp, torch.zeros_like(phase_age), phase_age + 1)
                corr_j = corr_j + do_corr.long()
                m = live & (cj == 1)
                if bool(m.any()):
                    op = carrot_actor.pose.p.to(torch.float32)
                    dpre_mm = (tcp_now[:, :2] - op[:, :2]).norm(dim=1) * 1000.0
                    v_w = torch.zeros_like(tcp_now)
                    v_w[:, :2] = op[:, :2] - tcp_now[:, :2]
                    lab_b = world_vec_to_base(unwrapped, v_w)[:, :2] / ACT_SCALE[0]
                    e = m.nonzero(as_tuple=False).squeeze(-1)
                    rec["sid"].append(pool["sid"][bid[e]].detach())
                    rec["img"].append(img_hist[e].detach())
                    rec["prop"].append(obs_prop[e].detach())
                    rec["tcp"].append(tcp_now[e].detach())
                    rec["phase"].append(ph_in[e].detach())
                    rec["age"].append(ag_in[e].detach())
                    rec["lab"].append(lab_b[e].detach())
                    rec["d_pre"].append(dpre_mm[e].detach())
                    rec["skipped"].append(skip_b[e].detach())
                    done_b = done_b | m
                    n_enter += int(m.sum())
                mu_exec = out["mu"]
                if bool(do_corr.any()):
                    mu_exec = torch.where(
                        do_corr.unsqueeze(-1),
                        corr_tmpl_mu(cj, torch.zeros(B, 2, device=dev), tmpl_lift, tmpl_press),
                        mu_exec)
                a_n = mu_exec.clone()
                a_n[done_b, :6] = 0.0
                a_n[done_b, 6] = 1.0
                a = a_n * scale
                if bool((~done_b).any()):
                    unwrapped.step(a)
                tcp_p = unwrapped.agent.tcp.pose.p.to(torch.float32)
                live2 = ~done_b
                if bool(live2.any()):
                    idx2 = live2.nonzero(as_tuple=False).squeeze(-1)
                    rgb = render_rgb(unwrapped)
                    new_emb = encode_image(policy, base_vla, to224(rgb[idx2], cv2),
                                           instruction, args.infer_batch).to(dev)
                    img_cur = img_cur.clone()
                    img_cur[idx2] = new_emb
                    img_hist = torch.cat([img_cur, img_hist[:, :-d_img]], dim=1)
                prop = read_proprio(unwrapped, q_home, tcp_home, prev_tcp=tcp_now, use_vel=use_vel)
                prop_hist = torch.cat([prop, prop_hist[:, :-prop.shape[1]]], dim=1) \
                    if pf > 1 else prop
                tcp_now = tcp_p
        else:
            n_drop += int((~done_b).sum())
        n_skip += int(skip_b[done_b].sum())
        if (s // B) % 5 == 0:
            print(f"[s1data] {min(s + B, n_ids)}/{n_ids} 已采={n_enter} "
                  f"跳过={n_skip} 丢弃={n_drop} {time.time()-t0:.0f}s", flush=True)

    if not rec["sid"]:
        raise RuntimeError("没有采到任何样本：检查相位头/闸门或 tmax")
    data = {k: torch.cat(v, dim=0).cpu() for k, v in rec.items()}
    sid_np = data["sid"].numpy()
    _, first = np.unique(sid_np, return_index=True)
    first = np.sort(first)
    data = {k: v[torch.as_tensor(first)] for k, v in data.items()}
    meta = dict(frames=frames, prop_frames=pf, use_vel=use_vel, d_img=d_img,
                ck_path=ck_path, prop_mean=prop_mean.cpu(), prop_std=prop_std.cpu(),
                s1_corr_steps=K_corr, s1_corr_mode=str(args.s1_corr_mode),
                s1_corr_lift=float(args.s1_corr_lift), s1_corr_press=float(args.s1_corr_press),
                s1_corr_lat=bool(args.s1_corr_lat), s1_skip_mm=skip_mm,
                n_collected=int(data["sid"].shape[0]), n_dropped=n_drop, n_tmax=int(args.s1_data_tmax))
    data_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"data": data, "meta": meta}, data_path)
    mm = ACT_SCALE[0] * 1000.0
    n_kept = int((~data["skipped"]).sum())
    print(f"[s1data] 完成 样本={data['sid'].shape[0]}（skip阈值下可用 {n_kept}）"
          f" 丢弃={n_drop} 标签中位={float(data['lab'].norm(dim=1).median())*mm:.1f}mm "
          f"d前中位={float(data['d_pre'].median()):.1f}mm 用时={time.time()-t0:.0f}s", flush=True)
    print(f"[s1data] → {data_path}", flush=True)


def fit_stage1(args: Args, dev: torch.device):
    ci = one_carrot(args, "s1fit")
    cid = f"carrot_{ci:02d}"
    out_dir = Path(args.record_dir) / args.out_subdir / cid
    save_dir = out_dir / "ppo" / args.ppo_tag if args.ppo_tag else out_dir / "ppo"
    save_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.s1_data_path) if args.s1_data_path else save_dir / "s1data.pt"
    blob = torch.load(data_path, map_location="cpu", weights_only=False)
    d, meta = blob["data"], blob["meta"]
    ck = torch.load(args.init_ckpt or meta["ck_path"], map_location="cpu", weights_only=False)
    arch_p = dict(ck["arch"])
    arch_p["corr_head"] = True
    arch_p["corr_logstd_init"] = float(args.s1_logstd_init)
    net = RNet(**arch_p).to(dev)
    net.load_state_dict(ck["state_dict"], strict=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    for p in net.corr.parameters():
        p.requires_grad_(True)
    text = load_snapshot_text(args.record_dir, ci, dev)
    prop_mean = meta["prop_mean"].to(dev)
    prop_std = meta["prop_std"].to(dev)

    keep = torch.ones(d["sid"].shape[0], dtype=torch.bool)
    skip_mm = float(meta.get("s1_skip_mm", 0.0))
    if skip_mm > 0.0:
        keep = ~d["skipped"]
    d = {k: v[keep] for k, v in d.items()}
    n = int(d["sid"].shape[0])
    assert n > 0, "过滤后没有样本（检查 --s1_skip_mm 与采集口径）"

    img, prop, tcp = d["img"].to(dev), d["prop"].to(dev), d["tcp"].to(dev)
    ph, ag, lab = d["phase"].to(dev), d["age"].to(dev), d["lab"].to(dev)
    hs, mus = [], []
    with torch.no_grad():
        for s in range(0, n, 1024):
            sl = slice(s, s + 1024)
            out = net(img[sl], text.expand(img[sl].shape[0], -1) if net.use_text else None,
                      prop[sl], tcp=tcp[sl], phase_now=ph[sl], phase_age=ag[sl],
                      stage1=True, return_feat=True)
            hs.append(out["h"])
            mus.append(out["mu"][:, :2])
    h_all = torch.cat(hs, dim=0)
    mu_xy = torch.cat(mus, dim=0)
    tgt = lab - mu_xy
    print(f"[s1fit] 样本={n}（skip>{skip_mm:.0f}mm 的已排除）| 输入维={img.shape[1]} "
          f"| epochs={args.s1_fit_epochs} batch={args.s1_fit_batch} lr={args.s1_fit_lr} "
          f"| 目标中位={float(tgt.norm(dim=1).median())*ACT_SCALE[0]*1000:.1f}mm", flush=True)

    opt = torch.optim.Adam(net.corr.parameters(), lr=float(args.s1_fit_lr))
    epochs = max(1, int(args.s1_fit_epochs))
    bs = max(1, int(args.s1_fit_batch))
    last = {"loss": 0.0, "err": 0.0, "pred": 0.0, "sd": 0.0}
    for ep in range(epochs):
        order = torch.randperm(n, device=dev)
        ep_loss, n_mb = 0.0, 0
        for s in range(0, n, bs):
            mb = order[s:s + bs]
            el = F.smooth_l1_loss(net.corr(h_all[mb])[:, :2], tgt[mb],
                                  beta=float(args.s1_reg_beta))
            opt.zero_grad()
            el.backward()
            opt.step()
            ep_loss += float(el.detach())
            n_mb += 1
        if (ep + 1) % max(1, epochs // 10) == 0 or (ep + 1) == epochs:
            with torch.no_grad():
                pred = mu_xy + net.corr(h_all)[:, :2]
                mm = ACT_SCALE[0] * 1000.0
                med = lab.median(dim=0).values
                last = {"loss": ep_loss / max(n_mb, 1),
                        "err": float((pred - lab).norm(dim=1).median()) * mm,
                        "pred": float(pred.norm(dim=1).median()) * mm,
                        "sd": float((lab - med).norm(dim=1).median()) * mm}
            print(f"[s1fit] epoch {ep+1}/{epochs} loss={last['loss']:.4f} "
                  f"预测中位={last['pred']:.1f}mm 残差中位={last['err']:.1f}mm "
                  f"标签散={last['sd']:.1f}mm", flush=True)

    ck_blob = {"state_dict": net.state_dict(), "arch": net.arch,
               "act_scale": list(ACT_SCALE), "prop_mean": prop_mean.cpu(),
               "prop_std": prop_std.cpu(), "tau": args.tau, "args": vars(args),
               "s1_corr_lat": bool(meta.get("s1_corr_lat", False)),
               "s1_corr_steps": int(meta.get("s1_corr_steps", 3)),
               "s1_corr_mode": str(meta.get("s1_corr_mode", "template")),
               "s1_corr_lift": float(meta.get("s1_corr_lift", 0.02)),
               "s1_corr_press": float(meta.get("s1_corr_press", 0.0)),
               "s1_reward": str(args.s1_reward),
               "s1_skip_mm": skip_mm,
               "s1_alg": "reg_offline"}
    torch.save(ck_blob, save_dir / "r_policy.pt")
    print(f"[s1fit] 存盘 → {save_dir / 'r_policy.pt'} | 残差中位={last['err']:.1f}mm", flush=True)


def train_ppo(args: Args, dev: torch.device):
    import cv2

    ci = one_carrot(args, "ppo")
    cid = f"carrot_{ci:02d}"
    out_dir = Path(args.record_dir) / args.out_subdir / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    save_dir = out_dir / "ppo" / args.ppo_tag if args.ppo_tag else out_dir / "ppo"
    save_dir.mkdir(parents=True, exist_ok=True)
    ck_path = args.init_ckpt or str(out_dir / "bc.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    arch = ck["arch"]
    stage1 = int(args.ppo_stage) == 1
    arch_p = dict(arch)
    if stage1:
        assert not (str(args.s1_corr_mode) == "template" and int(args.s1_corr_steps) < 3), \
            "模板窗口需要 ≥3 步（抬→横移→压回）"
        arch_p["res_phases"] = tuple(int(p) for p in args.s1_res_phases)
        arch_p["corr_head"] = True
        arch_p["corr_logstd_init"] = float(args.s1_logstd_init)
    net = RNet(**arch_p).to(dev)
    net.load_state_dict(ck["state_dict"], strict=not stage1)
    if stage1:
        for nm, p in net.named_parameters():
            p.requires_grad_(nm.startswith("corr.") or nm.startswith("mu_res.")
                            or nm in ("log_std_res", "log_std_corr")
                            or nm.startswith("value_s1."))
        n_tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
        if str(args.s1_corr_mode) == "template":
            mode_txt = ("模板: 抬%.0f→横移→压回%.0f mm，只学 xy"
                        % (args.s1_corr_lift * 1000,
                           (args.s1_corr_lift + args.s1_corr_press) * 1000))
        else:
            mode_txt = "只修水平" if args.s1_corr_lat else "BC+δ，xyz 全可动"
        print(f"[S1][阶段1] 冻结 BC 权重，只训「矫正窗口」头（corr + log_std_corr）"
              f" + value_s1：{n_tr/1e3:.1f}k 可训参数 | 更新={args.s1_alg} "
              f"| 窗口 {args.s1_corr_steps} 步 [{mode_txt}] | 累积 {args.s1_accum} 轮更新一次",
              flush=True)
    bc_ref = copy.deepcopy(net).to(dev).eval()
    for p in bc_ref.parameters():
        p.requires_grad_(False)
    act_mode = arch.get("act_mode", "delta")
    pf = max(1, int(arch.get("prop_frames", 1)))
    d_prop_per = int(arch["d_prop"]) // pf
    use_vel = d_prop_per > 11
    if int(arch.get("chunk", 1)) > 1 or bool(arch.get("grip_cls", False)):
        raise NotImplementedError("chunk/grip_cls 结构暂不支持 PPO（先做 BC 闭环验证）")
    print(f"[PPO] 初始化自 {ck_path} | 参数 "
          f"{sum(p.numel() for p in net.parameters())/1e6:.2f}M | 存到 {save_dir} | "
          f"act_mode={act_mode} use_vel={use_vel}", flush=True)

    scale = torch.tensor(ACT_SCALE, dtype=torch.float32, device=dev)
    prop_mean = ck["prop_mean"].to(dev)
    prop_std = ck["prop_std"].to(dev)
    text = load_snapshot_text(args.record_dir, ci, dev)

    cap_ckpt = resolve_cap_ckpt(args.record_dir, ci, args.cap_ckpt)
    scorer = CapabilityScorer(cap_ckpt, dev)
    pool = load_pool(args.record_dir, ci, scorer, args.tau, args.filter_valid, dev,
                     bc_dir=args.bc_dir)

    env, policy, base_vla = build_env(args, 0)
    unwrapped = env.unwrapped
    for p in base_vla.parameters():
        p.requires_grad_(False)
    B = args.num_envs

    eid = args.episode_id if args.episode_id >= 0 else read_episode_id(
        Path(args.record_dir) / "step1" / cid / "stats.yaml", fallback=ci)
    eid_t = torch.full((B,), int(eid), dtype=torch.long, device=dev)
    unwrapped.reset(options={"obj_set": args.obj_set, "episode_id": eid_t})
    snap_home(unwrapped, args.settle_a, args.settle_b)
    instruction = unwrapped.get_language_instruction()[0]
    q_home = unwrapped.agent.robot.get_qpos().to(torch.float32)[0:1].clone()
    tcp_home = unwrapped.agent.tcp.pose.p.to(torch.float32)[0:1].clone()
    base_xy = torch.tensor([[unwrapped.agent.robot.pose.p[0, 0].item(),
                             unwrapped.agent.robot.pose.p[0, 1].item()]], device=dev)
    carrot_actor = unwrapped.objs_carrot[unwrapped.source_obj_name]
    ref_z = torch.tensor([[carrot_actor.pose.p[0, 2].item()]], device=dev)
    print(f"[env] instruction='{instruction}' base_xy={base_xy.tolist()} "
          f"ref_z={ref_z.tolist()}", flush=True)

    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad],
                           lr=(args.s1_lr if stage1 else args.lr))
    rng = np.random.default_rng(args.seed)
    n_updates = 2 if args.smoke else args.updates
    T_R = max(2, 4 if args.smoke else args.T_R)
    if stage1:
        T_R = max(T_R, args.s1_verify_steps + 20)
    t0 = time.time()

    d_img = int(pool["image"].shape[1])
    accum = max(1, int(args.s1_accum))
    pend_buf, pend_s1, n_upd = [], [], 0
    reg_rows = []
    for upd in range(n_updates):
        if stage1:
            buf, s1 = rollout_stage1(
                net, args, unwrapped, pool, rng, q_home, tcp_home, prop_mean, prop_std,
                text, carrot_actor, scale, B, dev, T_R, d_img, use_vel, pf,
                args.frame_stack, policy, base_vla, instruction)
            pend_buf.append(buf)
            pend_s1.append(s1)
            if len(pend_buf) < accum and (upd + 1) < n_updates:
                continue
            buf, s1 = merge_stage1(pend_buf, pend_s1)
            pend_buf, pend_s1 = [], []
            n_upd += 1
            if str(args.s1_alg) == "reg":
                reg_rows.append(stage1_reg_rows(buf))
                reg_rows = reg_rows[-max(1, int(args.s1_reg_replay)):]
                stats = reg_update_stage1(net, reg_rows, opt, args, text, dev)
            else:
                adv, _ = compute_gae(buf["rew"], buf["val"], buf["done"], 1.0, 1.0)
                stats = ppo_update(net, None, opt, buf, adv, buf["valid"], args, text, dev,
                                   stage1=True)
            if (upd + 1) % args.log_every == 0:
                d3 = s1["d3"]
                fin = torch.isfinite(d3)
                n = len(d3)
                st = s1["t_lift"] - s1["t_close"]
                st_ok = (s1["t_lift"] >= 0) & (s1["t_close"] >= 0)
                cl = s1["closed"]
                en = s1["entered"]
                dl = float(s1["delta_mm"][en].median()) if bool(en.any()) else -1.0
                nd = float(s1["need_mm"][en].median()) if bool(en.any()) else -1.0
                if str(args.s1_reward) == "xy":
                    body = (f"d前={nd:.0f}→d后={float(s1['d_post'][en].median()) if bool(en.any()) else -1:.0f}mm "
                            f"Δd={float((s1['d_pre'] - s1['d_post'])[en].median()) if bool(en.any()) else -1:+.1f}mm "
                            f"指令={dl:.0f}mm 实际={float(s1['disp_mm'][en].median()) if bool(en.any()) else -1:.0f}mm "
                            f"cos={float(s1['cos'][en].median()) if bool(en.any()) else 0:+.2f} "
                            f"物移={float(s1['objm_mm'][en].median()) if bool(en.any()) else -1:.0f}mm "
                            f"跳过={int(s1['skipped'].sum())} ")
                else:
                    body = (f"g={float(s1['g'].float().mean()):.2f} "
                            f"横移={dl:.0f}/需修={nd:.0f}mm "
                            f"d3闭爪={float(d3[fin].median())*1000 if bool(fin.any()) else -1:.0f}mm "
                            f"(≤20mm {int((d3[fin] <= 0.02).sum())}/{int(fin.sum())} 未闭爪 {int((~fin).sum())}) "
                            f"到5mm步={float(st[st_ok].float().median()) if bool(st_ok.any()) else -1:.0f} "
                            f"Δz物={float(s1['obj_rise'][cl].median())*1000 if bool(cl.any()) else -1:.0f}mm "
                            f"Δz爪={float(s1['tcp_rise'][cl].median())*1000 if bool(cl.any()) else -1:.0f}mm "
                            f"ph3步={float(s1['ph3'].float().mean()):.1f} ")
                print(f"[S1 roll {upd+1}/{n_updates} upd {n_upd}] 转移={s1['n_corr']} "
                      f"(窗口内每一步都入 buffer；标签在横移那一步) T={s1['T']} "
                      f"{time.time()-t0:.0f}s", flush=True)
                print(f"  {body}", flush=True)
                if str(args.s1_alg) == "reg":
                    print(f"  [reg] 样本={stats['n']} loss={stats['loss']:.4f} "
                          f"标签中位={stats['lab']:.1f}mm 标签散={stats['sd']:.1f}mm "
                          f"预测中位={stats['pred']:.1f}mm 残差中位={stats['err']:.1f}mm "
                          f"(epochs={args.s1_reg_epochs} replay={args.s1_reg_replay})",
                          flush=True)
                else:
                    print(f"  [ppo] pi={stats['pi']:+.3f} v={stats['v']:.3f} "
                          f"ent={stats['ent']:.2f} kl={stats['kl']:.4f} nmb={stats['nmb']}",
                          flush=True)
                if str(args.s1_reward) != "xy":
                    rz_o = (s1["obj_rise"] * 1000).round().long().tolist()
                    rz_t = (s1["tcp_rise"] * 1000).round().long().tolist()
                    print(f"  Δz物mm={rz_o}", flush=True)
                    print(f"  Δz爪mm={rz_t}", flush=True)
            if ((upd + 1) % args.save_every == 0 or (upd + 1) == n_updates):
                ck_blob = {"state_dict": net.state_dict(), "arch": net.arch,
                           "act_scale": list(ACT_SCALE), "prop_mean": prop_mean.cpu(),
                           "prop_std": prop_std.cpu(), "tau": args.tau, "args": vars(args),
                           "s1_corr_lat": bool(args.s1_corr_lat),
                           "s1_corr_steps": int(args.s1_corr_steps),
                           "s1_corr_mode": str(args.s1_corr_mode),
                           "s1_corr_lift": float(args.s1_corr_lift),
                           "s1_corr_press": float(args.s1_corr_press),
                           "s1_reward": str(args.s1_reward),
                           "s1_skip_mm": float(args.s1_skip_mm),
                           "s1_alg": str(args.s1_alg)}
                upd_ckpt = save_dir / f"r_policy_upd{upd+1:04d}.pt"
                torch.save(ck_blob, upd_ckpt)
                torch.save(ck_blob, save_dir / "r_policy.pt")
                print(f"[存盘] upd {n_upd}（roll {upd+1}）→ {upd_ckpt.name}", flush=True)
            continue
        img_cur, img_hist, prop, c_before, tcp_now, prop_hist, goal_xy = reset_pool(
            unwrapped, pool, B, dev, rng, q_home, tcp_home, args.frame_stack, use_vel,
            prop_frames=pf)
        ep_step = torch.zeros(B, dtype=torch.long, device=dev)
        released = torch.zeros(B, dtype=torch.bool, device=dev)
        grasped = torch.zeros(B, dtype=torch.bool, device=dev)
        t_rel = torch.zeros(B, dtype=torch.long, device=dev)
        dense_on = (args.dense_w1 or args.dense_w2 or args.dense_w3 or
                    args.release_bonus or args.dense_step_cost)
        shaping_on = bool(dense_on or args.grasp_bonus or args.premature_close_pen or
                          args.hold_near_pen or args.no_release_pen)
        obj_prev = carrot_actor.pose.p.to(torch.float32).clone()
        d_tcp_prev = (tcp_now - obj_prev).norm(dim=1)
        d_goal_prev = (obj_prev[:, :2] - goal_xy).norm(dim=1)
        lift_prev = torch.clamp(obj_prev[:, 2] - ref_z[:, 0], 0.0, 0.08)
        trans_sum = torch.zeros(B, device=dev)
        closed_prev = torch.zeros(B, dtype=torch.bool, device=dev)
        dense_acc = torch.zeros((), device=dev)
        part_acc = {k: torch.zeros((), device=dev) for k in ("grab", "prem", "hold", "rel")}

        rec = {k: [] for k in ("img", "prop", "tcp", "a_n", "logp", "val", "rew", "done", "valid",
                               "phase", "age")}
        use_phase = bool(getattr(net, "use_phase", False))
        phase_cur = torch.zeros(B, dtype=torch.long, device=dev)
        phase_age = torch.zeros(B, dtype=torch.long, device=dev)
        for t in range(T_R):
            valid_t = (~released).float()
            grasped_prev = grasped.clone()
            obs_hist = img_hist
            obs_prop = (prop_hist - prop_mean) / prop_std if args.use_proprio else None
            ph_in, ag_in = phase_cur.clone(), phase_age.clone()
            with torch.no_grad():
                out = net(obs_hist, text.expand(B, -1) if args.use_text else None, obs_prop,
                          tcp=tcp_now, phase_now=phase_cur if use_phase else None,
                          phase_age=phase_age if use_phase else None,
                          steps_left=torch.full((B,), max(0, T_R - 1 - t),
                                                dtype=torch.long, device=dev))
                if use_phase:
                    adv = out["phase"] > phase_cur
                    phase_cur = torch.maximum(phase_cur, out["phase"])
                    phase_age = torch.where(adv, torch.zeros_like(phase_age), phase_age + 1)
                std = out["log_std"].exp()
                a_n = out["mu"] + std * torch.randn_like(out["mu"])
                if use_phase:
                    a_n[:, 6] = out["mu"][:, 6]
                a_n[released, :6] = 0.0
                a_n[released, 6] = 1.0
                logp = gauss_logp(a_n, out["mu"], out["log_std"])
                val = out["value"]
            a = a_n * scale
            if use_phase:
                hi = phase_cur >= net.wp_from
                if bool(hi.any()):
                    a[hi, :3] = world_vec_to_base(unwrapped, a[hi, :3])
            elif act_mode == "target":
                a[:, :3] = world_vec_to_base(unwrapped, a[:, :3])
            unwrapped.step(a)

            obj_p = carrot_actor.pose.p.to(torch.float32)
            tcp_p = unwrapped.agent.tcp.pose.p.to(torch.float32)
            closed = a[:, 6] < 0
            near = (tcp_p - obj_p).norm(dim=1) < 0.04
            lifted = obj_p[:, 2] > ref_z[:, 0] + 0.015
            grasped |= (~released) & closed & (near | lifted)
            new_rel = (~released) & grasped & (a[:, 6] > 0) & (ep_step >= 1)
            released |= new_rel
            t_rel = torch.where(new_rel, ep_step + 1, t_rel)

            need = (~released)
            if bool(need.any()):
                idx = need.nonzero(as_tuple=False).squeeze(-1)
                rgb = render_rgb(unwrapped)
                new_emb = encode_image(policy, base_vla, to224(rgb[idx], cv2),
                                       instruction, args.infer_batch).to(dev)
                img_cur = img_cur.clone()
                img_cur[idx] = new_emb
                img_hist = torch.cat([img_cur, img_hist[:, :-d_img]], dim=1)
            prop = read_proprio(unwrapped, q_home, tcp_home, prev_tcp=tcp_now,
                                use_vel=use_vel)
            prop_hist = (torch.cat([prop, prop_hist[:, :-d_prop_per]], dim=1)
                         if pf > 1 else prop)
            ep_step = ep_step + 1
            tcp_prev = tcp_now
            tcp_now = tcp_p

            rec["img"].append(obs_hist.detach())
            rec["prop"].append(obs_prop.detach() if obs_prop is not None
                               else torch.zeros(B, 1, device=dev))
            rec["tcp"].append(tcp_prev.detach())
            rec["a_n"].append(a_n.detach())
            rec["logp"].append(logp.detach())
            rec["val"].append(val.detach())
            rec["phase"].append(ph_in)
            rec["age"].append(ag_in)
            if shaping_on:
                d_tcp_now = (tcp_p - obj_p).norm(dim=1)
                d_goal_now = (obj_p[:, :2] - goal_xy).norm(dim=1)
                lift_now = torch.clamp(obj_p[:, 2] - ref_z[:, 0], 0.0, 0.08)
                near_plate = (obj_p[:, :2] - goal_xy).norm(dim=1) < args.release_near
                new_grasp = (~grasped_prev) & grasped
                r_app = args.dense_w1 * (d_tcp_prev - d_tcp_now) * (~grasped_prev).float()
                r_tr = (args.dense_w2 * (d_goal_prev - d_goal_now) +
                        args.dense_w3 * (lift_now - lift_prev)) * grasped.float()
                r_bonus = args.release_bonus * (new_rel & near_plate).float()
                r_grab = args.grasp_bonus * new_grasp.float()
                prem = (~grasped) & closed & (~closed_prev) & (d_tcp_now > args.premature_dist)
                r_prem = -args.premature_close_pen * prem.float()
                r_hold = -args.hold_near_pen * (grasped & (~released) & near_plate).float()
                step_rew = (r_app + r_tr + r_grab + r_prem + r_bonus + r_hold -
                            args.dense_step_cost) * valid_t
                trans_sum = trans_sum + r_tr * valid_t
                d_tcp_prev, d_goal_prev, lift_prev = d_tcp_now, d_goal_now, lift_now
                closed_prev = closed.clone()
                dense_acc = dense_acc + step_rew.mean().detach()
                for k, r in (("grab", r_grab), ("prem", r_prem), ("hold", r_hold),
                             ("rel", r_bonus)):
                    part_acc[k] = part_acc[k] + r.mean().detach()
                rec["rew"].append(step_rew.detach())
            else:
                closed_prev = closed.clone()
                rec["rew"].append(torch.zeros(B, device=dev))
            rec["done"].append(torch.zeros(B, device=dev))
            rec["valid"].append(valid_t)

        snap_home(unwrapped, args.settle_a, args.settle_b)
        settle_object(unwrapped, carrot_actor, args)
        rgb = render_rgb(unwrapped)
        img_end = encode_image(policy, base_vla, to224(rgb, cv2), instruction,
                               args.infer_batch).to(dev)
        c_after = scorer(text.expand(B, -1), img_end)

        obj_p = carrot_actor.pose.p.to(torch.float32)
        rel = obj_p[:, :2] - base_xy
        fell = obj_p[:, 2] < (ref_z[:, 0] - 0.03)
        out_region = ((rel[:, 0] < args.x_min - 0.05) | (rel[:, 0] > args.x_max + 0.05) |
                      (rel[:, 1] < args.y_min - 0.05) | (rel[:, 1] > args.y_max + 0.05))
        failure = (fell | out_region).float()

        d_c = c_after - c_before
        d_c_eff = torch.sign(d_c) * torch.clamp(d_c.abs() - args.c_deadband, min=0.0)
        rel_ok = (t_rel > 0).float()
        d_c_eff = d_c_eff * rel_ok
        refund = trans_sum * (1.0 - rel_ok)
        no_rel = (grasped & (t_rel == 0)).float()
        rew = (d_c_eff - args.lam - args.fail_penalty * failure - refund
               - args.no_release_pen * no_rel)
        rec["rew"][-1] = rec["rew"][-1] + rew
        rec["done"][-1] = torch.ones(B, device=dev)

        buf = {
            "img": torch.stack(rec["img"], dim=0),
            "prop": torch.stack(rec["prop"], dim=0),
            "tcp": torch.stack(rec["tcp"], dim=0),
            "a_n": torch.stack(rec["a_n"], dim=0),
            "logp": torch.stack(rec["logp"], dim=0),
            "val": torch.stack(rec["val"], dim=0),
            "phase": torch.stack(rec["phase"], dim=0),
            "age": torch.stack(rec["age"], dim=0),
            "rew": torch.stack(rec["rew"], dim=0),
            "done": torch.stack(rec["done"], dim=0),
        }
        valid = torch.stack(rec["valid"], dim=0)
        adv, _ = compute_gae(buf["rew"], buf["val"], buf["done"], args.gamma, args.gae_lambda)
        stats = ppo_update(net, bc_ref, opt, buf, adv, valid, args, text, dev)

        if (upd + 1) % args.log_every == 0:
            sh_mean = float(dense_acc) / max(1, T_R)
            pa = {k: float(v) / max(1, T_R) for k, v in part_acc.items()}
            succ = float((c_after >= args.tau).float().mean())
            grasped_rate = float((t_rel > 0).float().mean())
            print(f"[upd {upd+1}/{n_updates}] R={rew.mean():+.4f} "
                  f"ΔC={d_c.mean():+.4f} (ΔC>0={float((d_c>0).float().mean()):.2f}) "
                  f"C_after={c_after.mean():.3f} succ={succ:.3f} "
                  f"抓取率={grasped_rate:.2f} 平均松手步={float(t_rel[t_rel>0].float().mean()) if int((t_rel>0).sum()) else 0:.1f} "
                  f"fail={failure.mean():.2f} pi={stats['pi']:+.4f} v={stats['v']:.3f} "
                  f"ent={stats['ent']:.2f} kl={stats['kl']:.4f} kl_bc={stats['klbc']:.4f} "
                  f"nmb={stats['nmb']} "
                  f"sh={sh_mean:+.4f} 退={refund.mean():+.3f} "
                  f"[抓={pa['grab']:+.4f} 早={pa['prem']:+.4f} "
                  f"持={pa['hold']:+.4f} 松={pa['rel']:+.4f} "
                  f"不松={args.no_release_pen * no_rel.mean():+.3f}] "
                  f"{time.time()-t0:.0f}s", flush=True)

        if (upd + 1) % args.save_every == 0 or (upd + 1) == n_updates:
            ck_blob = {"state_dict": net.state_dict(), "arch": net.arch,
                       "act_scale": list(ACT_SCALE), "prop_mean": prop_mean.cpu(),
                       "prop_std": prop_std.cpu(), "tau": args.tau, "args": vars(args)}
            upd_ckpt = save_dir / f"r_policy_upd{upd+1:04d}.pt"
            torch.save(ck_blob, upd_ckpt)
            torch.save(ck_blob, save_dir / "r_policy.pt")
            print(f"[存盘] upd {upd+1} → {upd_ckpt.name}", flush=True)
    print(f"[训练完成] 最新权重 → {save_dir / 'r_policy.pt'}"
          f"（历史快照 r_policy_updNNNN.pt）", flush=True)


# ======================================================================================
# ======================================================================================
def load_eval_snaps(args: Args):
    ci = one_carrot(args, "eval")
    cid = f"carrot_{ci:02d}"
    bc_dir = Path(args.bc_dir) if args.bc_dir else Path(args.record_dir) / "bc" / cid
    files = sorted(glob.glob(str(bc_dir / "demos" / "**" / "demo_*.npz"),
                            recursive=True))
    assert files, f"没有找到演示：{bc_dir}/demos/**/demo_*.npz"
    step = max(2, int(round(1.0 / max(args.bc_val_frac, 1e-6))))
    out = {k: [] for k in ("state", "img0", "q0", "tcp0", "c_before", "c_after",
                           "sid", "eid", "rel", "target_xy", "final_xy",
                           "target_yaw", "final_yaw", "yaw_before", "base_xy",
                           "demo_ph_steps", "snap_xy")}
    instr = ""
    for f in files:
        d = np.load(f, allow_pickle=True)
        sid = int(d["snapshot_index"])
        if args.bc_val_frac > 0 and sid % step != 0:
            continue
        a = np.asarray(d["actions"], dtype=np.float32)
        out["state"].append(np.asarray(d["snapshot_state"], dtype=np.float32))
        out["img0"].append(np.asarray(d["image_emb"][0], dtype=np.float32))
        out["q0"].append(np.asarray(d["qpos"][0], dtype=np.float32))
        out["tcp0"].append(np.asarray(d["tcp_p"][0], dtype=np.float32))
        out["c_before"].append(float(d["c_before"]))
        out["c_after"].append(float(d["c_after"]))
        out["sid"].append(sid)
        out["eid"].append(int(d["episode_id"]))
        out["rel"].append(release_index(a))
        fin = np.asarray(d["final_carrot_xy_rel"], np.float32) \
            + np.asarray(d["base_xy"], np.float32)
        out["final_xy"].append(fin)
        out["target_xy"].append(np.asarray(d["target_xy_world"], dtype=np.float32)
                                if "target_xy_world" in d else np.array([np.nan, np.nan], np.float32))
        out["target_yaw"].append(float(d["target_yaw_deg"]) if "target_yaw_deg" in d else np.nan)
        out["final_yaw"].append(float(d["yaw_after"]) if "yaw_after" in d else np.nan)
        out["yaw_before"].append(float(d["yaw_before"]) if "yaw_before" in d else np.nan)
        out["base_xy"].append(np.asarray(d["base_xy"], dtype=np.float32)[:2]
                              if "base_xy" in d else np.array([np.nan, np.nan], np.float32))
        out["demo_ph_steps"].append(
            np.bincount(np.asarray(d["phase"], np.int64), minlength=9)[:9].astype(np.int16))
        out["snap_xy"].append(np.asarray(d["snap_xy_rel"], np.float32)[:2]
                              if "snap_xy_rel" in d else np.array([np.nan, np.nan], np.float32))
        instr = str(d["instruction"])
    assert out["sid"], "验证集为空（检查 --bc_val_frac）"
    if args.eval_n > 0:
        for k in list(out.keys()):
            out[k] = out[k][:args.eval_n]
    out["state"] = np.stack(out["state"])
    out["img0"] = np.stack(out["img0"])
    out["q0"] = np.stack(out["q0"])
    out["tcp0"] = np.stack(out["tcp0"])
    out["target_xy"] = np.stack(out["target_xy"])
    out["final_xy"] = np.stack(out["final_xy"])
    out["base_xy"] = np.stack(out["base_xy"])
    out["demo_ph_steps"] = np.stack(out["demo_ph_steps"])
    out["snap_xy"] = np.stack(out["snap_xy"])
    for k in ("c_before", "c_after", "sid", "eid", "rel",
              "target_yaw", "final_yaw", "yaw_before"):
        out[k] = np.asarray(out[k], dtype=np.float32 if k != "rel" else None)
    out["instr"] = instr
    return out


def load_test_snaps(args: Args, scorer: CapabilityScorer, dev):
    ci = one_carrot(args, "eval")
    cid = f"carrot_{ci:02d}"
    root = Path(args.test_dir)
    snap = np.load(root / "step1" / cid / "snapshots.npz", allow_pickle=True)
    lab = np.load(root / "step2" / cid / "results.npz", allow_pickle=True)
    p_hat = np.asarray(lab["p_success_hat"], dtype=np.float32).reshape(-1)
    n_snap = len(np.asarray(snap["carrot_x"]))
    sel = (np.asarray(lab["snapshot_index"]).astype(np.int64)
           if "snapshot_index" in lab.files
           else np.arange(len(p_hat), dtype=np.int64))
    p_by_snap = np.full(n_snap, np.nan, dtype=np.float32)
    p_by_snap[sel] = p_hat
    ok = np.ones(len(sel), dtype=bool)
    if args.filter_valid:
        ok &= (np.asarray(snap["on_table"]).astype(bool)[sel]
               & np.asarray(snap["in_frame"]).astype(bool)[sel])
    idx = sel[ok]
    text_np = np.asarray(snap["text_emb"], dtype=np.float32)[idx]
    img_np = np.asarray(snap["image_emb"], dtype=np.float32)[idx]
    with torch.no_grad():
        t = torch.as_tensor(text_np, device=dev)
        im = torch.as_tensor(img_np, device=dev)
        c_before = torch.cat([scorer(t[s:s + 512], im[s:s + 512])
                              for s in range(0, len(idx), 512)]).cpu().numpy()
    if args.test_only_fail:
        keep = c_before < args.tau
        idx, text_np, img_np = idx[keep], text_np[keep], img_np[keep]
        c_before = c_before[keep]
    assert len(idx) > 0, (f"测试集 {root}/{cid} 在 C<τ={args.tau} 下没有快照"
                          f"（检查 C 权重、on_table/in_frame 或 --no-test_only_fail）")
    n = len(idx)

    with open(root / "step1" / cid / "stats.yaml") as f:
        stats = yaml.safe_load(f)
    base = np.asarray(stats.get("base_xy", [np.nan, np.nan]), np.float32)[:2]
    snap_xy = np.stack([np.asarray(snap["carrot_x"], np.float32)[idx] - base[0],
                        np.asarray(snap["carrot_y"], np.float32)[idx] - base[1]], axis=1)
    print(f"[测试] {root}/{cid}: 快照 {n_snap} / 标签 {len(p_hat)} / 有效 {n}"
          f"（filter_valid={args.filter_valid}, C<τ={args.tau}: "
          f"{args.test_only_fail}；其中 VLA 单次失败 p̂=0 占 "
          f"{float(np.nanmean((p_by_snap[idx] < 0.5).astype(np.float32))) if n else 0:.3f}）",
          flush=True)

    out = {
        "state": np.asarray(snap["states"], dtype=np.float32)[idx],
        "img0": img_np,
        "q0": np.zeros((n, 8), dtype=np.float32),
        "tcp0": np.zeros((n, 3), dtype=np.float32),
        "c_before": c_before.astype(np.float32),
        "c_after": np.full(n, np.nan, dtype=np.float32),
        "sid": idx,
        "eid": np.full(n, int(stats.get("episode_id", ci)), dtype=np.int64),
        "rel": np.full(n, -1.0, dtype=np.float32),
        "target_xy": np.full((n, 2), np.nan, dtype=np.float32),
        "final_xy": np.full((n, 2), np.nan, dtype=np.float32),
        "target_yaw": np.full(n, np.nan, dtype=np.float32),
        "final_yaw": np.full(n, np.nan, dtype=np.float32),
        "yaw_before": np.asarray(snap["yaw_deg"], dtype=np.float32)[idx],
        "base_xy": np.repeat(base[None], n, axis=0),
        "demo_ph_steps": np.zeros((n, 9), dtype=np.int16),
        "snap_xy": snap_xy,
        "instr": str(stats["instruction"]),
    }
    if args.eval_n > 0:
        for k in list(out.keys()):
            if isinstance(out[k], np.ndarray):
                out[k] = out[k][:args.eval_n]
    return out


def eval_ckpt_tag(init_ckpt: str) -> str:
    if not init_ckpt:
        return "bc"
    p = Path(init_ckpt)
    stem = p.stem
    if stem == "r_policy":
        stem = ""
    elif stem.startswith("r_policy_"):
        stem = stem[len("r_policy_"):]
    if p.parent.parent.name == "ppo":
        return f"{p.parent.name}_{stem}" if stem else p.parent.name
    return stem or p.parent.name


def _yaw_deg_from_quat_t(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.rad2deg(torch.atan2(2.0 * (w * z + x * y),
                                     1.0 - 2.0 * (y * y + z * z)))


def _wrap180_t(a: torch.Tensor) -> torch.Tensor:
    return (a + 180.0) % 360.0 - 180.0


def load_global_targets(bc_dir: Path, base_xy) -> Tuple[np.ndarray, np.ndarray]:
    f = Path(bc_dir) / "global_target.json"
    if not f.exists():
        return None, None
    spec = ""
    try:
        spec = str(json.loads(f.read_text()).get("global_target", ""))
    except Exception:
        spec = f.read_text().strip()
    if not spec:
        return None, None
    xy, yaw = [], []
    for part in spec.split(";"):
        v = [float(t) for t in part.split(",")]
        xy.append(v[:2])
        yaw.append(v[2] if len(v) > 2 else 0.0)
    xy = np.asarray(xy, np.float32)
    if np.isfinite(np.asarray(base_xy, np.float32)).all():
        xy = xy + np.asarray(base_xy, np.float32)[None, :2]
    return xy, np.asarray(yaw, np.float32)


def save_xyyaw_plot(path: Path, args, snap_xy: np.ndarray, yaw_before: np.ndarray,
                    final_xy_rel: np.ndarray, yaw_final: np.ndarray,
                    tgt_xy_rel: np.ndarray, tgt_yaw: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    arrow_len = 0.015
    tgt_len = 0.035

    def draw(ax, xy, yaw, title):
        x0, x1 = float(args.x_min), float(args.x_max)
        y0, y1 = float(args.y_min), float(args.y_max)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               edgecolor="0.55", lw=1.2, ls="--",
                               label="Sampling region"))
        ok = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1]) & np.isfinite(yaw)
        ax.scatter(xy[ok, 0], xy[ok, 1], s=12, c="#1f77b4", alpha=0.45,
                   linewidths=0, label=f"Test points (n={int(ok.sum())})", zorder=3)
        if bool(ok.any()):
            ax.quiver(xy[ok, 0], xy[ok, 1], np.cos(np.deg2rad(yaw[ok])),
                      np.sin(np.deg2rad(yaw[ok])), color="#1f77b4", alpha=0.5,
                      angles="xy", scale_units="xy", scale=1.0 / arrow_len,
                      width=0.002, headwidth=3, headlength=4, zorder=3)
        for k in range(len(tgt_xy_rel)):
            tx, ty = float(tgt_xy_rel[k, 0]), float(tgt_xy_rel[k, 1])
            ax.scatter([tx], [ty], marker="*", s=260, c="#d62728", zorder=5,
                       edgecolors="white", linewidths=0.8,
                       label="Targets" if k == 0 else None)
            a = np.deg2rad(float(tgt_yaw[k]))
            ax.quiver([tx], [ty], [np.cos(a)], [np.sin(a)], color="#d62728",
                      angles="xy", scale_units="xy", scale=1.0 / tgt_len,
                      width=0.0035, headwidth=3, headlength=4, zorder=6)
            ax.annotate(f"T{k} ({tx:+.3f}, {ty:+.3f}) yaw {float(tgt_yaw[k]):+.1f} deg",
                        (tx, ty), textcoords="offset points", xytext=(6, 6),
                        fontsize=8, color="#d62728")
        ax.set_xlim(x0 - 0.02, x1 + 0.02)
        ax.set_ylim(y0 - 0.02, y1 + 0.02)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m, base frame)")
        ax.set_ylabel("y (m, base frame)")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    fig, axes = plt.subplots(1, 2, figsize=(13, 7.6), constrained_layout=True)
    draw(axes[0], snap_xy, yaw_before, f"Before transport (snapshots, n={len(snap_xy)})")
    draw(axes[1], final_xy_rel, yaw_final,
         f"After transport (rollout final, n={len(final_xy_rel)})")
    fig.suptitle("Object placement: before vs after (base frame)", fontsize=13)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train_eval(args: Args, dev: torch.device):
    import cv2

    ci = one_carrot(args, "eval")
    cid = f"carrot_{ci:02d}"
    out_dir = Path(args.record_dir) / args.out_subdir / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = args.init_ckpt or str(out_dir / "bc.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    arch = ck["arch"]
    net = RNet(**arch).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    scale = torch.tensor(ACT_SCALE, dtype=torch.float32, device=dev)
    prop_mean = ck["prop_mean"].to(dev)
    prop_std = ck["prop_std"].to(dev)
    act_mode = arch.get("act_mode", "delta")
    pf = max(1, int(arch.get("prop_frames", 1)))
    d_prop_per = int(arch["d_prop"]) // pf
    use_vel = d_prop_per > 11
    chunk = int(arch.get("chunk", 1))
    grip_cls = bool(arch.get("grip_cls", False))
    if "s1_corr_lat" in ck:
        args.s1_corr_lat = bool(ck["s1_corr_lat"])
    if "s1_corr_steps" in ck:
        args.s1_corr_steps = int(ck["s1_corr_steps"])
    if "s1_corr_mode" in ck:
        args.s1_corr_mode = str(ck["s1_corr_mode"])
    if "s1_corr_lift" in ck:
        args.s1_corr_lift = float(ck["s1_corr_lift"])
    if "s1_corr_press" in ck:
        args.s1_corr_press = float(ck["s1_corr_press"])
    if "s1_skip_mm" in ck:
        args.s1_skip_mm = float(ck["s1_skip_mm"])
    print(f"[评估] 权重 {ck_path} | 确定性={not args.eval_stochastic} | "
          f"act_mode={act_mode} use_vel={use_vel} chunk={chunk} grip_cls={grip_cls} "
          f"corr_head={arch.get('corr_head', False)} 窗口={args.s1_corr_steps}步 "
          f"mode={args.s1_corr_mode} lift={args.s1_corr_lift*1000:.0f}mm "
          f"press={args.s1_corr_press*1000:.0f}mm corr_lat={args.s1_corr_lat}", flush=True)

    is_test = bool(args.test_dir)
    cap_ckpt = resolve_cap_ckpt(args.record_dir, ci, args.cap_ckpt)
    scorer = CapabilityScorer(cap_ckpt, dev)
    text = load_snapshot_text(args.test_dir if is_test else args.record_dir,
                              ci, dev)
    data = load_test_snaps(args, scorer, dev) if is_test else load_eval_snaps(args)

    env, policy, base_vla = build_env(args, 0)
    unwrapped = env.unwrapped
    for p in base_vla.parameters():
        p.requires_grad_(False)
    instruction = data["instr"]

    n = len(data["sid"])
    B = min(args.num_envs, n)
    T_R = max(2, args.T_R)
    pad = (-n) % B
    if pad:
        for k in ("state", "img0", "q0", "tcp0", "c_before", "c_after", "sid", "eid", "rel",
                  "target_xy", "final_xy", "target_yaw", "final_yaw", "yaw_before", "base_xy",
                  "demo_ph_steps", "snap_xy"):
            data[k] = np.concatenate([data[k], data[k][:pad]])
    n_run = n + pad
    q0 = torch.from_numpy(data["q0"]).to(dev)
    tcp0 = torch.from_numpy(data["tcp0"]).to(dev)
    states = torch.from_numpy(data["state"]).to(dev)
    img_all = torch.from_numpy(data["img0"]).to(dev)
    c_before = torch.from_numpy(data["c_before"]).to(dev)
    tgt_xy_all = torch.from_numpy(data["target_xy"]).to(dev)
    fin_xy_all = torch.from_numpy(data["final_xy"]).to(dev)
    tgt_yaw_all = torch.from_numpy(data["target_yaw"]).to(dev).float()
    fin_yaw_all = torch.from_numpy(data["final_yaw"]).to(dev).float()
    yaw0_all = torch.from_numpy(data["yaw_before"]).to(dev).float()
    base_xy_med = np.nanmedian(np.asarray(data["base_xy"], np.float32), axis=0) \
        if len(data["base_xy"]) else np.array([np.nan, np.nan], np.float32)
    tw_xy, tw_yaw = None, None
    if not is_test:
        tw_xy, tw_yaw = load_global_targets(
            Path(args.bc_dir) if args.bc_dir else Path(args.record_dir) / "bc" / cid,
            base_xy_med)
        if tw_xy is not None:
            print("[评估] 全局目标点：" + " | ".join(
                f"#{k} ({x:+.4f},{y:+.4f}) yaw={a:+.1f}°"
                for k, (x, y, a) in enumerate(zip(tw_xy[:, 0], tw_xy[:, 1], tw_yaw))), flush=True)
        else:
            print("[评估] 未找到 global_target.json，角度偏差按每条演示自身的 target_yaw 统计", flush=True)
        print(f"[评估] 验证集 n={n}（batch={B}, T_R={T_R}）", flush=True)
    else:
        print(f"[评估] 测试集 n={n}（{args.test_dir}，只含 VLA 失败快照；"
              f"batch={B}, T_R={T_R}）", flush=True)

    vd_n = max(0, min(int(args.video_n), n, B))
    slow_k = max(1, int(args.video_slow))
    vid_dir = (Path(args.video_out) if args.video_out
               else out_dir / "videos" / f"eval_{eval_ckpt_tag(args.init_ckpt)}")
    if vd_n > 0:
        vid_dir.mkdir(parents=True, exist_ok=True)
        print(f"[视频] 保存前 {vd_n} 条 rollout → {vid_dir} "
              f"(fps={max(1, int(args.video_fps))}, 慢放 ×{slow_k})", flush=True)


    demo_ref = None
    if args.debug_steps > 0:
        cid_d = f"carrot_{ci:02d}"
        bc_d = Path(args.bc_dir) if args.bc_dir else Path(args.record_dir) / "bc" / cid_d
        sid0 = int(data["sid"][0])
        for f in sorted(glob.glob(str(bc_d / "demos" / "**" / "demo_*.npz"),
                                  recursive=True)):
            dd = np.load(f, allow_pickle=True)
            if int(dd["snapshot_index"]) == sid0:
                demo_ref = dict(act=np.asarray(dd["actions"], np.float32),
                                tcp=np.asarray(dd["tcp_p"], np.float32),
                                ph=np.asarray(dd["phase"], np.int64),
                                obj=np.asarray(dd["carrot_p"], np.float32),
                                q=np.asarray(dd["qpos"], np.float32),
                                emb=np.asarray(dd["image_emb"], np.float32))
                break
        print(f"[调试] 对照演示 sid={sid0} 步数={0 if demo_ref is None else len(demo_ref['act'])}", flush=True)

    rec = {k: [] for k in ("c_after", "rel", "t_rel", "fail",
                           "n_closed", "first_close", "d_first_close", "min_d",
                           "dz_fc", "dxy_fc", "d_tgt_end", "d_final_end", "d_final_post",
                           "lift_end", "held_end", "obj_end_xy", "obj_final_xy",
                           "ph7_z", "ph7_tcpz", "ph7_step",
                           "yaw_end", "yaw_final", "yaw_ph5", "ph_steps",
                           "final_state")}
    t0 = time.time()
    for s in range(0, n_run, B):
        sl = slice(s, s + B)
        b = min(B, n_run - s)
        eid_t = torch.as_tensor(data["eid"][sl], dtype=torch.long, device=dev)
        unwrapped.reset(options={"obj_set": args.obj_set, "episode_id": eid_t})
        carrot_actor = unwrapped.objs_carrot[unwrapped.source_obj_name]
        unwrapped.set_state(states[sl])
        _reset_ctrl_targets(unwrapped)
        if is_test:
            q_home = unwrapped.agent.robot.get_qpos().to(torch.float32)
            tcp_home = unwrapped.agent.tcp.pose.p.to(torch.float32)
        else:
            q_home, tcp_home = q0[sl], tcp0[sl]
        img_cur = img_all[sl].clone()
        img_hist = img_cur.repeat(1, int(arch["frames"]))
        tcp_now = unwrapped.agent.tcp.pose.p.to(torch.float32)
        prop = read_proprio(unwrapped, q_home, tcp_home, prev_tcp=None, use_vel=use_vel)
        prop_hist = prop.repeat(1, pf) if pf > 1 else prop
        base_xy = torch.tensor([[unwrapped.agent.robot.pose.p[0, 0].item(),
                                 unwrapped.agent.robot.pose.p[0, 1].item()]], device=dev)
        ref_z = carrot_actor.pose.p.to(torch.float32)[:, 2:3].clone()

        vid_this = vd_n > 0 and s == 0
        vid_writers = []
        if vid_this:
            import imageio
            for j in range(min(vd_n, b)):
                vn = f"ep{j:02d}_sid{int(data['sid'][j]):05d}.mp4"
                vid_writers.append(imageio.get_writer(
                    str(vid_dir / vn), fps=max(1, int(args.video_fps)), quality=5))
            fr0 = render_rgb(unwrapped).to(torch.uint8).cpu().numpy()
            for j, w in enumerate(vid_writers):
                for _ in range(slow_k):
                    w.append_data(fr0[j])

        released = torch.zeros(b, dtype=torch.bool, device=dev)
        grasped = torch.zeros(b, dtype=torch.bool, device=dev)
        t_rel = torch.zeros(b, dtype=torch.long, device=dev)
        ep_step = torch.zeros(b, dtype=torch.long, device=dev)
        n_closed = torch.zeros(b, device=dev)
        first_close = torch.full((b,), -1, dtype=torch.long, device=dev)
        d_first_close = torch.full((b,), 9.9, device=dev)
        min_d = torch.full((b,), 9.9, device=dev)
        dz_fc = torch.full((b,), 9.9, device=dev)
        dxy_fc = torch.full((b,), 9.9, device=dev)
        ph7_z = torch.full((b,), float("nan"), device=dev)
        ph7_tcpz = torch.full((b,), float("nan"), device=dev)
        ph7_step = torch.full((b,), -1, dtype=torch.long, device=dev)
        ph_steps = torch.zeros(b, int(net.n_phase), dtype=torch.long, device=dev)
        yaw_phase_move = torch.full((b,), float("nan"), device=dev)
        ar_b = torch.arange(b, device=dev)
        roll = [None] * max(1, chunk)
        plan, plan_age = None, 0
        close_state = torch.zeros(b, dtype=torch.bool, device=dev)
        use_phase = bool(getattr(net, "use_phase", False))
        phase_cur = torch.zeros(b, dtype=torch.long, device=dev)
        phase_age = torch.zeros(b, dtype=torch.long, device=dev)
        corr_head = bool(getattr(net, "corr_head", False))
        corr_done = torch.zeros(b, dtype=torch.bool, device=dev)
        corr_left = torch.zeros(b, dtype=torch.long, device=dev)
        corr_j = torch.zeros(b, dtype=torch.long, device=dev)
        K_corr = max(1, int(args.s1_corr_steps))
        tmpl_ev = str(args.s1_corr_mode) == "template"
        lift_n_ev = float(args.s1_corr_lift) / ACT_SCALE[2]
        press_n_ev = float(args.s1_corr_press) / ACT_SCALE[2]
        n_corr = torch.zeros(b, dtype=torch.long, device=dev)
        for t in range(T_R):
            forced = corr_done & (corr_left == 0) & (phase_cur == 1)
            if bool(forced.any()):
                phase_cur = torch.where(forced, torch.full_like(phase_cur, 2), phase_cur)
                phase_age = torch.where(forced, torch.zeros_like(phase_age), phase_age)
            obs_prop = (prop_hist - prop_mean) / prop_std if args.use_proprio else None
            with torch.no_grad():
                out = net(img_hist, text.expand(b, -1) if args.use_text else None, obs_prop,
                          tcp=tcp_now, phase_now=phase_cur if use_phase else None,
                          phase_age=phase_age if use_phase else None,
                          steps_left=torch.full((b,), max(0, T_R - 1 - t),
                                                dtype=torch.long, device=dev))
                mu_ev = out["mu"]
                if use_phase:
                    if corr_head:
                        enter = ((out["phase"] > phase_cur) & (phase_cur == 1)
                                 & (corr_left == 0) & (~corr_done) & (~released))
                        if float(args.s1_skip_mm) > 0.0 and bool(enter.any()):
                            opd = carrot_actor.pose.p.to(torch.float32)
                            dyd = (opd[:, :2] - tcp_now[:, :2]).norm(dim=1) * 1000.0
                            sk = enter & (dyd < float(args.s1_skip_mm))
                            enter = enter & (~sk)
                            corr_done = corr_done | sk
                        do_corr = (corr_left > 0) | enter
                        corr_done = corr_done | enter
                        corr_left = torch.where(enter,
                                                torch.full_like(corr_left, K_corr - 1),
                                                torch.clamp(corr_left - 1, min=0))
                        n_corr += do_corr.long()
                        corr_j = torch.where(enter, torch.zeros_like(corr_j), corr_j)
                        cj_ev = corr_j.clone()
                        if tmpl_ev:
                            mu_ev = torch.where(do_corr.unsqueeze(-1),
                                                corr_tmpl_mu(cj_ev, out["mu_corr"][:, :2],
                                                             lift_n_ev, press_n_ev),
                                                out["mu"])
                        else:
                            mu_ev = torch.where(do_corr.unsqueeze(-1), out["mu_corr"], out["mu"])
                            if args.s1_corr_lat:
                                lat = torch.ones_like(mu_ev)
                                lat[:, 2] = 0.0
                                mu_ev = torch.where(do_corr.unsqueeze(-1), mu_ev * lat, mu_ev)
                        corr_j = corr_j + do_corr.long()
                        adv = (out["phase"] > phase_cur) & (~do_corr)
                    else:
                        adv = out["phase"] > phase_cur
                    phase_cur = torch.where(adv, torch.maximum(phase_cur, out["phase"]),
                                            phase_cur)
                    phase_age = torch.where(adv, torch.zeros_like(phase_age), phase_age + 1)
                    ph_steps[ar_b, phase_cur.clamp(0, int(net.n_phase) - 1)] += 1
                    if int(net.n_phase) >= 9:
                        hit_mv = ((phase_cur >= 5)
                                  & (~torch.isfinite(yaw_phase_move)))
                        if bool(hit_mv.any()):
                            yq = carrot_actor.pose.q.to(torch.float32)
                            yaw_phase_move = torch.where(hit_mv, _yaw_deg_from_quat_t(yq),
                                                         yaw_phase_move)
                if grip_cls and args.exec_chunk > 1:
                    if plan is None or plan_age >= args.exec_chunk:
                        plan, plan_age = out, 0
                    k = min(plan_age, chunk - 1)
                    arm_mean = plan["mu"][:, 6 * k:6 * k + 6]
                    p_mean = torch.sigmoid(plan["grip"][:, k])
                    close_state = torch.where(p_mean > args.grip_close_thr, True, close_state)
                    close_state = torch.where(p_mean < args.grip_open_thr, False, close_state)
                    a_n = torch.cat([arm_mean, (1.0 - 2.0 * close_state.float())[:, None]], dim=-1)
                    plan_age += 1
                elif grip_cls:
                    roll = [out] + roll[:-1]
                    wsum, arm_sum = 0.0, 0.0
                    for age, r in enumerate(roll):
                        if r is None:
                            continue
                        w = math.exp(-args.ens_m * age)
                        arm_sum = arm_sum + w * r["mu"][:, 6 * age:6 * age + 6]
                        wsum += w
                    arm_mean = arm_sum / wsum
                    p_mean = torch.sigmoid(out["grip"][:, 0])
                    close_state = torch.where(p_mean > args.grip_close_thr, True, close_state)
                    close_state = torch.where(p_mean < args.grip_open_thr, False, close_state)
                    a_n = torch.cat([arm_mean, (1.0 - 2.0 * close_state.float())[:, None]], dim=-1)
                else:
                    a_n = mu_ev
                    if args.eval_stochastic:
                        if corr_head and tmpl_ev:
                            ls_ev = torch.where(do_corr.unsqueeze(-1),
                                                corr_tmpl_ls(cj_ev, out["log_std_corr"][:2]),
                                                out["log_std"])
                        else:
                            ls_ev = (torch.where(do_corr.unsqueeze(-1), out["log_std_corr"],
                                                 out["log_std"])
                                     if corr_head else out["log_std"])
                        a_n = a_n + ls_ev.exp() * torch.randn_like(a_n)
                        if use_phase:
                            a_n[:, 6] = mu_ev[:, 6]
                a_n = a_n.clone()
                a_n[released, :6] = 0.0
                a_n[released, 6] = 1.0
            a = a_n * scale
            if use_phase:
                hi = phase_cur >= net.wp_from
                if bool(hi.any()):
                    a[hi, :3] = world_vec_to_base(unwrapped, a[hi, :3])
            elif act_mode == "target":
                a[:, :3] = world_vec_to_base(unwrapped, a[:, :3])
            tcp_before = tcp_now
            if use_phase:
                hit7 = (phase_cur == net.n_phase - 2) & (ph7_step < 0)
                if bool(hit7.any()):
                    obj_pre = carrot_actor.pose.p.to(torch.float32)
                    ph7_z = torch.where(hit7, obj_pre[:, 2] - ref_z[:, 0], ph7_z)
                    ph7_tcpz = torch.where(hit7, tcp_now[:, 2], ph7_tcpz)
                    ph7_step = torch.where(hit7, ep_step, ph7_step)
            unwrapped.step(a)
            if args.debug_steps > 0 and ep_step[0].item() < args.debug_steps:
                tcp_aft = unwrapped.agent.tcp.pose.p[0].to(torch.float32)
                extra = ""
                if use_phase:
                    objd = tcp_before[0] - carrot_actor.pose.p[0].to(torch.float32)
                    extra = (f" ph={int(phase_cur[0])} ag={int(phase_age[0])}"
                             f" wp={[round(v,4) for v in out['wp'][0, int(phase_cur[0])].tolist()]}"
                             f" objd={[round(v,3) for v in objd.tolist()]}"
                             f" |dobj|={objd.norm().item()*1000:.0f}mm")
                if grip_cls:
                    dobj = (tcp_before[0] - carrot_actor.pose.p[0].to(torch.float32)).tolist()
                    extra = (f" p0={torch.sigmoid(out['grip'][0,0]).item():.2f}"
                             f" pmean={p_mean[0].item():.2f}"
                             f" dobj=[{dobj[0]:+.3f},{dobj[1]:+.3f},{dobj[2]:+.3f}]")
                print(f"    [dbg{int(ep_step[0])}] tcp={[round(v,4) for v in tcp_before[0].tolist()]} "
                      f"tgt={[round(v,4) for v in out['tgt'][0].tolist()] if 'tgt' in out else None} "
                      f"mu_xyz={[round(v,3) for v in out['mu'][0,:3].tolist()]} "
                      f"a_xyz(base)={[round(v,4) for v in a[0,:3].tolist()]} "
                      f"dtcp_world={[round(v,4) for v in (tcp_aft - tcp_before[0]).tolist()]}{extra} "
                      f"grip={a[0,6].item():+.2f}", flush=True)
                if demo_ref is not None:
                    j = int(ep_step[0])
                    if j < len(demo_ref["act"]):
                        da, dtp = demo_ref["act"][j], demo_ref["tcp"][j]
                        print(f"      demo{j:02d} a=[{da[0]:+.4f},{da[1]:+.4f},{da[2]:+.4f}"
                              f",{da[3]:+.3f},{da[4]:+.3f},{da[5]:+.3f}] grip={da[6]:+.0f} "
                              f"tcp=[{dtp[0]:+.4f},{dtp[1]:+.4f},{dtp[2]:+.4f}] "
                              f"ph={int(demo_ref['ph'][j])} "
                              f"| a_err=({a[0,0]-da[0]:+.4f},{a[0,1]-da[1]:+.4f},{a[0,2]-da[2]:+.4f})", flush=True)

            obj_p = carrot_actor.pose.p.to(torch.float32)
            tcp_p = unwrapped.agent.tcp.pose.p.to(torch.float32)
            closed = a[:, 6] < 0
            near = (tcp_p - obj_p).norm(dim=1) < 0.04
            lifted = obj_p[:, 2] > ref_z[:, 0] + 0.015
            grasped |= (~released) & closed & (near | lifted)
            new_rel = (~released) & grasped & (a[:, 6] > 0) & (ep_step >= 1)
            released |= new_rel
            t_rel = torch.where(new_rel, ep_step + 1, t_rel)
            ep_step = ep_step + 1
            n_closed += closed.float()
            d_now = (tcp_p - obj_p).norm(dim=1)
            newly = closed & (first_close < 0)
            d_first_close = torch.where(newly, d_now, d_first_close)
            dz_fc = torch.where(newly, (tcp_p - obj_p)[:, 2], dz_fc)
            dxy_fc = torch.where(newly, (tcp_p - obj_p)[:, :2].norm(dim=1), dxy_fc)
            first_close = torch.where(newly, ep_step, first_close)
            min_d = torch.minimum(min_d, d_now)

            need = (~released)
            need_any = bool(need.any())
            if need_any or vid_this:
                rgb = render_rgb(unwrapped)
            if vid_this:
                fr = rgb.to(torch.uint8).cpu().numpy()
                for j, w in enumerate(vid_writers):
                    for _ in range(slow_k):
                        w.append_data(fr[j])
            if need_any:
                idx = need.nonzero(as_tuple=False).squeeze(-1)
                new_emb = encode_image(policy, base_vla, to224(rgb[idx], cv2),
                                       instruction, args.infer_batch).to(dev)
                img_cur = img_cur.clone()
                img_cur[idx] = new_emb
                img_hist = torch.cat([img_cur, img_hist[:, :-int(img_cur.shape[1])]], dim=1)
            prop = read_proprio(unwrapped, q_home, tcp_home, prev_tcp=tcp_now,
                                use_vel=use_vel)
            prop_hist = (torch.cat([prop, prop_hist[:, :-d_prop_per]], dim=1)
                         if pf > 1 else prop)
            tcp_now = tcp_p

        obj_end = carrot_actor.pose.p.to(torch.float32)
        yaw_end = _yaw_deg_from_quat_t(carrot_actor.pose.q.to(torch.float32))
        rec["d_tgt_end"].append((obj_end[:, :2] - tgt_xy_all[sl]).norm(dim=1))
        rec["d_final_end"].append((obj_end[:, :2] - fin_xy_all[sl]).norm(dim=1))
        rec["lift_end"].append(obj_end[:, 2] - ref_z[:, 0])
        rec["held_end"].append((grasped & (~released)).float())
        rec["obj_end_xy"].append(obj_end[:, :2].clone())
        rec["yaw_end"].append(yaw_end)

        snap_home(unwrapped, args.settle_a, args.settle_b)
        settle_object(unwrapped, carrot_actor, args)
        rgb = render_rgb(unwrapped)
        img_end = encode_image(policy, base_vla, to224(rgb, cv2), instruction,
                               args.infer_batch).to(dev)
        c_after = scorer(text.expand(b, -1), img_end)

        if vid_this:
            fr_end = rgb.to(torch.uint8).cpu().numpy()
            for j, w in enumerate(vid_writers):
                for _ in range(slow_k):
                    w.append_data(fr_end[j])
                w.close()
            print(f"[视频] 第一批 {len(vid_writers)} 条已保存 → {vid_dir}", flush=True)

        obj_p = carrot_actor.pose.p.to(torch.float32)
        yaw_final = _yaw_deg_from_quat_t(carrot_actor.pose.q.to(torch.float32))
        rec["obj_final_xy"].append(obj_p[:, :2].clone())
        rec["d_final_post"].append((obj_p[:, :2] - fin_xy_all[sl]).norm(dim=1))
        rec["yaw_final"].append(yaw_final)
        rec["final_state"].append(
            unwrapped.get_state().to(torch.float32).detach().cpu())
        rel = obj_p[:, :2] - base_xy
        fell = obj_p[:, 2] < (ref_z[:, 0] - 0.03)
        out_region = ((rel[:, 0] < args.x_min - 0.05) | (rel[:, 0] > args.x_max + 0.05) |
                      (rel[:, 1] < args.y_min - 0.05) | (rel[:, 1] > args.y_max + 0.05))
        rec["c_after"].append(c_after)
        rec["rel"].append(t_rel.float())
        rec["t_rel"].append(t_rel.float())
        rec["fail"].append((fell | out_region).float())
        rec["n_closed"].append(n_closed)
        rec["first_close"].append(first_close.float())
        rec["d_first_close"].append(d_first_close)
        rec["min_d"].append(min_d)
        rec["dz_fc"].append(dz_fc)
        rec["dxy_fc"].append(dxy_fc)
        rec["ph7_z"].append(ph7_z)
        rec["ph7_tcpz"].append(ph7_tcpz)
        rec["ph7_step"].append(ph7_step)
        rec["yaw_ph5"].append(yaw_phase_move)
        rec["ph_steps"].append(ph_steps)
        print(f"  [{s+b}/{n}] C_after(mean)={c_after.mean():.3f} "
              f"抓取率={float((t_rel > 0).float().mean()):.2f} "
              f"闭爪步占比={float((n_closed/float(T_R)).mean()):.2f} "
              f"首次闭爪步中位={float(first_close[first_close>=0].float().median()) if bool((first_close>=0).any()) else -1:.1f} "
              f"最近 TCP-物体={float(min_d.median())*1000:.0f}mm "
              f"{time.time()-t0:.0f}s", flush=True)

    ca = torch.cat(rec["c_after"])[:n]
    cb = c_before[:n]
    tr_ = torch.cat(rec["t_rel"])[:n]
    fail = torch.cat(rec["fail"])[:n]
    d_c = ca - cb
    demo_ca = (torch.full((n,), float("nan"), device=dev) if is_test
               else torch.from_numpy(data["c_after"]).to(dev)[:n])
    pct = lambda x, thr: float((x >= thr).float().mean())  # noqa: E731

    print("\n" + "=" * 78, flush=True)
    print(f"[阶段一评估] {'测试集 ' + args.test_dir if is_test else '验证集'} n={n} | "
          f"C_after 由冻结 C 在同一规范态下打分", flush=True)
    print(f"  C_before   med={cb.median():.3f}  mean={cb.mean():.3f}", flush=True)
    print(f"  C_after    med={ca.median():.3f}  mean={ca.mean():.3f}  "
          f"≥τ({args.tau})={pct(ca, args.tau):.3f}", flush=True)
    print(f"  ΔC         med={d_c.median():+.3f}  mean={d_c.mean():+.3f}  "
          f"ΔC>0={float((d_c > 0).float().mean()):.3f}", flush=True)
    print(f"  抓取率={float((tr_ > 0).float().mean()):.3f}  "
          f"平均松手步={float(tr_[tr_ > 0].mean()) if int((tr_ > 0).sum()) else 0:.1f}  "
          f"失败率={fail.mean():.3f}", flush=True)
    ncl = torch.cat(rec["n_closed"])[:n]
    fcl = torch.cat(rec["first_close"])[:n]
    dfc = torch.cat(rec["d_first_close"])[:n]
    mnd = torch.cat(rec["min_d"])[:n]
    did = fcl >= 0
    print(f"  闭爪诊断   闭爪步占比 med={float((ncl/float(T_R)).median()):.2f}  "
          f"从不闭爪 n={int((ncl == 0).sum())}  "
          f"首次闭爪步 med={float(fcl[did].median()) if bool(did.any()) else -1:.1f}  "
          f"闭爪时 TCP-物体 med={float(dfc[did].median())*1000 if bool(did.any()) else -1:.0f}mm "
          f"(≤20mm n={int((dfc[did] <= 0.02).sum())}/{int(did.sum())})  "
          f"全程最近 med={float(mnd.median())*1000:.0f}mm", flush=True)
    dzf = torch.cat(rec["dz_fc"])[:n]
    dxyf = torch.cat(rec["dxy_fc"])[:n]
    print(f"  闭爪几何   垂直间隙 dz med={float(dzf[did].median())*1000 if bool(did.any()) else -1:+.0f}mm "
          f"| 水平间隙 dxy med={float(dxyf[did].median())*1000 if bool(did.any()) else -1:.0f}mm", flush=True)
    rel_m = tr_ > 0
    for tag, m in (("已松手", rel_m), ("未松手", ~rel_m)):
        n_g = int(m.sum())
        if n_g == 0:
            print(f"  分组       {tag} n=0", flush=True)
            continue
        print(f"  分组       {tag} n={n_g} "
              f"C_before med={cb[m].median():.3f} mean={cb[m].mean():.3f} "
              f"C_after med={ca[m].median():.3f} mean={ca[m].mean():.3f} "
              f"ΔC med={d_c[m].median():+.3f} mean={d_c[m].mean():+.3f} "
              f"≥τ={pct(ca[m], args.tau):.3f} ΔC>0={float((d_c[m] > 0).float().mean()):.3f}",
              flush=True)
    if not is_test:
        print(f"  演示参考   C_after med={demo_ca.median():.3f}  "
              f"≥τ={pct(demo_ca, args.tau):.3f}  "
              f"松手步 med={float(np.median(np.asarray(data['rel'])[:n])):.1f}", flush=True)
    dtg = torch.cat(rec["d_tgt_end"])[:n]
    dfin = torch.cat(rec["d_final_end"])[:n]
    dfpost = torch.cat(rec["d_final_post"])[:n]
    lft = torch.cat(rec["lift_end"])[:n]
    hld = torch.cat(rec["held_end"])[:n]
    nr = ~rel_m
    if not is_test:
        print(f"  搬运到位   段末(落定前)到选点 med={float(dtg.median())*1000:.0f}mm "
              f"| 段末(落定前)到演示实落点 med={float(dfin.median())*1000:.0f}mm "
              f"| **落定后**到演示实落点 med={float(dfpost.median())*1000:.0f}mm "
              f"(≤20mm {int((dfpost <= 0.02).sum())} ≤50mm {int((dfpost <= 0.05).sum())} "
              f"≤80mm {int((dfpost <= 0.08).sum())}/{n}) "
              f"| 段末仍夹持 n={int(hld.sum())} "
              f"(离地 med={float(lft[hld > 0].median())*1000 if bool((hld > 0).any()) else -1:.0f}mm)",
              flush=True)
    p7z = torch.cat(rec["ph7_z"])[:n]
    p7t = torch.cat(rec["ph7_tcpz"])[:n]
    p7s = torch.cat(rec["ph7_step"])[:n]
    got = torch.isfinite(p7z)
    valid = got & (p7s >= 0)
    if bool(valid.any()):
        vz = p7z[valid]
        print(f"  松爪高度   相位7首步物体离地 med={float(vz.median())*1000:.1f}mm "
              f"mean={float(vz.mean())*1000:.1f}mm p90={float(vz.float().quantile(0.9))*1000:.1f}mm "
              f"| ≤10mm {int((vz <= 0.01).sum())}/{int(valid.sum())} "
              f"≤20mm {int((vz <= 0.02).sum())} "
              f"| 未到相位7 n={int((~got).sum())} "
              f"| 相位7步 med={float(p7s[valid].float().median()):.0f}", flush=True)
    else:
        print(f"  松爪高度   无样本到达相位 7", flush=True)
    if not is_test:
        for thr in (0.02, 0.05, 0.08):
            ok = (dfpost <= thr) & nr
            cok = ca[ok]
            print(f"            未松手且落定后≤{int(thr*1000)}mm: n={int(ok.sum())}  "
                  f"C_after med={float(cok.median()) if bool(ok.any()) else -1:.3f}  "
                  f"≥τ {int((cok >= args.tau).sum())}", flush=True)

    yaw_e = torch.cat(rec["yaw_end"])[:n]
    yaw_f = torch.cat(rec["yaw_final"])[:n]
    yaw_mv = torch.cat(rec["yaw_ph5"])[:n]
    pst = torch.cat(rec["ph_steps"])[:n]
    phd = torch.from_numpy(np.asarray(data["demo_ph_steps"])[:n]).to(dev)
    ofin = torch.cat(rec["obj_final_xy"])[:n]
    oend = torch.cat(rec["obj_end_xy"])[:n]
    tyaw_i = tgt_yaw_all[:n]
    q = lambda x, p: float(x.float().quantile(p)) if x.numel() else float("nan")  # noqa: E731
    if is_test:
        near = torch.zeros(n, dtype=torch.long, device=dev)
        d_near = torch.full((n,), float("nan"), device=dev)
        dy = torch.full((n,), float("nan"), device=dev)
    else:
        if tw_xy is not None:
            TP = torch.from_numpy(tw_xy).to(dev)
            TY = torch.from_numpy(tw_yaw).to(dev)
            d_all = (ofin[:, None, :] - TP[None, :, :]).norm(dim=2)
            near = d_all.argmin(dim=1)
            d_near = d_all.gather(1, near[:, None]).squeeze(1)
            yaw_ref = TY[near]
        else:
            TP, TY = tgt_xy_all[:n], tyaw_i
            near = torch.zeros(n, dtype=torch.long, device=dev)
            d_near = (ofin - tgt_xy_all[:n]).norm(dim=1)
            yaw_ref = tyaw_i
        dy = _wrap180_t(yaw_f - yaw_ref)
        ok_y = torch.isfinite(yaw_ref) & torch.isfinite(yaw_f)
        if tw_xy is not None:
            print("  终点分组   就近目标 " + " ".join(
                f"#{k}:{int((near == k).sum())}" for k in range(TP.shape[0])), flush=True)
        print(f"  终点位置   就近目标 med={float(d_near.median())*1000:.0f}mm "
              f"p90={q(d_near, 0.9)*1000:.0f}mm "
              f"| ≤20mm {int((d_near <= 0.02).sum())} ≤50mm {int((d_near <= 0.05).sum())} "
              f"≤80mm {int((d_near <= 0.08).sum())}/{n}", flush=True)
        if bool(ok_y.any()):
            a = dy[ok_y].abs()
            print(f"  终点朝向   相对就近目标 med={float(a.median()):.1f}° "
                  f"p90={q(a, 0.9):.1f}° max={float(a.max()):.1f}° "
                  f"| ≤3° {int((a <= 3).sum())} ≤5° {int((a <= 5).sum())} "
                  f"≤10° {int((a <= 10).sum())}/{int(ok_y.sum())}", flush=True)
            de = _wrap180_t(yaw_e - yaw_ref)
            ok_e = torch.isfinite(de)
            if bool(ok_e.any()):
                b = de[ok_e].abs()
                print(f"            松爪前(段末) 相对目标 med={float(b.median()):.1f}° "
                      f"p90={q(b, 0.9):.1f}° | ≤3° {int((b <= 3).sum())}/{int(ok_e.sum())}",
                      flush=True)
    n_ph = int(net.n_phase)
    if n_ph >= 9 and not is_test:
        p4, d4 = pst[:, 4], phd[:, 4]
        need = _wrap180_t(tyaw_i - yaw0_all[:n]).abs()
        resid = _wrap180_t(tyaw_i - yaw_mv).abs()
        rv = torch.isfinite(resid)
        print(f"  rotate     闭环相位4步 med={float(p4.float().median()):.0f} "
              f"p90={q(p4.float(), 0.9):.0f} max={int(p4.max())} "
              f"| 步数≥31 n={int((p4 >= 31).sum())} ≥35 n={int((p4 >= 35).sum())} "
              f"| 演示 p90={q(d4.float(), 0.9):.0f} max={int(d4.max())}", flush=True)
        if bool(rv.any()):
            rr = resid[rv]
            print(f"  转向       需转 med={float(need.median()):.0f}° p90={q(need, 0.9):.0f}° "
                  f"| 进入move时残差 med={float(rr.median()):.1f}° p90={q(rr, 0.9):.1f}° "
                  f"| ≤3° {int((rr <= 3).sum())} ≤5° {int((rr <= 5).sum())} "
                  f"≤10° {int((rr <= 10).sum())}/{int(rv.sum())}", flush=True)
        else:
            print("  转向       无样本进入 move 相位", flush=True)
    worst = torch.argsort(ca)[:5]
    print("  C_after 最低 5 条：" +
          ", ".join(f"sid{int(data['sid'][i])}:{float(ca[i]):.3f}" for i in worst), flush=True)

    tag = eval_ckpt_tag(args.init_ckpt)
    base_i = torch.from_numpy(np.asarray(data["base_xy"])[:n]).to(dev)
    fin_rel = (ofin - base_i).cpu().numpy()
    snap_np = np.asarray(data["snap_xy"])[:n]
    yaw0_np = np.asarray(yaw0_all[:n].cpu())
    yawf_np = np.asarray(yaw_f.cpu())
    if is_test:
        tgt_rel = np.zeros((0, 2), np.float32)
        tgt_yaw_np = np.zeros(0, np.float32)
    else:
        base_med = torch.from_numpy(np.asarray(base_xy_med, np.float32)).to(dev)
        if tw_xy is not None:
            tgt_rel = (TP - base_med).cpu().numpy()
            tgt_yaw_np = np.asarray(TY.cpu())
        else:
            u, idx = np.unique(np.round(np.asarray(tgt_xy_all[:n].cpu()), 6),
                               axis=0, return_index=True)
            tgt_rel = u
            tgt_yaw_np = np.asarray(tyaw_i.cpu())[idx]
    plot_path = out_dir / f"eval_{tag}_xyyaw.png"
    save_xyyaw_plot(plot_path, args, snap_np, yaw0_np, fin_rel, yawf_np,
                    tgt_rel, np.asarray(tgt_yaw_np, np.float32))
    print(f"[评估完成] 位姿对比图 → {plot_path}", flush=True)

    npz_path = out_dir / f"eval_{tag}.npz"
    np.savez(npz_path, sid=np.asarray(data["sid"])[:n], c_before=cb.cpu().numpy(),
             c_after=ca.cpu().numpy(), d_c=d_c.cpu().numpy(), t_rel=tr_.cpu().numpy(),
             fail=fail.cpu().numpy(), demo_c_after=demo_ca.cpu().numpy(),
             dz_fc=np.asarray(dzf.cpu()), dxy_fc=np.asarray(dxyf.cpu()),
             d_tgt_end=np.asarray(dtg.cpu()), d_final_end=np.asarray(dfin.cpu()),
             d_final_post=np.asarray(dfpost.cpu()), lift_end=np.asarray(lft.cpu()),
             held_end=np.asarray(hld.cpu()),
             obj_end_xy=np.asarray(torch.cat(rec["obj_end_xy"])[:n].cpu()),
             obj_final_xy=np.asarray(torch.cat(rec["obj_final_xy"])[:n].cpu()),
             ph7_z=np.asarray(p7z.cpu()), ph7_tcpz=np.asarray(p7t.cpu()),
             ph7_step=np.asarray(p7s.cpu()),
             target_xy=np.asarray(data["target_xy"])[:n],
             final_xy=np.asarray(data["final_xy"])[:n],
             yaw_before=np.asarray(yaw0_all[:n].cpu()),
             yaw_end=np.asarray(yaw_e.cpu()),
             yaw_final=np.asarray(yawf_np),
             yaw_ph5=np.asarray(yaw_mv.cpu()),
             target_yaw=np.asarray(tyaw_i.cpu()),
             demo_yaw_after=np.asarray(fin_yaw_all[:n].cpu()),
             ph_steps=np.asarray(pst.cpu()),
             demo_ph_steps=np.asarray(phd.cpu()),
             snap_xy=snap_np,
             near_target_idx=np.asarray(near.cpu()),
             d_near_target=np.asarray(d_near.cpu()),
             yaw_dev_target=np.asarray(dy.cpu()),
             targets_xy_rel=np.asarray(tgt_rel, np.float32),
             targets_yaw=np.asarray(tgt_yaw_np, np.float32))
    print(f"[评估完成] 逐条结果 → {npz_path}", flush=True)

    posts_dir = out_dir / "posts"
    posts_dir.mkdir(parents=True, exist_ok=True)
    st_all = torch.cat(rec["final_state"])[:n].cpu().numpy().astype(np.float32)
    sid_np = np.asarray(data["sid"])[:n]
    fin_np = np.asarray(ofin.cpu(), np.float32)
    np.savez(posts_dir / "snapshots.npz",
             states=st_all,
             index=sid_np.astype(np.int64),
             c_before=np.asarray(cb.cpu(), np.float32),
             c_after=np.asarray(ca.cpu(), np.float32),
             yaw_deg=np.asarray(yawf_np, np.float32),
             carrot_x=fin_np[:, 0], carrot_y=fin_np[:, 1])
    print(f"[评估完成] 搬运后快照 {len(st_all)} 条 → {posts_dir}/snapshots.npz", flush=True)


def main(args: Args):
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.stage == "bc":
        train_bc(args, dev)
    elif args.stage == "ppo":
        train_ppo(args, dev)
    elif args.stage == "eval":
        train_eval(args, dev)
    elif args.stage == "s1data":
        collect_stage1_data(args, dev)
    elif args.stage == "s1fit":
        fit_stage1(args, dev)
    else:
        raise ValueError(f"未知 stage={args.stage}（应为 bc / ppo / eval / s1data / s1fit）")


if __name__ == "__main__":
    main(tyro.cli(Args))
