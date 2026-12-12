"""Build **expert demonstrations (BC cold start)** for recovery policy R: one "grasp-carry-place" trajectory per graspable snapshot with C<tau.

The user's scheme (this script implements it):
  **Two target modes**:
  · default (per-snapshot point selection, steps 1-3): score a position grid with C point by point, pick the high-C point closest to the snapshot object;
  · `--global_target auto` / `--global_target x_rel,y_rel,yaw_deg` (**global fixed target**):
    skip grid selection, **every snapshot is moved to the same position and the same yaw**; `auto` means the target is computed at runtime
    (see the second paragraph below), explicit coordinates are used as given. Both insert a yaw-only
    `rotate` phase after lift (phase 4: object center fixed, only rotated about world z; later phase ids all +1 => 9 phases).
  1. Shrink the **valid sampling region by `--grid_margin` (default 3cm) on all four sides**, then tile it into an even grid (`--grid_step 0.02`
     => about 12x23 = 276 points; with `--grid_step 0` it falls back to manual `--nx/--ny`);
  2. For one snapshot, place the **object** on each grid point in turn with **its yaw unchanged**, everything else fixed
     (plate stays at that snapshot's position, arm back at home = canonical state) => render -> frozen vision backbone encode -> C forward;
  3. **Step down the C threshold** (0.85 -> 0.75 -> 0.65; if none passes take the global best), candidates are ordered into one long list by "tier high to low,
     distance to the snapshot object point ascending within a tier"; **if all high-tier candidates fail it falls through to the next tier automatically**;
  4. Take the nearest candidate as target in turn: from the **snapshot state** grasp the object with the scripted grasp primitive (grasp yaw comes from "closing axis perpendicular to
     the carrot long edge", two equivalent solutions (h / h+180 deg); **angle and pitch are taken directly from the verified graspable set of the filter stage
     `grasp_filter.npz`**, primary first then fallback, no more scanning 24 angles)
     -> lift to transport height -> (rotate yaw first in global mode) -> move horizontally above the target ->
     lower vertically -> open gripper -> retreat -> **reset the arm**;
  5. After reset + settle: render, encode, compute C_after; `C_after >= --success_c` (default tau=0.7) and the object still
     on the table / in frame => demo built for this snapshot; otherwise try the next candidate point;
  6. All tiers exhausted => write `infeasible.jsonl` (grid C all NaN or every attempt failed, very rare);
  7. **Save to disk after each finished snapshot** (saving everything at the end would blow up memory / lose all on interrupt).

The global fixed target is **computed at runtime** (`--global_target` defaults to `auto`, no need to pass it):
  reference state = the snapshot with the highest C; candidate (x,y) come from the target grid, yaw is **fixed at 0 deg** (`--search_yaw0_only`,
  no sweep), each candidate is scored by median C over several plate positions => **changing object or data needs no command change**; by default it then picks
  **two** targets: first filter candidates by median C >= `--search_pair_c` (default 0.85), then take T1 = the point nearest the base,
  T2 = the nearest point at distance >= `--search_pair_min_sep` from T1 (default 14 cm). Collection rule: **every snapshot is moved to T1**;
  for snapshots whose T1 placement collides with a plate (object<->plate center <`--search_min_obj_plate_dist`), **an extra copy is moved from the snapshot start to T2**.
  Result saved to `<record_dir>/<out_subdir>/carrot_XX/global_target.json`: **if the file exists it is
  loaded as is (no recompute), only computed and saved when missing** (recomputed only if step1 snapshots or C weights changed).
  The offline script `simpler_env/dcap_target_search.py` is kept for re-checking / visualization with the same criteria.

Why this works (and the steps that cannot be skipped):
  · Measured (probe_capability_yaw, 240 stratified samples) **yaw materially affects C**: fixing xy and changing only yaw gives
    mean|dC|=0.163, p90=0.408, tau crossing rate ~14%. So "same (x,y) implies same C" is false => the C of a target point
    must be **measured point by point**, not extrapolated from geometric distance; keeping the original yaw avoids injecting this yaw noise.
  · C is only valid in the **canonical state** (arm at home, gripper open, object settled and not in the gripper) => C cannot be computed mid-segment,
    scoring must happen after "grasp-carry-place-back home". Saved images/embeddings are always the canonical state after reset.
  · Plate position differs per snapshot => the target grid must be filtered **per snapshot** for points "too close to the plate", and C must be computed per snapshot too.

Data layout (one file per snapshot, easy to resume, no OOM):
  <record_dir>/<out_subdir>/carrot_XX/
    demos/demo_{si:05d}.npz      # one successful demo (actions / image_emb / phase / C etc.)
    infeasible.jsonl             # snapshots where no demo could be built (one JSON per line, with candidate count and failure reason)
    status.jsonl                 # per-snapshot status (ok / infeasible), used to skip on restart
    stats.yaml                   # summary after the run

  npz fields:
    snapshot_index, carrot_idx, episode_id
    c_before (snapshot canonical-state C, from the stored embedding), c_target (measured C at the target), c_after (measured C after transport)
    snap_xy_rel (snapshot object xy in base frame), target_xy_rel / target_xy_world / target_yaw_deg, move_dist
    grasp_yaw_rel / grasp_pitch / grasp_angle_index / first_ok_angle (first successful angle of the snapshot graspability filter)
    actions [T,7] f32 (same action space as pi: base-frame delta xyz + rpy + gripper +-1)
    phase [T] int8 (8 phases: 0 hover / 1 descend / 2 close / 3 lift / 4 move /
                    5 lower / 6 open / 7 retreat; with --global_target a rotate is inserted at 4
                    => 9 phases: 4 rotate / 5 move / 6 lower / 7 open / 8 retreat)
    image_emb [T,2176] f16 (observation embedding **before executing each step's action**, used directly by BC)
    tcp_p [T,3] / carrot_p [T,3] / qpos [T,8] (per-step pre-execution TCP, object center, full joint angles + gripper)
    images_key [K,224,224,3] uint8 (start / lift / place / end, end is the canonical state after reset)
    image_emb_end [2176] f16 (canonical state after reset, the same image as c_after)
    final_carrot_xy_rel / final_carrot_z / yaw_before / yaw_after / place_drift
    grid_xy_rel [G,2] / grid_c [G] / grid_in_frame [G] (diagnostic record of the target search)

Usage (run the GPU outside any sandbox):
cd SimplerEnv
CUDA_VISIBLE_DEVICES=0 python -u simpler_env/dcap_bc_demo.py \
  --carrot_idx 0 --tau 0.7 --target_c 0.85 --success_c 0.7 \
  --vla_path ../openvla-7b-rlvla-rl --vla_unnorm_key bridge_orig \
  --record_dir dcap 2>&1 | tee dcap_bc_demo.log
# smoke test: only the first 3 snapshots
CUDA_VISIBLE_DEVICES=0 python -u simpler_env/dcap_bc_demo.py --carrot_idx 0 --max_snapshots 3
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import copy
import json
import os
import threading
import time

import numpy as np
import tyro

# Memory: the frozen 7B model (bf16 ~14.5 GB) already takes most of 24 GB; green-screen compositing (rgb->float32)
# is the transient peak. 42 envs measurably OOM, so lower the batch and enable expandable segments to cut fragmentation.
# Must be set before import torch (torch is imported lazily in this file).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


@dataclass
class Args:
    # ---- Environment (identical to step1 / grasp_filter) ----
    env_id: str = "PutOnPlateInScene25Main-v3"
    obj_set: str = "train"
    seed: int = 0
    device: str = "cuda"
    episode_len: int = 100000
    num_envs: int = 16                  # parallel batch size for target-grid C evaluation (truncated when there are fewer grid points)

    # ---- Input/output ----
    record_dir: str = "dcap"
    carrot_idx: Tuple[int, ...] = (0,)
    episode_id: int = -1                # -1 -> read from step1 stats.yaml (same convention as D-Cap)
    cap_ckpt: str = ""                  # empty -> <record_dir>/capability/carrot_XX/capability.pt
    out_subdir: str = "bc"

    # ---- State pool: C<tau and graspable and on table and in frame ----
    tau: float = 0.7
    filter_valid: bool = True
    snapshot_stride: int = 1            # only process indices 0, stride, 2*stride, ... (for smoke tests)
    max_snapshots: int = 0              # >0 only process the first N (for smoke tests)
    snap_ids: Tuple[int, ...] = ()      # only process these snapshot indices (debug; empty = no filter)
    skip_done: bool = True              # read status.jsonl and skip finished snapshots (resume)

    # ---- Target grid (base-relative, = valid sampling region of plan/quyu_fanwei.txt section 5, further shrunk by grid_margin) ----
    x_min: float = -0.4427
    x_max: float = -0.181
    y_min: float = -0.3235
    y_max: float = 0.17                 # consistent with actual step1 sampling (the documented +0.1735 is the measured camera-cone value)
    grid_margin: float = 0.03           # shrink all four sides: the region includes table / field-of-view limit poses, targets must not sit on the limits
    grid_step: float = 0.02             # spacing (m); >0 derives nx/ny automatically (0.02 after the 3cm shrink => 12x23 = 276 points)
    nx: int = 8                         # manual resolution when grid_step<=0 (8x15 = 120, ~3.7 cm spacing)
    ny: int = 15
    min_carrot_plate_dist: float = 0.0   # 0 = no limit; >0 filters targets too close to the plate center (avoids the gripper hitting the plate)
    target_c: float = 0.85              # C threshold for candidate targets (first tier)
    target_c_floor: float = 0.65        # lower bound of the threshold fallback (0.85 -> 0.75 -> 0.65)
    target_c_step: float = 0.10         # fallback decrement per tier
    success_c: float = 0.7              # C_after threshold after transport+reset (= tau => termination condition of R)
    max_candidates: int = 8             # max high-C candidates tried per tier in distance order
    max_angle_tries: int = 0            # max grasp angles tried per candidate; 0 = unlimited (try all usable angles)
    max_grid_drift: float = 0.05        # max xy drift after settling on a grid point (above it the point is invalid)
    on_table_tol: float = 0.03          # object center z below the reference z by more than this => judged "off the table"

    # ---- settle ----
    settle_a: float = 0.5
    settle_b: float = 0.5
    # Budget for velocity-gated extra settling: the object only falls ~5 mm after release, 1 s of sim (250 steps) is far more than needed;
    # the old value (20x0.5=5000 steps) measurably pushed one demo to the 30 s range, so it was tightened.
    settle_chunk: float = 0.25
    settle_max_iter: int = 4
    settle_lin_eps: float = 3e-3
    settle_ang_eps: float = 3e-2
    # "Light settle" before grid evaluation / each attempt: the object is teleported in a resting state, no 1 s of sim needed
    reset_settle: float = 0.2           # settle time for arm+object after each set_state (0.2 => 20 steps)
    grid_settle_iter: int = 4           # grid evaluation: max rounds of velocity-gated extra settling
    grid_settle_chunk: float = 0.25
    grid_lin_eps: float = 2e-3
    grid_ang_eps: float = 2e-2

    # ---- Grasp primitive (defaults identical to dcap_step1_grasp_filter / probe_grasp_scan) ----
    # Step budgets are upper bounds, the closed loop exits early once in position. Note: **a scripted grasp needs ~25 steps by itself**
    # (hover 12 + descend ~5 + close 10 + lift ~3), so one demo is ~45-50 steps;
    # squeezing it to the ~30 steps of a VLA requires larger steps / shorter closing, which measurably knocks the object away or slips.
    ee_step: float = 0.05
    rot_step: float = 0.25
    # hover uses a larger rotation step: 12 steps x 0.3 rad => commanded rotation up to 3.6 rad > pi.
    # measured delta-IK delivers only ~0.16 rad/step for pure yaw commands (wrist at its limit), 12 steps ~112 deg;
    # the analytic yaw also always takes the equivalent solution within +-90 deg, so 12 steps suffice (see _analytic_grasp_yaw_rel_deg).
    rot_step_hover: float = 0.30
    rot_tol: float = 0.02               # the phase counts as "rotation done" only below this attitude residual (rad)
    hover_height: float = 0.06
    # hover/descend/lift step sizes and counts match dcap_step1_grasp_filter (hover_ee_step measured:
    # 0.07/0.10 => a diagonal TCP plunge knocks the object off the table, dz=-0.87). close_steps is the exception: the gripper measurably closes in **1 control period**
    # (qpos 0.037->0.027, then unchanged for 9 steps), so it was cut from 10 to 3 (1 step closing + 2 steps contact stabilization).
    hover_ee_step: float = 0.05
    hover_steps: int = 12
    descend_steps: int = 20
    close_steps: int = 3
    lift_steps: int = 8
    lift_height: float = 0.06
    grasp_z_offset: float = 0.0
    grasp_lift_eps: float = 0.02
    grasp_yaws_deg: str = "0,45,90,135,22.5,67.5,112.5,157.5"
    grasp_approach_pitch_deg: str = "0,20,-20"

    # ---- Transport/place (scripted; wrist orientation locked throughout => object yaw stays fixed) ----
    transport_height: float = 0.08      # transport height = object resting z + this (~6 cm clearance, enough to clear the 6 mm plate)
    transport_ee_step: float = 0.05     # max displacement per cycle in the transport phase
    # Joint-space transport step limits (one of the main contributors to T): max joint change / max TCP displacement per control period.
    # Larger means fewer steps; too large makes a single step exceed what delta-IK can do in one control period and drops the object mid-grasp.
    transport_dq_max: float = 0.12
    transport_dcart_max: float = 0.045
    release_clearance: float = 0.005     # object center height above the table when the gripper opens
    gripper_gap_tol: float = 0.05       # during transport, TCP-to-object-center distance above this => judged dropped
    move_tol: float = 0.02              # xy arrival tolerance at the end of the transport phase (above it => arm did not reach the target)
    move_steps: int = 12                # 12 x 5cm >= 35cm longest transport distance (including execution lag)

    # ---- Global fixed target (new collection scheme) ----
    # Defaults to **auto** (no need to pass --global_target); three possible values:
    #   "auto"                 -> **runtime search**: use the snapshot pool / plate distribution / C scorer already loaded by this script
    #                            to compute the best target on the fly; the result is **cached in <out_subdir>/carrot_XX/global_target.json**,
    #                            loaded directly on the next start if present (no recompute), otherwise computed and saved;
    #   ""                     -> old scheme: per snapshot pick the "nearest point with C>=threshold" (pass an empty string explicitly to go back);
    #   "x_rel,y_rel,yaw_deg"  -> explicit (base-relative xy + target world yaw; the cache is not read in this case).
    # Any non-empty value skips per-snapshot grid selection, moves every snapshot to the same target and adds a **rotate phase** before move
    # (phase 4: rotate the already grasped object about world z to the target yaw, object center stays fixed).
    global_target: str = "auto"
    # Runtime search criteria (same rules as the offline dcap_target_search.py):
    search_plates: int = 6              # number of plate positions used for scoring (farthest-point sampling of plates in the snapshots)
    search_top_k: int = 8               # how many stage1 (x,y) enter stage2 (full yaw sweep)
    search_yaw_step_deg: float = 15.0   # yaw sweep step in stage2 (only used when search_yaw0_only=False)
    search_yaw_prior_deg: float = 0.0   # yaw fixed in stage1 (only affects (x,y) ranking, not the final yaw)
    search_yaw0_only: bool = True       # True: target yaw fixed at 0 deg, no sweep (stage2 skipped)
    search_min_obj_plate_dist: float = 0.09  # pairs with object center to plate center < this are judged "plate occupies the target"
    search_max_overlap: float = 0.25    # max allowed overlap ratio (above it the point goes to the end of the candidate list)
    search_max_drift: float = 0.02      # object drift after settle above this => candidate invalid
    # Two targets: a single target is often occupied by some snapshot's plate (object on the plate rim => C_after collapses).
    # T1 = nearest to base among qualifying candidates; T2 = the nearest point at >= --search_pair_min_sep from T1
    # (=> the same plate can never occupy both); collection prefers T1 per snapshot and uses T2 when T1 is occupied.
    search_two_targets: bool = True     # turning this off falls back to a single target (old single-point behavior)
    # Score threshold for target candidates: keep points with median C >= this, then choose T1/T2 among them (can be passed on the CLI, default 0.85)
    search_pair_c: float = 0.85
    # Number of candidates used for pairing: 0 = all deduplicated (x,y) (recommended). With >0 only the top-N by C are used,
    # but high-scoring points often form one blob closer than min_sep => two targets can never be paired (the trap of the old default 24).
    search_pair_pool: int = 0
    # Minimum separation between the two targets (m), **applied directly**, no longer max'ed with the overlap criterion in code:
    #   measured plate diameter 11 cm (plate_bbox = 0.110 in snapshots.npz) => 2 x radius = 11 cm,
    #   14 cm leaves a 3 cm margin => one plate cannot occupy both points.
    search_pair_min_sep: float = 0.14
    target_cache: bool = True           # reuse/write <out_dir>/global_target.json (--no-target_cache forces recompute)
    rotate_chunk_deg: float = 45.0      # max rotation per IK chunk (chunking avoids far IK branches)
    rotate_tol_deg: float = 3.0         # rotation residual tolerance (above it the attempt fails)
    rotate_dq_max: float = 0.40         # max joint change per control period in the rotate phase (wrist flip/fold can need 2~3 rad;
                                        # the actual per-step TCP displacement is still limited by rotate_dcart_max)
    rotate_dcart_max: float = 0.02      # max TCP displacement per control period in the rotate phase (smaller swings the object less)
    lower_steps: int = 6
    open_steps: int = 4
    retreat_steps: int = 3
    retreat_height: float = 0.06

    # ---- Frozen VLA (only its text/vision encoders are used) ----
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
    infer_batch: int = 4                # feature-encoding chunk size (memory sensitive, 4 as in dcap_step1)

    # ---- Batched construction (multi-snapshot lockstep parallelism) ----
    # >1: run B **attempts** concurrently in B envs (one attempt = a candidate point of some snapshot + a grasp angle),
    # all slots execute the same phase sequence in lockstep, boundaries do set_state/reset/refill together.
    # Throughput ~ B / time per attempt (differences in attempt counts across snapshots are absorbed by dynamic refill).
    # =1: use the original serial path (per snapshot, per candidate, per angle) for comparison/rollback.
    batch_slots: int = 1
    demo_compress: bool = True          # whether to compress the npz (batched runs save more often, turn off for speed)

    save_key_images: bool = True        # save 4 key frames (start/lift/place/end canonical states)
    save_step_images: bool = True       # save per-step raw 224x224 images (~0.15 MB/step; reusable when the scheme changes)
    save_video: bool = False            # record each successful demo to mp4 (videos/ next to demos, for manual checking)
    video_fps: int = 5                  # matches the control rate (sim_freq/control_freq=5) => real-time playback
    verbose: bool = False


# ======================================================================================
# Small helpers
# ======================================================================================
def _read_episode_id(stats_path: Path, fallback: int) -> int:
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


def _parse_floats(s: str):
    return [float(x) for x in s.split(",") if x.strip() != ""]


def _parse_targets(s: str):
    """'x,y,yaw' / 'x1,y1,y1;x2,y2,y2' -> [(x,y,yaw), ...] (`;` or `|` separates multiple targets).

    Semantics of multiple targets: **list order is priority** (first = T1, second = T2),
    collection picks the first target of each snapshot that "does not overlap a plate".
    """
    out = []
    for part in str(s).replace("|", ";").split(";"):
        try:
            v = _parse_floats(part)
        except ValueError:
            continue
        if len(v) >= 3:
            out.append((float(v[0]), float(v[1]), float(v[2])))
    return out


def _save_target_map(out_path, targets, target_means=None):
    """Save a top-down sketch of "target points + regions" (base-relative, units m).

    Annotated: table body, valid sampling region, nominal region (VLA ID training distribution), robot base, target points.
    Region values come from the measured definition in `plan/quyu_fanwei.txt` (base-relative).
    """
    import matplotlib
    matplotlib.use("Agg")  # headless server
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    # (x0, x1, y0, y1); the +y edge of the table was not measured, draw it beyond the probed upper bound 0.56
    DESK = (-0.4427, -0.1809, -0.3235, 0.58)
    SAMPLE = (-0.4427, -0.181, -0.3235, 0.1735)
    NOMINAL = (-0.382, -0.232, -0.103, 0.047)

    def add_rect(ax, b, **kw):
        ax.add_patch(Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], **kw))

    fig, ax = plt.subplots(figsize=(7.4, 7.4), dpi=130)
    add_rect(ax, DESK, facecolor="#ececec", edgecolor="#909090", lw=1.2, zorder=0,
             label="desktop (+y edge unknown, >= +0.56)")
    add_rect(ax, SAMPLE, facecolor="#cfe3ff", alpha=0.45, edgecolor="#1f5fd0",
             lw=1.8, ls="--", zorder=1, label="sampling region")
    add_rect(ax, NOMINAL, facecolor="#c8f0c8", alpha=0.65, edgecolor="#1a7f1a",
             lw=1.8, zorder=2, label="nominal region (VLA train dist)")

    ax.plot([0.0], [0.0], marker="*", ms=18, color="black", zorder=6,
            label="robot base (world 0.147, 0.028)")
    ax.annotate("base", (0.0, 0.0), textcoords="offset points", xytext=(8, -14),
                fontsize=10)

    colors = ["#e02020", "#e07a00", "#8a2be2"]
    for k, t in enumerate(targets):
        x, y, yaw = float(t[0]), float(t[1]), float(t[2])
        lab = f"target{k + 1} ({x:+.3f}, {y:+.3f}, yaw={yaw:+.0f}°)"
        if target_means is not None and k < len(target_means) \
                and np.isfinite(target_means[k]):
            lab += f" mean C={target_means[k]:.3f}"
        ax.plot([x], [y], marker="o", ms=11, color=colors[k % len(colors)],
                markeredgecolor="black", markeredgewidth=0.8, zorder=7, label=lab)
        ax.annotate(f"T{k + 1}", (x, y), textcoords="offset points", xytext=(9, 7),
                    fontsize=11, color=colors[k % len(colors)], weight="bold")
        # Best yaw: draw an arrow from the target point along the yaw direction (5 cm long)
        _L = 0.05
        _dx = _L * float(np.cos(np.radians(yaw)))
        _dy = _L * float(np.sin(np.radians(yaw)))
        ax.annotate("", xy=(x + _dx, y + _dy), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=colors[k % len(colors)],
                                    lw=2.4, shrinkA=0, shrinkB=0), zorder=8)
        ax.annotate(f"yaw={yaw:+.0f}°", (x + _dx, y + _dy), textcoords="offset points",
                    xytext=(4, -12), fontsize=9, color=colors[k % len(colors)])
    if len(targets) >= 2:
        ax.plot([float(t[0]) for t in targets], [float(t[1]) for t in targets],
                ls=":", color="black", lw=1.2, zorder=5)

    ax.set_xlim(-0.50, 0.05)
    ax.set_ylim(-0.37, 0.22)
    ax.set_aspect("equal")
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    ax.set_xlabel("x (base-relative, m)")
    ax.set_ylabel("y (base-relative, m)")
    ax.set_title("Targets & regions (base-relative)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2,
              fontsize=8, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)
    return str(out_path)


def _pad_index(idx: np.ndarray, n: int) -> np.ndarray:
    """Pad a list of indices to exactly n entries (replicating the last one)."""
    m = idx.size
    if m >= n:
        return idx[:n]
    return np.concatenate([idx, np.repeat(idx[-1:], n - m)])


def _yaw_deg_from_quat(q) -> float:
    """wxyz quaternion -> world yaw (deg)."""
    w, x, y, z = [float(v) for v in q]
    return float(np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))))


def _object_long_axis_offset_deg(unwrapped) -> float:
    """World yaw offset (deg) of the object bbox **long edge relative to the local x axis**.

    `yaw_deg` in the snapshot is the world yaw of the object's local x axis (step1 overwrites it with euler2quat(0,0,yaw));
    while `_analytic_grasp_yaw_rel_pair_deg` needs the world yaw of the **long edge**. The two are equal only when "long edge = local x"
    (e.g. 001_carrot_simpler). Many Bridge objects have their long edge along local y (e.g. 002_kitchen shovel:
    bbox 5.7x14.9x2.1 cm), without compensation it is off by 90 deg, the closing axis runs along the long edge and the fingers cannot span it.
    Decided from the xy footprint: longer in y => +90 deg, otherwise 0 deg (if longer in z, still judged by the xy long edge; top-grasp feasibility aside).
    """
    db = getattr(unwrapped, "model_db_carrot", None)
    name = getattr(unwrapped, "source_obj_name", None)
    if not db or name not in db:
        return 0.0
    bb = db[name]["bbox"]
    sx = float(bb["max"][0]) - float(bb["min"][0])
    sy = float(bb["max"][1]) - float(bb["min"][1])
    return 90.0 if sy > sx else 0.0


def _home_closing_yaw_deg(unwrapped) -> float:
    """World yaw (deg) of the finger-to-finger line (closing axis) at the home pose.

    At pitch=0 rotating the wrist about z by h turns the closing-axis yaw into h + this constant, so it can
    turn "closing axis perpendicular to the carrot long edge" directly into a target wrist angle, without scanning 24 angles.
    """
    import torch

    f1 = unwrapped.agent.finger1_link.pose.p[0].to(torch.float32)
    f2 = unwrapped.agent.finger2_link.pose.p[0].to(torch.float32)
    v = (f2 - f1).detach().cpu().numpy()
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _wrap180_deg(a) -> float:
    return float((a + 180.0) % 360.0 - 180.0)


def _analytic_grasp_yaw_rel_pair_deg(yaw_long_deg, snap_xy_rel, closing_yaw_home_deg,
                                     yaw_verify_rel_deg=None, max_abs_h_deg=115.0):
    """Resolve the two equivalent gripper yaw solutions (closing axis perpendicular to the long edge), returning (primary, fallback) in deg relative to the radial direction.

    `yaw_long_deg` must be the **world yaw of the object long edge**, not the local x-axis yaw_deg of the snapshot:
    the caller compensates first with `_object_long_axis_offset_deg` (+90 deg when the long edge is along local y).
    Requiring the closing axis perpendicular to the long edge => target closing-axis yaw == yaw_long + 90 deg (mod 180 deg).
    At pitch=0, closing_yaw = h + closing_yaw_home =>
        h ≡ yaw_long + 90° − closing_yaw_home (mod 180°)

    A parallel gripper closes on a **line** => h and h+180 deg give the same closing axis, geometrically equivalent;
    but the wrist rotation from home differs, and so does the tilt direction when pitch!=0 => different reachability/success
    (measured on the same snapshot: the near solution made delta-IK jump and miss during hover, the other solution grasped normally).
    So primary = the solution closer to the heading **verified graspable** in the filter stage (inheriting reachability),
    but if its rotation from home exceeds max_abs_h_deg it falls back to the near solution: 12 hover steps cannot finish it and the
    residual rotation carries into the descend and presses on the object (the main failure source in the old demo data).
    """
    rad_az = float(np.degrees(np.arctan2(snap_xy_rel[1], snap_xy_rel[0])))
    h0 = float(yaw_long_deg) + 90.0 - float(closing_yaw_home_deg)
    h_near = ((h0 + 90.0) % 180.0) - 90.0
    h_alt = h_near + 180.0 if h_near <= 0.0 else h_near - 180.0
    first, second = h_near, h_alt
    if yaw_verify_rel_deg is not None:
        h_v = rad_az + float(yaw_verify_rel_deg)
        if (abs(_wrap180_deg(h_alt - h_v)) < abs(_wrap180_deg(h_near - h_v))
                and abs(_wrap180_deg(h_alt)) <= float(max_abs_h_deg)):
            first, second = h_alt, h_near
    return _wrap180_deg(first - rad_az), _wrap180_deg(second - rad_az)


def _thresholds(args: Args):
    """Tiered fallback sequence of candidate C thresholds: target_c, target_c-step, ... , not below target_c_floor."""
    thrs = []
    t = float(args.target_c)
    while t >= float(args.target_c_floor) - 1e-6:
        thrs.append(round(t, 4))
        t -= float(args.target_c_step)
    if not thrs:
        thrs = [float(args.target_c)]
    return thrs


def _build_grid(args: Args) -> Tuple[np.ndarray, int, int]:
    m = float(args.grid_margin)
    x_lo, x_hi = args.x_min + m, args.x_max - m
    y_lo, y_hi = args.y_min + m, args.y_max - m
    if float(args.grid_step) > 0:
        nx = max(2, int(np.ceil((x_hi - x_lo) / float(args.grid_step))) + 1)
        ny = max(2, int(np.ceil((y_hi - y_lo) / float(args.grid_step))) + 1)
    else:
        nx, ny = int(args.nx), int(args.ny)
    xs = np.linspace(x_lo, x_hi, nx)
    ys = np.linspace(y_lo, y_hi, ny)
    YY, XX = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([XX.ravel(), YY.ravel()], axis=1).astype(np.float64), nx, ny


def _file_fingerprint(*paths) -> list:
    out = []
    for p in paths:
        try:
            st = os.stat(str(p))
            out.append([int(st.st_mtime_ns), int(st.st_size)])
        except OSError:
            out.append(None)
    return out


def _pick_two_targets(XY2, YAW2, C2, med2, mean2, p10_2, ov2,
                      plate_rel, plate_idx, ref, a):
    min_sep = float(a.search_pair_min_sep)
    dmin = float(a.search_min_obj_plate_dist)
    n_pl = len(plate_idx)
    cand_ok = np.isfinite(med2)

    seen_xy, pool = set(), []
    for i in np.argsort(-np.where(cand_ok, med2, -np.inf)):
        i = int(i)
        if not np.isfinite(med2[i]):
            continue
        key = (round(float(XY2[i, 0]), 4), round(float(XY2[i, 1]), 4))
        if key in seen_xy:
            continue
        seen_xy.add(key)
        pool.append(i)
        if int(a.search_pair_pool) > 0 and len(pool) >= int(a.search_pair_pool):
            break
    assert pool, "没有有限 C 的候选，无法选终点"
    pool = np.asarray(pool, dtype=np.int64)

    D_all = np.linalg.norm(XY2[pool][:, None, :2] - plate_rel[None, :, :], axis=2)   # [P,N]
    ok_all = D_all >= dmin
    D_s = np.linalg.norm(XY2[pool][:, None, :2] - plate_rel[plate_idx][None, :, :], axis=2)
    ok_s = D_s >= dmin

    def served_c(li, ri):
        out = []
        for pi in range(n_pl):
            c_pi = float(C2[pool[li], pi]) if ok_s[li, pi] else (
                float(C2[pool[ri], pi]) if ok_s[ri, pi] else np.nan)
            if np.isfinite(c_pi):
                out.append(c_pi)
        return float(np.mean(out)) if out else -1.0

    def tinfo(idx):
        return {"x": float(XY2[idx, 0]), "y": float(XY2[idx, 1]), "yaw": float(YAW2[idx]),
                "mean": float(mean2[idx]), "med": float(med2[idx]),
                "p10": float(p10_2[idx]), "ov": float(ov2[idx]),
                "scores": [None if not np.isfinite(v) else float(v) for v in C2[idx]]}

    plates_rel = [[float(u), float(v)] for u, v in plate_rel[plate_idx]]

    c_ok = np.array([bool(np.isfinite(med2[p])) and float(med2[p]) >= float(a.search_pair_c)
                     for p in pool], dtype=bool)
    relaxed = False
    if int(c_ok.sum()) < 2:
        relaxed = True
        c_ok = np.array([bool(np.isfinite(med2[p])) for p in pool], dtype=bool)
        print(f"[bc][target] 中位 C≥{float(a.search_pair_c):.2f} 的候选不足 2 个 ⇒ "
              "放宽为全部有限候选", flush=True)
    cand = np.flatnonzero(c_ok)

    if cand.size < 2:
        if cand.size == 1:
            b = int(cand[0])
        else:
            b = int(pool[int(np.argmax(np.where(np.isfinite(med2[pool]), med2[pool], -np.inf)))])
        print("[bc][target] 有效候选不足 2 个 ⇒ 退回单终点", flush=True)
        info = {"med": float(med2[pool[b]]), "mean": float(mean2[pool[b]]),
                "p10": float(p10_2[pool[b]]), "ov": float(ov2[pool[b]]),
                "plates": int(n_pl), "ref": int(ref), "n_targets": 1,
                "plates_rel": plates_rel, "target_scores": [tinfo(pool[b])]}
        return [(float(XY2[pool[b], 0]), float(XY2[pool[b], 1]), float(YAW2[pool[b]]))], info

    p1 = int(cand[np.argmin(np.linalg.norm(XY2[pool[cand], :2], axis=1))])
    d1 = np.linalg.norm(XY2[pool[cand], :2] - XY2[pool[p1], :2], axis=1)
    far = cand[d1 >= min_sep]
    if far.size:
        d2 = np.linalg.norm(XY2[pool[far], :2] - XY2[pool[p1], :2], axis=1)
        p2 = int(far[int(np.argmin(d2))])
    else:
        relaxed = True
        p2 = int(cand[int(np.argmax(d1))])
        print(f"[bc][target] 没有候选距 T1 ≥ {min_sep * 100:.0f}cm ⇒ 取离 T1 最远的点作 T2",
              flush=True)
    i, j = pool[p1], pool[p2]
    seps = float(np.linalg.norm(XY2[i, :2] - XY2[j, :2]))
    cov = float((ok_all[p1] | ok_all[p2]).mean())
    targets = [(float(XY2[i, 0]), float(XY2[i, 1]), float(YAW2[i])),
               (float(XY2[j, 0]), float(XY2[j, 1]), float(YAW2[j]))]
    info = {"med": float(min(float(med2[i]), float(med2[j]))),
            "mean": float(served_c(p1, p2)), "p10": float(min(p10_2[i], p10_2[j])),
            "ov": float((ov2[i] + ov2[j]) / 2.0), "plates": int(n_pl),
            "ref": int(ref), "n_targets": 2, "pair_sep": seps, "pair_cov": cov,
            "relaxed": bool(relaxed), "plates_rel": plates_rel,
            "target_scores": [tinfo(i), tinfo(j)]}
    print(f"[bc][target] 双终点：T1(离base最近) x={targets[0][0]:+.3f} y={targets[0][1]:+.3f} "
          f"yaw={targets[0][2]:+.1f}° (med={med2[i]:.3f} mean={mean2[i]:.3f} "
          f"p10={p10_2[i]:.3f} ov={ov2[i]:.2f}) | T2(距T1={seps * 100:.1f}cm) "
          f"x={targets[1][0]:+.3f} y={targets[1][1]:+.3f} yaw={targets[1][2]:+.1f}° "
          f"(med={med2[j]:.3f} mean={mean2[j]:.3f} p10={p10_2[j]:.3f} ov={ov2[j]:.2f}) | "
          f"覆盖={cov * 100:.1f}% 采用C均值={info['mean']:.3f} min(中位)={info['med']:.3f}",
          flush=True)
    for _name, _idx in (("T1", i), ("T2", j)):
        print(f"[bc][target]   {_name} x={XY2[_idx, 0]:+.3f} y={XY2[_idx, 1]:+.3f} "
              f"yaw={YAW2[_idx]:+.1f}° mean={mean2[_idx]:.3f} "
              f"scores={[None if not np.isfinite(v) else round(float(v), 4) for v in C2[_idx]]}",
              flush=True)
    print(f"[bc][target] 评分用的 {n_pl} 个容器位置(rel)="
          f"{[[round(u, 3), round(v, 3)] for u, v in plates_rel]}", flush=True)
    return targets, info


def _euler2quat_zyx_wxyz(roll_deg, pitch_deg, yaw_deg):
    from scipy.spatial.transform import Rotation as _R
    q = _R.from_euler('ZYX', [yaw_deg, pitch_deg, roll_deg], degrees=True).as_quat()  # xyzw
    return np.asarray([q[3], q[0], q[1], q[2]], dtype=np.float32)


def _quat_to_ypr_deg(q_wxyz):
    from scipy.spatial.transform import Rotation as _R
    q = np.asarray(q_wxyz, dtype=np.float64)
    yaw, pitch, roll = _R.from_quat([q[1], q[2], q[3], q[0]]).as_euler('ZYX', degrees=True)
    return float(yaw), float(pitch), float(roll)


def _search_global_target(args, dev, cv2, unwrapped, carrot, plate, base_xy,
                          states, carrot_p_full, carrot_q, plate_w, grid_rel,
                          c_stored, ref_mask,
                          policy, base_vla, scorer, text_vec1, instruction,
                          save_img_dir=None):
    import torch
    from mani_skill.utils.structs.pose import Pose

    from train_recover import gpu_sync

    a = args
    n_g = int(unwrapped.agent.robot.pose.p.shape[0])
    base = np.asarray(base_xy, dtype=np.float64).reshape(2)
    plate_rel = np.asarray(plate_w, dtype=np.float64) - base[None, :]
    carrot_p_full = np.asarray(carrot_p_full, dtype=np.float64)
    c_stored = np.asarray(c_stored, dtype=np.float64)
    ref_mask = np.asarray(ref_mask, dtype=bool)

    if not ref_mask.any():
        ref_mask = np.isfinite(c_stored)
    ref = int(np.argmax(np.where(ref_mask, c_stored, -np.inf)))
    st_ref = torch.as_tensor(np.repeat(states[ref][None], n_g, 0), dtype=torch.float32, device=dev)
    unwrapped.set_state(st_ref)
    gpu_sync(unwrapped)
    PZ = float(plate.pose.p[0, 2])
    PQ = plate.pose.q[0:1].clone().to(torch.float32)
    z_rest = float(np.median(carrot_p_full[:, 2]))

    ref_yaw, ref_pitch, ref_roll = _quat_to_ypr_deg(carrot_q[ref])
    print(f"[bc][target] 参考快照 {ref}：c={c_stored[ref]:.3f} z_rest={z_rest:.4f} "
          f"base={base.round(4).tolist()}  "
          f"沿用快照姿态 roll={ref_roll:+.2f}° pitch={ref_pitch:+.2f}° "
          f"yaw={ref_yaw:+.2f}°（搜索时只改 yaw）", flush=True)

    rng = np.random.default_rng(int(a.seed))
    n_pl = int(min(max(1, int(a.search_plates)), len(plate_rel)))
    sel = [int(rng.integers(len(plate_rel)))]
    d = np.linalg.norm(plate_rel - plate_rel[sel[0]], axis=1)
    for _ in range(n_pl - 1):
        i = int(np.argmax(d))
        if d[i] <= 0:
            break
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(plate_rel - plate_rel[i], axis=1))
    plate_idx = np.asarray(sorted(sel), dtype=np.int64)

    def eval_cands(xy_rel, yaw_deg):
        n = len(xy_rel)
        yaw_deg_arr = np.asarray(yaw_deg, dtype=np.float64)
        q_all = np.stack([
            _euler2quat_zyx_wxyz(ref_roll, ref_pitch, float(y))
            for y in yaw_deg_arr], axis=0).astype(np.float32)
        obj_w = np.asarray(xy_rel, dtype=np.float64) + base[None, :]
        out = np.full((n, len(plate_idx)), np.nan)
        ov = np.zeros((n, len(plate_idx)), dtype=bool)
        for pi, pj in enumerate(plate_idx):
            pw = np.asarray(plate_w[int(pj)], dtype=np.float64)
            ov[:, pi] = np.linalg.norm(obj_w - pw[None, :], axis=1) < float(a.search_min_obj_plate_dist)
            for s0 in range(0, n, n_g):
                m = min(n_g, n - s0)
                pad = _pad_index(np.arange(s0, s0 + m), n_g)
                unwrapped.set_state(st_ref)
                pp = torch.tensor([[pw[0], pw[1], PZ]] * n_g, device=dev, dtype=torch.float32)
                plate.set_pose(Pose.create_from_pq(p=pp, q=PQ.repeat(n_g, 1).contiguous()))
                p = torch.as_tensor(
                    np.stack([obj_w[pad, 0], obj_w[pad, 1], np.full(n_g, z_rest)], axis=1),
                    dtype=torch.float32, device=dev)
                q = torch.as_tensor(q_all[pad], dtype=torch.float32, device=dev)
                carrot.set_pose(Pose.create_from_pq(p=p, q=q))
                gpu_sync(unwrapped)
                _settle_object(unwrapped, carrot, a.grid_settle_iter, a.grid_settle_chunk,
                               a.grid_lin_eps, a.grid_ang_eps)
                p_now = carrot.pose.p.to(torch.float32)
                drift = (p_now[:m, :2] - p[:m, :2]).norm(dim=1).detach().cpu().numpy()
                cam = unwrapped.get_obs()["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
                cur = _to224(cam, cv2)[:m]
                emb = _encode_images(policy, base_vla, cur, instruction, a.infer_batch, dev)
                c = _score(scorer, np.repeat(text_vec1, m, axis=0), emb, dev)
                c[drift > float(a.search_max_drift)] = np.nan
                out[s0:s0 + m, pi] = c
            out[ov[:, pi], pi] = np.nan
        return out, ov

    def summarise(C, OV):
        return (np.nanmedian(C, axis=1), np.nanmean(C, axis=1),
                np.nanpercentile(C, 10, axis=1), OV.mean(axis=1))

    def order_of(med, ovr):
        key = np.where((ovr <= float(a.search_max_overlap)) & np.isfinite(med), med, -1.0)
        if np.all(key == -1.0):
            key = np.where(np.isfinite(med), med, -1.0)
        return np.argsort(-key)

    XY = np.asarray(grid_rel, dtype=np.float64)
    C1, OV1 = eval_cands(XY, np.zeros(len(XY), dtype=np.float64))
    med1, mean1, p10_1, ov1 = summarise(C1, OV1)
    o1 = order_of(med1, ov1)
    print(f"[bc][target] stage1（位置）：{len(XY)} 个 (x,y) × {len(plate_idx)} 容器，yaw=0°",
          flush=True)
    for r in o1[:5]:
        print(f"    x={XY[r, 0]:+.3f} y={XY[r, 1]:+.3f} med={med1[r]:.3f} mean={mean1[r]:.3f} "
              f"p10={p10_1[r]:.3f} ov={ov1[r]:.2f}", flush=True)

    XY2, YAW2 = XY, np.zeros(len(XY), dtype=np.float64)
    C2, OV2 = C1, OV1
    med2, mean2, p10_2, ov2 = med1, mean1, p10_1, ov1
    if not bool(a.search_two_targets):
        b = int(o1[0])
        base_targets = [(float(XY[b, 0]), float(XY[b, 1]), 0.0)]
        base_info = {"med": float(med2[b]), "mean": float(mean2[b]),
                     "p10": float(p10_2[b]), "ov": float(ov2[b]),
                     "plates": int(len(plate_idx)), "ref": int(ref), "n_targets": 1,
                     "plates_rel": [[float(u), float(v)] for u, v in plate_rel[plate_idx]]}
    else:
        base_targets, base_info = _pick_two_targets(XY2, YAW2, C2, med2, mean2, p10_2, ov2,
                                                    plate_rel, plate_idx, ref, a)

    yaw_grid = np.arange(-180.0, 180.0 - 1e-9, float(a.search_yaw_step_deg))
    targets, tinfo_list = [], []
    print(f"[bc][target] stage2（朝向）：{len(base_targets)} 个终点 × {len(yaw_grid)} 档 yaw "
          f"（步长 {float(a.search_yaw_step_deg):.0f}°）", flush=True)
    for ti_, (x_t, y_t, _yaw_prior) in enumerate(base_targets):
        XYr = np.repeat(np.asarray([[x_t, y_t]], dtype=np.float64), len(yaw_grid), axis=0)
        Cy, OVy = eval_cands(XYr, yaw_grid)
        medy, meany, p10y, ovy = summarise(Cy, OVy)
        oy = order_of(medy, ovy)
        ky = int(oy[0])
        yaw_best = float(yaw_grid[ky])
        targets.append((float(x_t), float(y_t), yaw_best))
        tinfo_list.append({
            "x": float(x_t), "y": float(y_t), "yaw": yaw_best,
            "mean": float(meany[ky]), "med": float(medy[ky]),
            "p10": float(p10y[ky]), "ov": float(ovy[ky]),
            "scores": [None if not np.isfinite(v) else float(v) for v in Cy[ky]],
            "yaw_scan": [{"yaw": float(yaw_grid[k]), "med": float(medy[k]),
                          "mean": float(meany[k]), "p10": float(p10y[k]),
                          "ov": float(ovy[k])} for k in range(len(yaw_grid))],
        })
        print(f"    T{ti_ + 1} x={x_t:+.3f} y={y_t:+.3f} 最优 yaw={yaw_best:+.0f}° "
              f"med={medy[ky]:.3f} mean={meany[ky]:.3f} p10={p10y[ky]:.3f} ov={ovy[ky]:.2f}",
              flush=True)
        top_yaw = [int(k) for k in oy[:3]]
        print("       yaw 扫描前三：" + " | ".join(
            f"{yaw_grid[k]:+.0f}° med={medy[k]:.3f} mean={meany[k]:.3f}" for k in top_yaw),
            flush=True)

    info = dict(base_info)
    info.update({"n_targets": len(targets), "yaw_scanned": True,
                 "med": float(min(t["med"] for t in tinfo_list)),
                 "mean": float(np.mean([t["mean"] for t in tinfo_list])),
                 "p10": float(min(t["p10"] for t in tinfo_list)),
                 "ov": float(np.mean([t["ov"] for t in tinfo_list])),
                 "target_scores": tinfo_list})

    def _save_target_images(targets_, save_dir):
        if not save_dir:
            return
        from pathlib import Path as _Path
        _Path(save_dir).mkdir(parents=True, exist_ok=True)
        mid_pi = plate_idx[len(plate_idx) // 2] if len(plate_idx) > 0 else 0
        pw_mid = np.asarray(plate_w[int(mid_pi)], dtype=np.float64)
        for ti, (xr, yr, yaw_t) in enumerate(targets_):
            unwrapped.set_state(st_ref)
            pp = torch.tensor([[pw_mid[0], pw_mid[1], PZ]] * n_g, device=dev, dtype=torch.float32)
            plate.set_pose(Pose.create_from_pq(p=pp, q=PQ.repeat(n_g, 1).contiguous()))
            pobj = torch.as_tensor(
                np.stack([[float(base[0]) + float(xr)] * n_g,
                          [float(base[1]) + float(yr)] * n_g,
                          np.full(n_g, z_rest)], axis=1),
                dtype=torch.float32, device=dev)
            qobj = torch.as_tensor(
                _euler2quat_zyx_wxyz(ref_roll, ref_pitch, float(yaw_t))[None].repeat(n_g, 0),
                dtype=torch.float32, device=dev)
            carrot.set_pose(Pose.create_from_pq(p=pobj, q=qobj))
            gpu_sync(unwrapped)
            _settle_object(unwrapped, carrot, a.grid_settle_iter, a.grid_settle_chunk,
                           a.grid_lin_eps, a.grid_ang_eps)
            cam = unwrapped.get_obs()["sensor_data"]["3rd_view_camera"]["rgb"]
            img = cam[0].detach().cpu().numpy()  # [H,W,3] uint8 RGB
            out_path = _Path(save_dir) / f"target_{ti}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print(f"[bc][target] 保存目标点图像 → {out_path}  "
                  f"(x={xr:+.3f}, y={yr:+.3f}, yaw={yaw_t:+.1f}°)", flush=True)

    _save_target_images(targets, save_img_dir)
    return targets, info


def _to224(cam: "torch.Tensor", cv2) -> np.ndarray:
    arr = cam.detach().cpu().numpy()
    return np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_AREA) for a in arr])


def _encode_images(policy, base_vla, imgs_u8: np.ndarray, instr: str, infer_batch: int,
                   dev) -> np.ndarray:
    import torch

    from dcap_step1 import _compute_image_features

    arr = torch.as_tensor(np.ascontiguousarray(imgs_u8), dtype=torch.uint8)
    outs = []
    with torch.no_grad():
        for s in range(0, arr.shape[0], max(1, int(infer_batch))):
            chunk = arr[s:s + int(infer_batch)].to(dev)
            b = int(chunk.shape[0])
            emb, _ = _compute_image_features(policy, base_vla, chunk, [instr] * b, np.float32)
            outs.append(emb)
    return np.concatenate(outs, axis=0).astype(np.float16)


def _score(scorer, text_vec: np.ndarray, img_emb: np.ndarray, dev, batch: int = 512) -> np.ndarray:
    import torch

    t = torch.as_tensor(np.asarray(text_vec, dtype=np.float32), device=dev)
    i = torch.as_tensor(np.asarray(img_emb, dtype=np.float32), device=dev)
    out = torch.empty(t.shape[0], device=dev)
    with torch.no_grad():
        for s in range(0, t.shape[0], batch):
            out[s:s + batch] = scorer(t[s:s + batch], i[s:s + batch])
    return out.float().cpu().numpy()


def _settle_object(unwrapped, carrot_actor, iters: int, chunk: float,
                   lin_eps: float, ang_eps: float):
    import torch

    for _ in range(max(1, int(iters))):
        unwrapped._settle(chunk)
        v = carrot_actor.linear_velocity.to(torch.float32).norm(dim=1).max().item()
        w = carrot_actor.angular_velocity.to(torch.float32).norm(dim=1).max().item()
        if v < lin_eps and w < ang_eps:
            break


def _reset_ctrl_targets(unwrapped):
    ctrl = unwrapped.agent.controller
    ctrl.reset()
    for c in ctrl.controllers.values():
        c.set_drive_targets(c.qpos)
    import train_recover as tr
    tr.gpu_sync(unwrapped)


def _ik_ok(unwrapped, p_world, q_tgt_base, thresh: float = 0.01, pos_only: bool = True) -> bool:
    import torch
    from mani_skill.utils.structs.pose import Pose

    import train_recover as tr

    arm_kin = unwrapped.agent.controller.controllers["arm"].kinematics
    p_w = torch.as_tensor(p_world, device=unwrapped.device, dtype=torch.float32).reshape(1, 3)
    n_env = int(unwrapped.agent.robot.pose.p.shape[0])
    pb = tr.world_to_base(unwrapped, p_w.expand(n_env, -1))[:1]
    q0 = torch.as_tensor(np.asarray(unwrapped.initial_qpos), device=p_w.device,
                         dtype=torch.float32).reshape(1, -1)
    sol = arm_kin.compute_ik(
        Pose.create_from_pq(p=pb, q=q_tgt_base.reshape(-1, 4)[:1].to(torch.float32)),
        q0, pos_only=bool(pos_only))
    fk = arm_kin.compute_fk(sol)
    return float((fk.p - pb).norm(dim=1).max()) <= float(thresh)


def _ik_solve(unwrapped, target_w, q_tgt_base, seeds, ref=None, tol=5e-3, margin=5e-3):
    import torch
    from mani_skill.utils.structs.pose import Pose

    import train_recover as tr

    kin = unwrapped.agent.controller.controllers["arm"].kinematics
    p1 = torch.as_tensor(target_w, device=unwrapped.device, dtype=torch.float32).reshape(1, 3)
    n_env = int(unwrapped.agent.robot.pose.p.shape[0])
    pb = tr.world_to_base(unwrapped, p1.expand(n_env, -1))[:1]
    qlim = unwrapped.agent.robot.get_qlimits().to(torch.float32)[0, :6]
    lo, hi = qlim[:, 0] + margin, qlim[:, 1] - margin
    ref6 = None if ref is None else ref.reshape(-1)[:6].to(pb.device)
    best = None
    for q0 in seeds:
        q0 = q0.to(pb.device).reshape(1, -1)
        sol = kin.compute_ik(
            Pose.create_from_pq(p=pb, q=q_tgt_base.reshape(-1, 4)[:1].to(torch.float32)),
            q0, pos_only=False)
        res = float((kin.compute_fk(sol).p - pb).norm(dim=1).max())
        if res > tol:
            continue
        s6 = sol[0, :6]
        if bool(((s6 < lo) | (s6 > hi)).any()):
            continue
        d = float((s6 - (ref6 if ref6 is not None else q0.reshape(-1)[:6])).norm())
        if best is None or d < best[0]:
            best = (d, sol.clone())
    return None if best is None else best[1]


def _seg_in_frame(seg, scene_id, margin_px, H, W):
    import torch

    m = seg == scene_id
    n_pix = int(m.sum().item())
    if n_pix == 0:
        return n_pix, False
    ys_, xs_ = torch.nonzero(m, as_tuple=True)
    fif = (int(xs_.min()) >= margin_px and int(ys_.min()) >= margin_px
           and int(xs_.max()) <= W - 1 - margin_px
           and int(ys_.max()) <= H - 1 - margin_px)
    return n_pix, fif


# ======================================================================================
# ======================================================================================
class DemoRunner:
    def __init__(self, unwrapped, carrot_actor, args: Args, dev, cv2):
        self.u = unwrapped
        self.carrot = carrot_actor
        self.args = args
        self.dev = dev
        self.cv2 = cv2
        self.clear()

    def clear(self):
        self.img = []       # [T,224,224,3] uint8 np
        self.act = []       # [T,7] f32 np
        self.phase = []     # [T] int
        self.tcp = []       # [T,3]
        self.obj = []       # [T,3]
        self.qpos = []
        self.obs224 = None

    def start(self):
        import torch

        obs = self.u.get_obs()["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
        self.obs224 = _to224(obs, self.cv2)[0]

    def _push(self, act, phase):
        self.img.append(self.obs224.copy())
        self.act.append(act[0].detach().cpu().numpy().astype(np.float32).copy())
        self.phase.append(int(phase))
        self.tcp.append(self.u.agent.tcp.pose.p[0].detach().cpu().numpy().astype(np.float64).copy())
        self.obj.append(self.carrot.pose.p[0].detach().cpu().numpy().astype(np.float64).copy())
        self.qpos.append(self.u.agent.robot.get_qpos()[0].detach().cpu().numpy().astype(np.float32).copy())

    def drive(self, target_w, q_tgt_base, n_steps, gripper_open, phase, tol=2e-3,
              force=False, step=None, hold_rot=True):
        import torch
        from mani_skill.utils.geometry.rotation_conversions import (
            quaternion_multiply, quaternion_invert, quaternion_to_matrix, matrix_to_euler_angles)

        import train_recover as tr

        B = target_w.shape[0]
        ee = float(self.args.ee_step if step is None else step)
        rot_step = float(self.args.rot_step_hover if int(phase) == 0 else self.args.rot_step)
        tol_rot = float(self.args.rot_tol)
        act_grip = torch.full((B, 1), 1.0 if gripper_open else -1.0,
                              device=target_w.device, dtype=torch.float32)
        for _ in range(int(n_steps)):
            p_w = self.u.agent.tcp.pose.p.to(torch.float32)
            err = tr.world_to_base(self.u, target_w) - tr.world_to_base(self.u, p_w)
            pos_done = err.norm(dim=1) < tol
            if hold_rot:
                q_cur = (self.u.agent.robot.pose.inv() * self.u.agent.tcp.pose).q.to(torch.float32)
                dq = quaternion_multiply(q_tgt_base, quaternion_invert(q_cur))
                euler = matrix_to_euler_angles(quaternion_to_matrix(dq), "XYZ")
                rot_err = euler.abs().max(dim=1).values
                act_rot = torch.clamp(euler, -rot_step, rot_step)
            else:
                rot_err = None
                act_rot = torch.zeros((B, 3), device=target_w.device, dtype=torch.float32)
            pose_done = (pos_done & (rot_err < tol_rot)) if hold_rot else pos_done
            if not force:
                if bool(pose_done.all()):
                    break
                d = torch.where(pos_done.unsqueeze(1), torch.zeros_like(err),
                                torch.clamp(err, -ee, ee))
                if hold_rot:
                    act_rot = torch.where((rot_err < tol_rot).unsqueeze(1),
                                          torch.zeros_like(act_rot), act_rot)
            else:
                d = torch.clamp(err, -ee, ee)
            act = torch.cat([d, act_rot, act_grip], dim=1)
            self._push(act, phase)
            obs = self.u.step(act)[0]["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
            self.obs224 = _to224(obs, self.cv2)[0]

    def drive_joint(self, q_goal, phase, dq_max=None, dcart_max=None, sim_steps=1):
        import math
        import torch
        from mani_skill.utils.geometry.rotation_conversions import (
            matrix_to_euler_angles, quaternion_invert, quaternion_multiply,
            quaternion_to_matrix)

        import train_recover as tr

        kin = self.u.agent.controller.controllers["arm"].kinematics
        dev = self.dev
        dq_max = float(self.args.transport_dq_max if dq_max is None else dq_max)
        dcart_max = float(self.args.transport_dcart_max if dcart_max is None else dcart_max)
        q_now = self.u.agent.robot.get_qpos().to(torch.float32)
        q6 = q_now[0, :6].clone()
        dq = q_goal.reshape(6).to(dev) - q6
        dmax = float(dq.abs().max())
        if dmax < 1e-3:
            return 0
        n = max(2, int(math.ceil(dmax / dq_max)))
        ts = torch.linspace(0.0, 1.0, n + 1, device=dev)
        qs = q6 + dq * ts.unsqueeze(1)
        pk = kin.compute_fk(qs)
        length = float((pk.p[1:] - pk.p[:-1]).norm(dim=1).sum())
        m = max(n, int(math.ceil(length / dcart_max)))
        ts = torch.linspace(0.0, 1.0, m + 1, device=dev)
        qs = q6 + dq * ts.unsqueeze(1)
        fkb = kin.compute_fk(qs)
        fkw = self.u.agent.robot.pose * fkb          # world Pose
        tcp0 = self.u.agent.tcp.pose
        rel = tcp0.inv() * self.carrot.pose
        grip = torch.full((1, 1), -1.0, device=dev, dtype=torch.float32)
        zero = torch.cat([torch.zeros((1, 6), device=dev, dtype=torch.float32), grip], dim=1)
        for i in range(1, m + 1):
            dp = (fkb.p[i:i + 1] - fkb.p[i - 1:i]).to(torch.float32)
            dqr = quaternion_multiply(fkb.q[i:i + 1], quaternion_invert(fkb.q[i - 1:i]))
            rot = matrix_to_euler_angles(quaternion_to_matrix(dqr), "XYZ")
            self._push(torch.cat([dp, rot, grip], dim=1), phase)
            q7 = torch.cat([qs[i:i + 1], self.u.agent.robot.get_qpos()[0, 6:].reshape(1, -1)], dim=1)
            self.u.agent.robot.set_qpos(q7)
            if hasattr(self.u.agent.robot, "set_qvel"):
                self.u.agent.robot.set_qvel(torch.zeros_like(q7))
            self.carrot.set_pose(fkw[i:i + 1] * rel)
            if hasattr(self.carrot, "set_linear_velocity"):
                self.carrot.set_linear_velocity(torch.zeros((1, 3), device=dev))
                self.carrot.set_angular_velocity(torch.zeros((1, 3), device=dev))
            tr.gpu_sync(self.u)
            obs = None
            for _ in range(int(sim_steps)):
                obs = self.u.step(zero)[0]["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
            self.obs224 = _to224(obs, self.cv2)[0]
        if os.environ.get("BC_DEBUG"):
            print(f"[drv-joint] ph={phase} m={m} len={length * 100:.1f}cm "
                  f"tcp={np.round(self.u.agent.tcp.pose.p[0].cpu().numpy(), 3)} "
                  f"q={np.round(self.u.agent.robot.get_qpos()[0, :6].cpu().numpy(), 2)}", flush=True)
        return m

    def stack(self):
        return {
            "actions": np.asarray(self.act, dtype=np.float32),
            "phase": np.asarray(self.phase, dtype=np.int8),
            "tcp_p": np.asarray(self.tcp, dtype=np.float32),
            "carrot_p": np.asarray(self.obj, dtype=np.float32),
            "qpos": np.asarray(self.qpos, dtype=np.float32),
            "images": np.asarray(self.img, dtype=np.uint8),
        }


def _grasp_geometry(c0, base_xy, q_home_w, yaw_rel_deg, pitch_deg):
    import torch
    from mani_skill.utils.geometry.rotation_conversions import quaternion_multiply

    rel = c0[:, :2] - base_xy
    rad_az = torch.atan2(rel[:, 1], rel[:, 0])
    heading = rad_az + float(np.deg2rad(yaw_rel_deg))
    pitch = float(np.deg2rad(pitch_deg))

    ap = torch.stack([
        float(np.sin(pitch)) * torch.cos(heading),
        float(np.sin(pitch)) * torch.sin(heading),
        torch.full_like(heading, -float(np.cos(pitch))),
    ], dim=1)

    perp_axis = torch.stack([-torch.sin(heading), torch.cos(heading),
                             torch.zeros_like(heading)], dim=1)
    q_home_w = q_home_w.to(torch.float32).reshape(1, 4).repeat(c0.shape[0], 1)
    half = 0.5 * heading
    qz = torch.stack([torch.cos(half), torch.zeros_like(half), torch.zeros_like(half),
                      torch.sin(half)], dim=1)
    q_tgt_world = quaternion_multiply(qz, q_home_w)
    if abs(pitch) > 1e-9:
        halfp = 0.5 * pitch
        qp = torch.cat([torch.full_like(perp_axis[:, :1], float(np.cos(halfp))),
                        perp_axis * float(np.sin(halfp))], dim=1)
        q_tgt_world = quaternion_multiply(qp, q_tgt_world)
    return ap, q_tgt_world


# ======================================================================================
# ======================================================================================
class SlotRec:
    __slots__ = ("img", "act", "phase", "tcp", "obj", "qpos")

    def __init__(self):
        self.clear()

    def clear(self):
        self.img, self.act, self.phase, self.tcp, self.obj, self.qpos = [], [], [], [], [], []

    def push(self, img_u8, act, phase, tcp, obj, qpos):
        self.img.append(img_u8.copy())
        self.act.append(act)
        self.phase.append(int(phase))
        self.tcp.append(tcp)
        self.obj.append(obj)
        self.qpos.append(qpos)

    def stack(self):
        return {
            "actions": np.asarray(self.act, dtype=np.float32),
            "phase": np.asarray(self.phase, dtype=np.int8),
            "images": np.asarray(self.img, dtype=np.uint8),
            "tcp_p": np.asarray(self.tcp, dtype=np.float32),
            "carrot_p": np.asarray(self.obj, dtype=np.float32),
            "qpos": np.asarray(self.qpos, dtype=np.float32),
        }


class RoundState:
    __slots__ = ("obs224", "cv2")

    def __init__(self, obs224, cv2):
        self.obs224 = obs224
        self.cv2 = cv2


def _grasp_geometry_b(c0, base_xy, q_home_w, yaw_deg_b, pitch_deg_b):
    import torch
    from mani_skill.utils.geometry.rotation_conversions import quaternion_multiply

    B = c0.shape[0]
    rel = c0[:, :2] - base_xy
    rad_az = torch.atan2(rel[:, 1], rel[:, 0])
    heading = rad_az + torch.deg2rad(yaw_deg_b.to(torch.float32))
    pitch = torch.deg2rad(pitch_deg_b.to(torch.float32))
    sinp, cosp = torch.sin(pitch), torch.cos(pitch)
    ap = torch.stack([sinp * torch.cos(heading), sinp * torch.sin(heading), -cosp], dim=1)
    perp = torch.stack([-torch.sin(heading), torch.cos(heading), torch.zeros_like(heading)], dim=1)
    q_home_w = q_home_w.to(torch.float32).reshape(1, 4).repeat(B, 1)
    half = 0.5 * heading
    qz = torch.stack([torch.cos(half), torch.zeros_like(half), torch.zeros_like(half),
                      torch.sin(half)], dim=1)
    q = quaternion_multiply(qz, q_home_w)
    halfp = 0.5 * pitch
    qp = torch.cat([torch.cos(halfp).unsqueeze(1), perp * torch.sin(halfp).unsqueeze(1)], dim=1)
    return ap, quaternion_multiply(qp, q)


def _drive_batch(unwrapped, carrot, target_w, q_tgt_base, n_steps, gripper_open, phase,
                 args, st: RoundState, recs, alive, step=None, tol=2e-3, force=False,
                 hold_rot=True):
    import torch
    from mani_skill.utils.geometry.rotation_conversions import (
        matrix_to_euler_angles, quaternion_invert, quaternion_multiply,
        quaternion_to_matrix)

    import train_recover as tr

    B = target_w.shape[0]
    dev = target_w.device
    act_grip = torch.full((B, 1), 1.0 if gripper_open else -1.0, device=dev, dtype=torch.float32)
    ee = float(args.ee_step if step is None else step)
    rot_step = float(args.rot_step_hover if int(phase) == 0 else args.rot_step)
    tol_rot = float(args.rot_tol)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    for _ in range(int(n_steps)):
        p_w = unwrapped.agent.tcp.pose.p.to(torch.float32)
        err = tr.world_to_base(unwrapped, target_w) - tr.world_to_base(unwrapped, p_w)
        done = done | (err.norm(dim=1) < tol)
        if hold_rot:
            q_cur = (unwrapped.agent.robot.pose.inv() * unwrapped.agent.tcp.pose).q.to(torch.float32)
            dq = quaternion_multiply(q_tgt_base, quaternion_invert(q_cur))
            euler = matrix_to_euler_angles(quaternion_to_matrix(dq), "XYZ")
            rot_err = euler.abs().max(dim=1).values
            act_rot = torch.clamp(euler, -rot_step, rot_step)
        else:
            rot_err = None
            act_rot = torch.zeros((B, 3), device=dev, dtype=torch.float32)
        pose_done = (done & (rot_err < tol_rot)) if hold_rot else done
        if not force:
            _alive_t = torch.as_tensor([bool(x) for x in alive], dtype=torch.bool, device=dev)
            if bool((pose_done | ~_alive_t).all()):
                break
        d = torch.clamp(err, -ee, ee)
        if not force:
            m = done.unsqueeze(1)
            d = torch.where(m, torch.zeros_like(d), d)
            if hold_rot:
                act_rot = torch.where((rot_err < tol_rot).unsqueeze(1),
                                      torch.zeros_like(act_rot), act_rot)
        act = torch.cat([d, act_rot, act_grip], dim=1)
        if st is not None and recs is not None:
            act_np = act.detach().cpu().numpy().astype(np.float32)
            tcp_np = unwrapped.agent.tcp.pose.p.detach().cpu().numpy().astype(np.float64)
            obj_np = carrot.pose.p.detach().cpu().numpy().astype(np.float64)
            q_np = unwrapped.agent.robot.get_qpos().detach().cpu().numpy().astype(np.float32)
            for i in range(B):
                if alive[i]:
                    recs[i].push(st.obs224[i], act_np[i], phase, tcp_np[i], obj_np[i], q_np[i])
        obs = unwrapped.step(act)[0]["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
        if st is not None:
            st.obs224 = _to224(obs, st.cv2)
        if os.environ.get("BC_DEBUG") and phase in (3, 4):
            _p_after = unwrapped.agent.tcp.pose.p.to(torch.float32)
            for i in range(B):
                print(f"[bc][dbg-drive] ph={phase} slot{i} "
                      f"err={np.round(err[i].cpu().numpy(), 4)} "
                      f"d={np.round(d[i].cpu().numpy(), 4)} "
                      f"rot={np.round(act_rot[i].cpu().numpy(), 3)} "
                      f"tcp0={np.round(p_w[i].cpu().numpy(), 3)} "
                      f"tcp1={np.round(_p_after[i].cpu().numpy(), 3)}", flush=True)


def _drive_joint_batch(unwrapped, carrot, q_goals, phase, args, st: RoundState, recs, alive,
                       dq_max=None, dcart_max=None):
    import math

    import torch
    from mani_skill.utils.geometry.rotation_conversions import (
        matrix_to_euler_angles, quaternion_invert, quaternion_multiply,
        quaternion_to_matrix)

    from mani_skill.utils.structs.pose import Pose

    import train_recover as tr

    dev = carrot.pose.p.device
    B = len(q_goals)
    dq_max = float(args.transport_dq_max if dq_max is None else dq_max)
    dcart_max = float(args.transport_dcart_max if dcart_max is None else dcart_max)
    kin = unwrapped.agent.controller.controllers["arm"].kinematics
    q_now = unwrapped.agent.robot.get_qpos().to(torch.float32)
    base_pose = unwrapped.agent.robot.pose
    tcp0 = unwrapped.agent.tcp.pose
    rel = tcp0.inv() * carrot.pose

    paths = [None] * B
    m_all = [0] * B
    for i in range(B):
        if not alive[i] or q_goals[i] is None:
            continue
        q6 = q_now[i, :6].clone()
        dq = q_goals[i].reshape(6).to(dev) - q6
        dmax = float(dq.abs().max())
        if dmax < 1e-3:
            continue
        n = max(2, int(math.ceil(dmax / dq_max)))
        ts = torch.linspace(0.0, 1.0, n + 1, device=dev)
        qs = q6 + dq * ts.unsqueeze(1)
        pk = kin.compute_fk(qs)
        length = float((pk.p[1:] - pk.p[:-1]).norm(dim=1).sum())
        m = max(n, int(math.ceil(length / dcart_max)))
        ts = torch.linspace(0.0, 1.0, m + 1, device=dev)
        qs = q6 + dq * ts.unsqueeze(1)
        fkb = kin.compute_fk(qs)
        fkw = base_pose[i:i + 1] * Pose.create_from_pq(p=fkb.p, q=fkb.q)
        paths[i] = (qs, fkw.p, fkw.q, m)
        m_all[i] = m
    if os.environ.get("BC_DEBUG"):
        for i in range(B):
            if paths[i] is not None:
                qs, fkw_p, fkw_q, m = paths[i]
                _ps = (Pose.create_from_pq(p=fkw_p, q=fkw_q) * rel[i:i + 1]).p
                print(f"[bc][dbg-joint] phase={phase} slot{i} m={m_all[i]} "
                      f"rel_p={np.round(rel.p[i].cpu().numpy(), 3)} "
                      f"fk0={np.round(paths[i][1][0].cpu().numpy(), 3)} "
                      f"fk_end={np.round(paths[i][1][-1].cpu().numpy(), 3)} "
                      f"obj_zmin={float(_ps[:, 2].min()):.3f} "
                      f"tcp_zmin={float(fkw_p[:, 2].min()):.3f}", flush=True)
    max_m = max(m_all) if m_all else 0
    if max_m == 0:
        return 0

    grip = torch.full((B, 1), -1.0, device=dev, dtype=torch.float32)
    zero_act = torch.cat([torch.zeros((B, 6), device=dev, dtype=torch.float32), grip], dim=1)
    for s in range(1, max_m + 1):
        p_b = torch.empty((B, 3), device=dev, dtype=torch.float32)
        q_b = torch.empty((B, 4), device=dev, dtype=torch.float32)
        q7 = q_now.clone()
        for i in range(B):
            if paths[i] is None:
                p_b[i] = carrot.pose.p[i]
                q_b[i] = carrot.pose.q[i]
                continue
            qs, fkw_p, fkw_q, m = paths[i]
            k = min(s, m)
            q7[i, :6] = qs[k]
            _tcp_pose = Pose.create_from_pq(p=fkw_p[k].reshape(1, 3), q=fkw_q[k].reshape(1, 4))
            _obj_pose = _tcp_pose * rel[i:i + 1]
            p_b[i] = _obj_pose.p[0]
            q_b[i] = _obj_pose.q[0]
        act = zero_act.clone()
        for i in range(B):
            if paths[i] is None or s > m_all[i]:
                continue
            qs, fkw_p, fkw_q, m = paths[i]
            k = min(s, m)
            dp = (fkw_p[k] - fkw_p[max(0, k - 1)]).to(torch.float32)
            dqr = quaternion_multiply(fkw_q[k].reshape(1, 4),
                                      quaternion_invert(fkw_q[max(0, k - 1)].reshape(1, 4)))
            rot = matrix_to_euler_angles(quaternion_to_matrix(dqr), "XYZ")[0]
            act[i] = torch.cat([dp, rot, grip[i]], dim=0)
        tcp_np = unwrapped.agent.tcp.pose.p.detach().cpu().numpy().astype(np.float64)
        obj_np = carrot.pose.p.detach().cpu().numpy().astype(np.float64)
        q_np = unwrapped.agent.robot.get_qpos().detach().cpu().numpy().astype(np.float32)
        for i in range(B):
            if alive[i] and s <= m_all[i]:
                recs[i].push(st.obs224[i], act[i].detach().cpu().numpy().astype(np.float32),
                             phase, tcp_np[i], obj_np[i], q_np[i])
        unwrapped.agent.robot.set_qpos(q7)
        if hasattr(unwrapped.agent.robot, "set_qvel"):
            unwrapped.agent.robot.set_qvel(torch.zeros_like(q7))
        carrot.set_pose(Pose.create_from_pq(p=p_b, q=q_b))
        if hasattr(carrot, "set_linear_velocity"):
            carrot.set_linear_velocity(torch.zeros((B, 3), device=dev))
            carrot.set_angular_velocity(torch.zeros((B, 3), device=dev))
        tr.gpu_sync(unwrapped)
        obs = unwrapped.step(zero_act)[0]["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
        st.obs224 = _to224(obs, st.cv2)
    return max_m


def _snap_home_batch(unwrapped, args):
    import torch

    import train_recover as tr

    B = unwrapped.agent.robot.pose.p.shape[0]
    q0 = torch.as_tensor(np.asarray(unwrapped.initial_qpos), device=unwrapped.device,
                         dtype=torch.float32).reshape(1, -1)
    unwrapped.agent.reset(init_qpos=q0.repeat(B, 1))
    ctrl = unwrapped.agent.controller
    ctrl.reset()
    for c in ctrl.controllers.values():
        c.set_drive_targets(c.qpos)
    tr.gpu_sync(unwrapped)
    unwrapped._settle(args.settle_a)
    unwrapped._settle(args.settle_b)


def _settle_batch(unwrapped, carrot, args):
    import torch

    for _ in range(int(args.settle_max_iter)):
        unwrapped._settle(args.settle_chunk)
        v = carrot.linear_velocity.to(torch.float32).norm(dim=1).max().item()
        w = carrot.angular_velocity.to(torch.float32).norm(dim=1).max().item()
        if v < args.settle_lin_eps and w < args.settle_ang_eps:
            break


def _ik_solve_wrap(unwrapped, p_w, q_base, q_now, extra_seeds=()):
    import torch
    from mani_skill.utils.geometry.rotation_conversions import quaternion_multiply
    from mani_skill.utils.structs.pose import Pose

    import train_recover as tr

    kin = unwrapped.agent.controller.controllers["arm"].kinematics
    n_env = unwrapped.agent.robot.pose.p.shape[0]
    pb = tr.world_to_base(unwrapped, p_w.reshape(1, 3).expand(n_env, -1))[:1]
    ql = unwrapped.agent.robot.get_qlimits().to(torch.float32)[0, :6]
    q_now = q_now.reshape(6).to(torch.float32)
    q_tgt = q_base.reshape(-1, 4)[:1].to(torch.float32)
    two_pi = 6.283185307179586
    seeds = [q_now]
    for s in extra_seeds:
        seeds.append(torch.as_tensor(s, device=p_w.device, dtype=torch.float32).reshape(6))
    flipped = q_now.clone()
    flipped[3] = flipped[3] + 3.141592653589793
    flipped[4] = -flipped[4]
    flipped[5] = flipped[5] + 3.141592653589793
    seeds.append(flipped)

    best = None
    for s in seeds:
        sol = kin.compute_ik(Pose.create_from_pq(p=pb, q=q_tgt), s.reshape(1, -1).to(torch.float32),
                             pos_only=False)
        fk = kin.compute_fk(sol)
        if float((fk.p[:1] - pb).norm()) > 5e-3:
            continue
        dot = float((fk.q[0] * q_tgt[0]).sum().abs().clamp(max=1.0))
        if np.rad2deg(2 * np.arccos(min(1.0, dot))) > 3.0:
            continue
        q = sol[0, :6].clone()
        for j in range(6):
            while float(q[j]) > float(ql[j, 1]):
                q[j] -= two_pi
            while float(q[j]) < float(ql[j, 0]):
                q[j] += two_pi
        if bool((q < ql[:, 0]).any() or (q > ql[:, 1]).any()):
            continue
        d = float((q - q_now).abs().max())
        if best is None or d < best[0]:
            best = (d, q)
    return None if best is None else best[1]


def _rotate_object_batch(unwrapped, carrot, slots, args, dev, st, recs, alive, q_home_q):
    import math

    import torch
    from mani_skill.utils.geometry.rotation_conversions import (
        quaternion_multiply, quaternion_invert)

    a = args
    B = len(slots)
    chunk = float(np.deg2rad(a.rotate_chunk_deg))
    tol = float(np.deg2rad(a.rotate_tol_deg))
    tgt = np.array([float(s.get("target_yaw_deg", np.nan)) for s in slots])
    rem = np.zeros(B, dtype=np.float64)
    for i in range(B):
        if alive[i] and np.isfinite(tgt[i]):
            rem[i] = np.deg2rad(_wrap180_deg(tgt[i] - _yaw_deg_from_quat(
                carrot.pose.q[i].detach().cpu().numpy())))
    n_chunk = int(max(1, math.ceil(float(np.abs(rem).max(initial=0.0)) / chunk)))

    for _ in range(n_chunk):
        q_goals = [None] * B
        q_now = unwrapped.agent.robot.get_qpos().to(torch.float32)
        base_q_inv = unwrapped.agent.robot.pose.inv().q.to(torch.float32)
        for i in range(B):
            if not alive[i] or abs(rem[i]) <= tol:
                continue
            step = float(np.clip(rem[i], -chunk, chunk))
            p_obj = carrot.pose.p[i].to(torch.float32)
            p_tcp = unwrapped.agent.tcp.pose.p[i].to(torch.float32)
            off = p_obj[:2] - p_tcp[:2]
            c_, s_ = math.cos(step), math.sin(step)
            rot_off = torch.stack([c_ * off[0] - s_ * off[1], s_ * off[0] + c_ * off[1]])
            p_tgt = torch.cat([p_obj[:2] - rot_off, p_tcp[2:3]], dim=0)
            rz = torch.tensor([math.cos(step * 0.5), 0.0, 0.0, math.sin(step * 0.5)],
                              device=dev, dtype=torch.float32)
            q_tcp_w = unwrapped.agent.tcp.pose.q[i].to(torch.float32)
            q_tgt_base = quaternion_multiply(base_q_inv[i:i + 1],
                                             quaternion_multiply(rz.reshape(1, 4), q_tcp_w.reshape(1, 4)))
            q_goals[i] = _ik_solve_wrap(unwrapped, p_tgt, q_tgt_base, q_now[i, :6],
                                        extra_seeds=[q_home_q])
            if q_goals[i] is None:
                alive[i] = False
                slots[i]["fail"] = (f"旋转不可达（目标 yaw={tgt[i]:+.1f}°, "
                                    f"剩余 {np.rad2deg(rem[i]):+.1f}°）")
        if not any(q_goals[i] is not None for i in range(B) if alive[i]):
            break
        _drive_joint_batch(unwrapped, carrot, q_goals, 4, args, st, recs, alive,
                           dq_max=a.rotate_dq_max, dcart_max=a.rotate_dcart_max)
        for i in range(B):
            if not alive[i] or not np.isfinite(tgt[i]):
                continue
            rem[i] = np.deg2rad(_wrap180_deg(tgt[i] - _yaw_deg_from_quat(
                carrot.pose.q[i].detach().cpu().numpy())))

    for i in range(B):
        if alive[i] and np.isfinite(tgt[i]) and abs(rem[i]) > tol:
            alive[i] = False
            slots[i]["fail"] = f"旋转不可达（残差 {np.rad2deg(rem[i]):+.1f}° 未做完）"

    qb_all = quaternion_multiply(
        unwrapped.agent.robot.pose.inv().q.to(torch.float32),
        unwrapped.agent.tcp.pose.q.to(torch.float32))
    return alive, qb_all


def _attempt_round(unwrapped, carrot, slots, args, dev, cv2, st: RoundState, recs,
                   q_home_w):
    import torch
    from mani_skill.utils.geometry.rotation_conversions import quaternion_multiply

    B = len(slots)
    alive = [True] * B
    st_all = torch.stack([torch.as_tensor(s["state"], dtype=torch.float32)
                          for s in slots]).to(dev)
    unwrapped.set_state(st_all)
    _reset_ctrl_targets(unwrapped)
    p0 = carrot.pose.p.to(torch.float32).clone()
    st.obs224 = _to224(unwrapped.get_obs()["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8),
                       cv2)
    for i in range(B):
        recs[i].clear()
        slots[i]["fail"] = None

    for i in range(B):
        d0 = float((p0[i] - torch.as_tensor(slots[i]["snap_p"], device=dev,
                                            dtype=torch.float32)).norm())
        if d0 > 0.01:
            alive[i] = False
            slots[i]["fail"] = f"set_state 后物体漂移 {d0 * 1000:.1f}mm"

    base_xy = unwrapped.agent.robot.pose.p.to(torch.float32)[:, :2]
    yaw_b = torch.tensor([float(s["yaw_deg"]) for s in slots], device=dev, dtype=torch.float32)
    pitch_b = torch.tensor([float(s["pitch_deg"]) for s in slots], device=dev, dtype=torch.float32)
    ap, q_tgt_w = _grasp_geometry_b(p0, base_xy, q_home_w, yaw_b, pitch_b)
    qb_all = quaternion_multiply(unwrapped.agent.robot.pose.inv().q.to(torch.float32), q_tgt_w)
    gp = torch.cat([p0[:, :2], (p0[:, 2] + args.grasp_z_offset).unsqueeze(1)], dim=1)
    hover = gp - ap * args.hover_height
    lift = gp - ap * args.lift_height

    _drive_batch(unwrapped, carrot, hover, qb_all, args.hover_steps, True, 0, args, st, recs,
                 alive, step=args.hover_ee_step)
    _drive_batch(unwrapped, carrot, gp, qb_all, args.descend_steps, True, 1, args, st, recs, alive,
                 hold_rot=False)
    for _ in range(int(args.close_steps)):
        _drive_batch(unwrapped, carrot, gp, qb_all, 1, False, 2, args, st, recs, alive, force=True,
                     hold_rot=False)
    _drive_batch(unwrapped, carrot, lift, qb_all, args.lift_steps, False, 3, args, st, recs, alive,
                 hold_rot=False)

    dz = (carrot.pose.p[:, 2] - p0[:, 2]).detach().cpu().numpy()
    gap = (unwrapped.agent.tcp.pose.p.to(torch.float32) - carrot.pose.p.to(torch.float32))
    gapn = gap.norm(dim=1).detach().cpu().numpy()
    if os.environ.get("BC_DEBUG"):
        for i in range(B):
            print(f"[bc][dbg-grasp] slot{i} p0={np.round(p0[i].cpu().numpy(), 3)} "
                  f"dz={dz[i] * 100:.1f}cm obj_now="
                  f"{np.round(carrot.pose.p[i].cpu().numpy(), 3)} gap={gapn[i] * 100:.1f}cm",
                  flush=True)
    for i in range(B):
        if dz[i] <= args.grasp_lift_eps or gapn[i] > args.gripper_gap_tol:
            alive[i] = False
            slots[i]["fail"] = f"抓取失败 dz={dz[i]:+.4f} gap={gapn[i] * 100:.1f}cm"

    if not any(alive):
        return alive

    q_home_q = torch.as_tensor(np.asarray(unwrapped.initial_qpos), device=dev,
                               dtype=torch.float32).reshape(-1)[:6]
    ph_off = 0
    if str(getattr(args, "global_target", "")).strip():
        alive, qb_all = _rotate_object_batch(unwrapped, carrot, slots, args, dev, st, recs,
                                             alive, q_home_q)
        if not any(alive):
            return alive
        ph_off = 1


    tw_all = torch.stack([torch.as_tensor(s["target_xy"], device=dev,
                                          dtype=torch.float32).reshape(2) for s in slots])
    z_rest_t = torch.tensor([float(s["z_rest"]) for s in slots], device=dev, dtype=torch.float32)
    pA_all = torch.cat([tw_all, (z_rest_t + args.transport_height).unsqueeze(1)], dim=1)
    q_now_all = unwrapped.agent.robot.get_qpos().to(torch.float32)
    qA_all = [None] * B
    for i in range(B):
        if not alive[i]:
            continue
        ref_i = q_now_all[i, :6].clone()
        qA_all[i] = _ik_solve_wrap(unwrapped, pA_all[i], qb_all[i], ref_i,
                                   extra_seeds=[q_home_q])
        if qA_all[i] is None:
            alive[i] = False
            slots[i]["fail"] = "搬运目标 IK 无（限位内）可行解"
    if not any(alive):
        return alive
    _drive_joint_batch(unwrapped, carrot, qA_all, 4 + ph_off, args, st, recs, alive)

    gap = (unwrapped.agent.tcp.pose.p.to(torch.float32) - carrot.pose.p.to(torch.float32))
    gapn = gap.norm(dim=1).detach().cpu().numpy()
    tcp_now = unwrapped.agent.tcp.pose.p.to(torch.float32)
    if os.environ.get("BC_DEBUG"):
        for i in range(B):
            print(f"[bc][dbg] slot{i} alive={alive[i]} tcp={np.round(tcp_now[i].cpu().numpy(), 3)} "
                  f"obj={np.round(carrot.pose.p[i].to(torch.float32).cpu().numpy(), 3)} "
                  f"gap={gapn[i] * 100:.1f}cm", flush=True)
    for i in range(B):
        if not alive[i]:
            continue
        merr = float((tcp_now[i, :2] - tw_all[i]).norm())
        if gapn[i] > args.gripper_gap_tol or merr > args.move_tol:
            alive[i] = False
            slots[i]["fail"] = (f"搬运脱落 gap={gapn[i] * 100:.1f}cm" if gapn[i] > args.gripper_gap_tol
                                else f"搬运未到位 err={merr * 100:.1f}cm")
    if not any(alive):
        return alive

    obj_now = carrot.pose.p.to(torch.float32)
    z_rel_t = z_rest_t + args.release_clearance
    qB_all = [None] * B
    for i in range(B):
        if not alive[i]:
            continue
        z_rel_t[i] = float(slots[i]["z_rest"]) + float(tcp_now[i, 2] - obj_now[i, 2]) \
            + args.release_clearance
        p_rel = torch.tensor([float(tw_all[i, 0]), float(tw_all[i, 1]), float(z_rel_t[i])],
                             device=dev, dtype=torch.float32)
        qB_all[i] = _ik_solve_wrap(unwrapped, p_rel, qb_all[i], qA_all[i],
                                   extra_seeds=[q_home_q])
    _drive_joint_batch(unwrapped, carrot, qB_all, 5 + ph_off, args, st, recs, alive)
    p_open = torch.cat([tw_all, z_rel_t.unsqueeze(1)], dim=1)
    if any(alive[i] and qB_all[i] is None for i in range(B)):
        _drive_batch(unwrapped, carrot, p_open, qb_all, args.lower_steps, False, 5 + ph_off, args,
                     st, recs, alive, step=args.transport_ee_step)

    for _ in range(int(args.open_steps)):
        _drive_batch(unwrapped, carrot, p_open, qb_all, 1, True, 6 + ph_off, args, st, recs,
                     alive, force=True)
    p_ret = torch.cat([tw_all, (z_rel_t + args.retreat_height).unsqueeze(1)], dim=1)
    _drive_batch(unwrapped, carrot, p_ret, qb_all, args.retreat_steps, True, 7 + ph_off, args,
                 st, recs, alive)

    _snap_home_batch(unwrapped, args)
    _settle_batch(unwrapped, carrot, args)
    return alive


_WRITE_LOCK = threading.Lock()


def _post_snapshot_row(si, final_state, carrot_p, carrot_q, plate_p, plate_q, base_xy,
                       yaw_after, on_table, in_frame, img224, emb_end,
                       c_after=None, success=None):
    cp = np.asarray(carrot_p, dtype=np.float32).reshape(3)
    cq = np.asarray(carrot_q, dtype=np.float32).reshape(4)
    pp = np.asarray(plate_p, dtype=np.float32).reshape(3)
    pq = np.asarray(plate_q, dtype=np.float32).reshape(4)
    bx = np.asarray(base_xy, dtype=np.float32).reshape(2)
    row = dict(
        states=np.asarray(final_state, dtype=np.float32).reshape(1, -1),
        snapshot_id=np.asarray(f"demo_{int(si):05d}"),
        index=np.asarray([int(si)], dtype=np.int64),
        yaw_deg=np.asarray([float(yaw_after)], dtype=np.float32),
        carrot_x=np.asarray([cp[0]], dtype=np.float32),
        carrot_y=np.asarray([cp[1]], dtype=np.float32),
        plate_x=np.asarray([pp[0]], dtype=np.float32),
        plate_y=np.asarray([pp[1]], dtype=np.float32),
        carrot_to_base_dist=np.asarray([float(np.linalg.norm(cp[:2] - bx))], dtype=np.float32),
        carrot_to_plate_dist=np.asarray([float(np.linalg.norm(cp[:2] - pp[:2]))], dtype=np.float32),
        target_offset=np.asarray([0.0], dtype=np.float32),
        on_table=np.asarray([int(bool(on_table))], dtype=np.int64),
        in_frame=np.asarray([int(bool(in_frame))], dtype=np.int64),
        images=np.asarray(img224, dtype=np.uint8).reshape(1, 224, 224, 3),
        carrot_p=cp.reshape(1, 3),
        carrot_q=cq.reshape(1, 4),
        plate_p=pp.reshape(1, 3),
        plate_q=pq.reshape(1, 4),
        image_emb=np.asarray(emb_end, dtype=np.float32).reshape(1, -1),
    )
    if c_after is not None:
        row["c_after"] = np.asarray([float(c_after)], dtype=np.float32)
    if success is not None:
        row["success"] = np.asarray([int(bool(success))], dtype=np.int64)
    return row


def _write_post_snapshot(posts_dir, si, **kw):
    posts_dir = Path(posts_dir)
    posts_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(posts_dir / f"post_{int(si):05d}.npz", **_post_snapshot_row(si, **kw))


def _merge_post_snapshots(posts_dir, stats_src=None):
    posts_dir = Path(posts_dir)
    files = sorted(posts_dir.glob("post_*.npz"))
    if not files:
        return None
    acc = {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        for k in z.files:
            acc.setdefault(k, []).append(np.atleast_1d(z[k]))
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
    np.savez_compressed(posts_dir / "snapshots.npz", **out)
    n = int(out["states"].shape[0])
    np.savez(posts_dir / "grasp_filter.npz",
             graspable=np.ones(n, dtype=bool),
             first_ok_angle=np.zeros(n, dtype=np.int64),
             angles_yaw_rel=np.zeros((n, 2), dtype=np.float32),
             angles_pitch=np.zeros(n, dtype=np.float32))
    if stats_src is not None and Path(stats_src).exists():
        import yaml
        with open(stats_src) as f:
            st = yaml.safe_load(f)
        keep = {k: st.get(k) for k in
                ("env_id", "obj_set", "overlay_id", "episode_id", "instruction",
                 "source_obj_name", "target_obj_name") if st.get(k) is not None}
        keep["note"] = "搬运之后（post-transport）的快照；states 可直接 set_state 续跑"
        with open(posts_dir / "stats.yaml", "w") as f:
            yaml.safe_dump(keep, f, allow_unicode=True, sort_keys=False)
    print(f"[bc][posts] 合并 {len(files)} 条搬运后快照 ⇒ {posts_dir / 'snapshots.npz'}", flush=True)
    return posts_dir / "snapshots.npz"


def _write_t1_t2_summary(out_dir):
    out_dir = Path(out_dir)

    def _scan(stage):
        d = {}
        for f in sorted((out_dir / "demos" / stage).glob("demo_*.npz")):
            z = np.load(f, allow_pickle=True)
            si = int(z["snapshot_index"])
            d[si] = dict(c_after=float(z["c_after"]), success=bool(z["success"]))
        return d

    t1, t2 = _scan("t1"), _scan("t2")
    both = []
    for si in sorted(set(t1) & set(t2)):
        both.append({"snapshot_index": int(si),
                     "c_after_t1": t1[si]["c_after"], "c_after_t2": t2[si]["c_after"],
                     "delta_c": t2[si]["c_after"] - t1[si]["c_after"],
                     "success_t1": t1[si]["success"], "success_t2": t2[si]["success"]})
    out = {"n_t1": len(t1), "n_t2": len(t2), "n_both": len(both),
           "both": both, "t1_only": sorted(set(t1) - set(t2)),
           "t2_only": sorted(set(t2) - set(t1))}
    path = out_dir / "t1_t2_summary.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[bc][t1/t2] T1={len(t1)} 条，T2={len(t2)} 条，两者都有={len(both)} 条 ⇒ {path}",
          flush=True)
    if both:
        d = np.asarray([b["delta_c"] for b in both])
        print(f"[bc][t1/t2] C_after：T1 中位={np.median([b['c_after_t1'] for b in both]):.3f} "
              f"T2 中位={np.median([b['c_after_t2'] for b in both]):.3f} "
              f"Δ(T2-T1) 中位={np.median(d):+.3f}", flush=True)
    return out


def _emit_demo(out_npz, status_path, video_dir, args, rec, emb_seq, emb_end, img_end224, meta,
               posts_dir=None):
    kw = dict(rec)
    kw.update(meta)
    kw["image_emb"] = emb_seq
    kw["image_emb_end"] = emb_end
    if not args.save_step_images:
        kw["images"] = np.zeros((0, 224, 224, 3), dtype=np.uint8)
    tmp = str(out_npz) + ".part"
    with open(tmp, "wb") as fh:
        if args.demo_compress:
            np.savez_compressed(fh, **kw)
        else:
            np.savez(fh, **kw)
    os.replace(tmp, out_npz)
    if posts_dir is not None and np.size(meta.get("final_state", [])) > 0:
        _write_post_snapshot(
            posts_dir, meta["snapshot_index"],
            final_state=meta["final_state"],
            carrot_p=meta["final_carrot_p"], carrot_q=meta["final_carrot_q"],
            plate_p=meta["final_plate_p"], plate_q=meta["final_plate_q"],
            base_xy=meta["base_xy"], yaw_after=meta["yaw_after"],
            on_table=meta["on_table_after"], in_frame=meta["in_frame_after"],
            img224=img_end224[0], emb_end=emb_end,
            c_after=meta.get("c_after"), success=meta.get("success"))
    if meta["success"]:
        with _WRITE_LOCK, open(status_path, "a") as f:
            f.write(json.dumps({
                "snapshot_index": int(meta["snapshot_index"]), "status": "ok",
                "c_before": float(meta["c_before"]), "c_target": float(meta["c_target"]),
                "c_after": float(meta["c_after"]), "candidate_rank": int(meta["candidate_rank"]),
                "c_threshold": float(meta["c_threshold"]), "move_dist": float(meta["move_dist"]),
            }) + "\n")
    if video_dir is not None and args.save_video:
        from mani_skill.utils.visualization.misc import images_to_video
        fr = [f for f in rec["images"]] + [img_end224[0]]
        images_to_video(fr, str(video_dir), f"demo_{int(meta['snapshot_index']):05d}",
                        fps=int(args.video_fps), verbose=False)


def _write_stats(out_dir, args, rel_carrot, eid, S, pool_n, n_proc, n_ok, n_bad,
                 grid_nx, grid_ny, G, angles, dt_s):
    try:
        import yaml
        with open(out_dir / "stats.yaml", "w") as f:
            yaml.safe_dump({
                "carrot_idx": int(rel_carrot), "episode_id": int(eid),
                "num_snapshots": int(S), "pool_size": int(pool_n),
                "num_processed_this_run": int(n_proc),
                "num_ok": int(n_ok), "num_infeasible": int(n_bad),
                "target_c": args.target_c, "success_c": args.success_c, "tau": args.tau,
                "grid": {"nx": grid_nx, "ny": grid_ny, "num": int(G),
                         "step": float(args.grid_step), "margin": float(args.grid_margin),
                         "x": [args.x_min, args.x_max], "y": [args.y_min, args.y_max]},
                "target_c_floor": args.target_c_floor, "target_c_step": args.target_c_step,
                "min_carrot_plate_dist": args.min_carrot_plate_dist,
                "max_candidates": args.max_candidates,
                "max_angle_tries": args.max_angle_tries,
                "batch_slots": int(args.batch_slots),
                "transport_height": args.transport_height,
                "grasp_angles": [[a[0], a[1]] for a in angles],
                "action_dim": 7,
                "image_emb_dim": 2176,
                "elapsed_min": round(dt_s / 60, 2),
            }, f, allow_unicode=True, sort_keys=False)
    except Exception as e:
        print(f"[bc] stats.yaml 写入失败（忽略）：{e}", flush=True)


# ======================================================================================
# ======================================================================================
class _SnapJob:
    __slots__ = ("si", "c_before", "snap_rel", "plate_rel", "grid_c", "grid_xy", "dist",
                 "levels", "cand", "cand_thr", "cj", "cur_gi", "cur_thr", "ang_queue",
                 "bad_ang", "best_c", "best_saved", "ok", "tried", "reasons", "n_att",
                 "t0", "dt_grid", "n_grid_ge_target", "grid_fif", "target_yaw_deg",
                 "target_slot", "stage")

    def __init__(self, si, c_before, snap_rel, plate_rel, grid_c, grid_xy, dist, levels,
                 cand, cand_thr, dt_grid, n_grid_ge_target, grid_fif):
        self.si = int(si)
        self.c_before = float(c_before)
        self.snap_rel = snap_rel
        self.plate_rel = plate_rel
        self.grid_c = grid_c
        self.grid_xy = grid_xy
        self.dist = dist
        self.levels = levels
        self.cand = cand
        self.cand_thr = cand_thr
        self.cj = 0
        self.cur_gi = -1
        self.cur_thr = float("nan")
        self.ang_queue = None
        self.bad_ang = set()
        self.best_c = -1.0
        self.best_saved = False
        self.ok = False
        self.tried, self.reasons = [], []
        self.n_att = 0
        self.t0 = time.time()
        self.dt_grid = dt_grid
        self.n_grid_ge_target = n_grid_ge_target
        self.grid_fif = grid_fif
        self.target_yaw_deg = float("nan")
        self.target_slot = 0
        self.stage = "t1"


class BatchBuilder:
    def __init__(self, args, dev, cv2, unwrapped, carrot, base_np, instruction,
                 policy, base_vla, scorer, text_vec1,
                 states, carrot_p, carrot_q, carrot_xy, carrot_yy, plate_xy, yaw0, c_before,
                 grid_rel, grid_nx, grid_ny, grid_env,
                 yaw_rel_all, pitch_all, first_ok,
                 rel_carrot, eid, demo_dir, status_path, infeasible_path, video_dir,
                 q_home_w, stage="t1", target_pick=0):
        self.args = args
        self.dev = dev
        self.cv2 = cv2
        self.unwrapped = unwrapped
        self.carrot = carrot
        self.base_np = base_np
        self.instruction = instruction
        self.policy = policy
        self.base_vla = base_vla
        self.scorer = scorer
        self.text_vec1 = text_vec1
        self.states = states
        self.carrot_p = carrot_p
        self.carrot_q = carrot_q
        self.carrot_xy = carrot_xy
        self.carrot_yy = carrot_yy
        self.plate_xy = plate_xy
        self.yaw0 = yaw0
        self.c_before = c_before
        self.grid_rel = grid_rel
        self.grid_nx = grid_nx
        self.grid_ny = grid_ny
        self.grid_env = grid_env          # (unwrapped_g, carrot_g, base_xy_g, n_g)
        self.yaw_rel_all = np.asarray(yaw_rel_all, dtype=np.float32)
        self.pitch_all = np.asarray(pitch_all, dtype=np.float32)
        self.first_ok = first_ok
        self.rel_carrot = int(rel_carrot)
        self.eid = int(eid)
        self.stage = str(stage)
        self.target_pick = int(target_pick)
        self.out_dir = demo_dir.parent.parent      # <out>/demos/<stage> → <out>
        self.demo_dir = demo_dir
        self.posts_dir = self.out_dir / "posts" / self.stage
        self.status_path = status_path
        self.infeasible_path = infeasible_path
        self.video_dir = video_dir
        self.q_home_w = q_home_w
        self.H = 0
        self.W = 0
        self._writer = None
        self.n_fin = 0
        self.n_ok_jobs = 0
        self.n_bad_jobs = 0
        self.n_att = 0
        self.c_after_log = []
        self.recent_jobs = []
        self.t_start = time.time()
        self._round = 0

    def _grid_eval(self, si):
        import torch
        from mani_skill.utils.structs.pose import Pose

        from train_recover import gpu_sync

        a = self.args
        unwrapped_g, carrot_g, base_xy_g, n_g = self.grid_env
        grid_rel = self.grid_rel
        G = grid_rel.shape[0]
        grid_c = np.full(G, np.nan)
        grid_xy = np.full((G, 2), np.nan)
        grid_z = np.full(G, np.nan)
        grid_fif = np.zeros(G, dtype=bool)
        t0 = time.time()
        for s in range(0, G, n_g):
            idx = np.arange(s, min(s + n_g, G))
            m = idx.size
            pad = _pad_index(idx, n_g)
            stt = torch.as_tensor(np.repeat(self.states[si][None], n_g, 0), dtype=torch.float32,
                                  device=self.dev)
            unwrapped_g.set_state(stt)
            p = carrot_g.pose.p.to(torch.float32).clone()
            p[:, 0] = base_xy_g[0, 0] + torch.as_tensor(grid_rel[pad, 0], dtype=torch.float32,
                                                        device=self.dev)
            p[:, 1] = base_xy_g[0, 1] + torch.as_tensor(grid_rel[pad, 1], dtype=torch.float32,
                                                        device=self.dev)
            p[:, 2] = float(self.carrot_p[si][2])
            q = torch.as_tensor(self.carrot_q[si][None].repeat(n_g, 0), dtype=torch.float32,
                                device=self.dev)
            carrot_g.set_pose(Pose.create_from_pq(p=p, q=q))
            gpu_sync(unwrapped_g)
            _settle_object(unwrapped_g, carrot_g, a.grid_settle_iter, a.grid_settle_chunk,
                           a.grid_lin_eps, a.grid_ang_eps)

            p_set = carrot_g.pose.p.to(torch.float32)
            xy_set = (p_set[:, :2] - base_xy_g).detach().cpu().numpy().astype(np.float64)
            z_set = p_set[:, 2].detach().cpu().numpy().astype(np.float64)
            obs = unwrapped_g.get_obs()
            cam = obs["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
            seg = obs["sensor_data"]["3rd_view_camera"]["segmentation"][..., 0]
            if self.H == 0:
                self.H, self.W = int(seg.shape[1]), int(seg.shape[2])
            cur = _to224(cam, self.cv2)[:m]
            carrot_id = carrot_g.per_scene_id.to(seg.dtype)
            drift_bad = np.zeros(G, dtype=bool)
            for j in range(m):
                i = int(idx[j])
                grid_xy[i] = xy_set[j]
                grid_z[i] = z_set[j]
                drift = float(np.linalg.norm(xy_set[j] - grid_rel[i]))
                grid_fif[i] = bool(_seg_in_frame(seg[j], carrot_id[j], 8, self.H, self.W)[1])
                if drift > a.max_grid_drift:
                    grid_fif[i] = False
                    drift_bad[i] = True
            emb = _encode_images(self.policy, self.base_vla, cur, self.instruction,
                                 a.infer_batch, self.dev)
            gc = _score(self.scorer, np.repeat(self.text_vec1, m, axis=0), emb, self.dev)
            gc[drift_bad[idx]] = np.nan
            grid_c[idx] = gc
        return grid_c, grid_xy, grid_z, grid_fif, time.time() - t0

    def _open_job(self, si):
        a = self.args
        base = self.base_np
        gt = str(getattr(a, "global_target", "")).strip()
        if gt:
            tgts = _parse_targets(gt)
            assert tgts, "--global_target 需要 'x_rel,y_rel,yaw_deg' 或 'x1,y1,yaw1;x2,y2,yaw2'"
            snap_rel = np.array([self.carrot_xy[si] - base[0], self.carrot_yy[si] - base[1]])
            plate_rel = self.plate_xy[si] - base
            if self.stage == "t2":
                k = 1 if len(tgts) > 1 else 0
            else:
                k = 0
            tsel = tgts[k]
            gxy = np.array([[float(tsel[0]), float(tsel[1])]], dtype=np.float64)
            gdist = np.linalg.norm(gxy - snap_rel[None, :], axis=1)
            job = _SnapJob(si, self.c_before_of(si), snap_rel, plate_rel,
                           np.array([np.nan]), gxy, gdist, [float("nan")],
                           np.array([0], dtype=np.int64), np.array([np.nan]), 0.0, 0,
                           np.array([True]))
            job.target_yaw_deg = float(tsel[2])
            job.target_slot = int(k)
            job.stage = self.stage
            return job
        grid_c, grid_xy, _grid_z, grid_fif, dt_grid = self._grid_eval(si)
        snap_rel = np.array([self.carrot_xy[si] - base[0], self.carrot_yy[si] - base[1]])
        plate_rel = self.plate_xy[si] - base
        dist = np.linalg.norm(grid_xy - snap_rel[None, :], axis=1)
        finite = np.isfinite(grid_c)
        levels = [float(t) for t in _thresholds(a)]
        if finite.any() and not np.any(finite & (grid_c >= levels[-1])):
            levels.append(float(np.nanmax(grid_c)))
        p_d = np.linalg.norm(grid_xy - plate_rel[None, :], axis=1)
        cand_idx, cand_thr = [], []
        picked = set()
        for thr in levels:
            sel = finite & (grid_c >= thr - 1e-9)
            if float(a.min_carrot_plate_dist) > 0:
                sel &= p_d >= float(a.min_carrot_plate_dist)
            ids = [int(i) for i in np.nonzero(sel)[0] if int(i) not in picked]
            ids.sort(key=lambda i: float(dist[i]))
            ids = ids[: int(a.max_candidates)]
            picked.update(ids)
            cand_idx.extend(ids)
            cand_thr.extend([thr] * len(ids))
        cand = np.asarray(cand_idx, dtype=np.int64)
        n_best = int(np.nansum(finite & (grid_c >= a.target_c)))
        job = _SnapJob(si, self.c_before_of(si), snap_rel, plate_rel, grid_c, grid_xy, dist,
                       levels, cand, np.asarray(cand_thr, dtype=np.float64), dt_grid, n_best,
                       grid_fif)
        job.stage = self.stage
        if cand.size == 0:
            job.reasons.append(f"no_candidate(网格 C 全为 NaN：物体在所有格点都漂走，"
                               f"C≥{a.target_c} 共 {n_best} 格)")
            self._finish_job(job)
            return None
        return job

    def c_before_of(self, si):
        return float(self.c_before[si])

    def _angle_order(self, si):
        return [0, 1]

    def _ik_precheck(self, job, gi, ai):
        import torch
        from mani_skill.utils.geometry.rotation_conversions import quaternion_multiply

        a = self.args
        si = job.si
        rel = job.grid_xy[gi]
        tx, ty = float(rel[0] + self.base_np[0]), float(rel[1] + self.base_np[1])
        snap_p = self.carrot_p[si]
        _snap_w = torch.tensor([[self.base_np[0] + job.snap_rel[0],
                                 self.base_np[1] + job.snap_rel[1], float(snap_p[2])]],
                               device=self.dev, dtype=torch.float32)
        base_xy = torch.as_tensor(self.base_np[None], device=self.dev, dtype=torch.float32)
        _ap0, _qt_w = _grasp_geometry(_snap_w, base_xy, self.q_home_w,
                                      self.yaw_rel_all[si, ai], self.pitch_all[si])
        _qb0 = quaternion_multiply(self.unwrapped.agent.robot.pose.inv().q.to(torch.float32), _qt_w)
        z_ck = float(snap_p[2])
        return bool(_ik_ok(self.unwrapped, [tx, ty, z_ck + a.transport_height], _qb0)
                    and _ik_ok(self.unwrapped, [tx, ty, z_ck + a.release_clearance], _qb0))

    def _next_attempt(self, job):
        while True:
            if job.ang_queue is None:
                if job.cj >= job.cand.size:
                    return None
                gi = int(job.cand[job.cj])
                thr = float(job.cand_thr[job.cj])
                job.cj += 1
                if job.best_c >= 0 and np.isfinite(job.grid_c[gi]) \
                        and float(job.grid_c[gi]) <= job.best_c:
                    job.reasons.append(f"cand{gi}: 静态 C={job.grid_c[gi]:.3f} ≤ "
                                       f"当前最佳 {job.best_c:.3f}，跳过")
                    continue
                ang = [x for x in self._angle_order(job.si) if x not in job.bad_ang]
                if len(ang) == 0:
                    job.reasons.append(f"cand{gi}: 无剩余可试角度（已判死 {len(job.bad_ang)} 个）")
                    return None
                if not self._ik_precheck(job, gi, ang[0]):
                    job.reasons.append(f"cand{gi}: 目标点 IK 不可达（搬运/下放）")
                    continue
                job.cur_gi, job.cur_thr, job.ang_queue = gi, thr, ang
            if not job.ang_queue:
                job.ang_queue = None
                continue
            return job.cur_gi, job.ang_queue.pop(0)

    def _prepare(self, job, gi, ai):
        return dict(job=job, si=job.si, gi=int(gi), ai=int(ai), rank=int(job.cj - 1),
                    thr=float(job.cur_thr), fail=None,
                    state=self.states[job.si], snap_p=self.carrot_p[job.si],
                    yaw_deg=float(self.yaw_rel_all[job.si, ai]), pitch_deg=float(self.pitch_all[job.si]),
                    target_xy=(job.grid_xy[gi] + self.base_np).astype(np.float32),
                    target_yaw_deg=float(job.target_yaw_deg),
                    z_rest=float(self.carrot_p[job.si][2]))

    def _save(self, att, rec, img_end1, emb_end1, c_after, final_ok, out_tab, fif_after,
              pdrift, fin_p, fin_q, recd=None, emb_seq=None,
              final_state=None, plate_p=None, plate_q=None):
        a = self.args
        job = att["job"]
        si, gi, ai = att["si"], att["gi"], att["ai"]
        if recd is None:
            recd = rec.stack()
        T = recd["actions"].shape[0]
        if emb_seq is None:
            emb_seq = _encode_images(self.policy, self.base_vla, recd["images"], self.instruction,
                                     a.infer_batch, self.dev)
        if a.save_key_images:
            ph = recd["phase"]
            idx_lift = int(np.nonzero(ph == 3)[0][0]) if np.any(ph == 3) else T - 1
            idx_open = int(ph.max()) - 1
            idx_place = int(np.nonzero(ph == idx_open)[0][0]) if np.any(ph == idx_open) else T - 1
            key = np.asarray([recd["images"][0], recd["images"][idx_lift],
                              recd["images"][idx_place], img_end1[0]], dtype=np.uint8)
        else:
            key = np.zeros((0, 224, 224, 3), dtype=np.uint8)
        target_rel = job.grid_xy[gi]
        meta = dict(
            snapshot_index=np.int64(si), carrot_idx=np.int64(self.rel_carrot),
            episode_id=np.int64(self.eid),
            c_before=np.float32(job.c_before), c_target=np.float32(job.grid_c[gi]),
            candidate_rank=np.int64(int(att["rank"])),
            c_after=np.float32(c_after), success_c=np.float32(a.success_c),
            target_c=np.float32(a.target_c), c_threshold=np.float32(att["thr"]),
            tau=np.float32(a.tau),
            snap_xy_rel=job.snap_rel.astype(np.float32),
            target_xy_rel=target_rel.astype(np.float32),
            target_xy_world=(target_rel + self.base_np).astype(np.float32),
            target_yaw_deg=np.float32(job.target_yaw_deg),
            target_slot=np.int64(int(getattr(job, "target_slot", 0))),
            stage=np.asarray(self.stage),
            move_dist=np.float32(job.dist[gi]),
            plate_xy_rel=job.plate_rel.astype(np.float32),
            grasp_yaw_rel=np.float32(att["yaw_deg"]), grasp_pitch=np.float32(att["pitch_deg"]),
            grasp_angle_index=np.int64(ai), first_ok_angle=np.int64(int(self.first_ok[si])),
            snapshot_state=self.states[si].astype(np.float32),
            instruction=np.asarray(self.instruction),
            base_xy=self.base_np.astype(np.float32),
            snap_carrot_p=self.carrot_p[si].astype(np.float32),
            snap_carrot_q=self.carrot_q[si].astype(np.float32),
            final_carrot_p=fin_p.astype(np.float32),
            final_carrot_q=fin_q.astype(np.float32),
            transport_dq_max=np.float32(a.transport_dq_max),
            transport_dcart_max=np.float32(a.transport_dcart_max),
            yaw_before=np.float32(self.yaw0[si]),
            yaw_after=np.float32(_yaw_deg_from_quat(fin_q)),
            final_carrot_xy_rel=(fin_p[:2] - self.base_np).astype(np.float32),
            final_carrot_z=np.float32(fin_p[2]),
            place_drift=np.float32(pdrift),
            on_table_after=np.bool_(out_tab), in_frame_after=np.bool_(fif_after),
            grid_xy_rel=job.grid_xy.astype(np.float32),
            grid_c=job.grid_c.astype(np.float32),
            grid_nx=np.int64(self.grid_nx), grid_ny=np.int64(self.grid_ny),
            grid_in_frame=job.grid_fif,
            settle_a=np.float32(a.settle_a),
            demo_status=np.asarray("ok" if final_ok else "ok_best"),
            success=np.bool_(final_ok),
            final_state=(np.asarray(final_state, dtype=np.float32) if final_state is not None
                         else np.zeros(0, dtype=np.float32)),
            final_plate_p=(np.asarray(plate_p, dtype=np.float32).reshape(3) if plate_p is not None
                           else np.zeros(3, dtype=np.float32)),
            final_plate_q=(np.asarray(plate_q, dtype=np.float32).reshape(4) if plate_q is not None
                           else np.zeros(4, dtype=np.float32)),
        )
        out_npz = self.demo_dir / f"demo_{si:05d}.npz"
        if self._writer is not None:
            fut = self._writer.submit(_emit_demo, out_npz, self.status_path, self.video_dir, a,
                                      recd, emb_seq, emb_end1, img_end1, meta,
                                      posts_dir=self.posts_dir)

            def _log_err(f, _si=si):
                e = f.exception()
                if e is not None:
                    print(f"[bc] 落盘失败 snap={_si}: {e!r}", flush=True)

            fut.add_done_callback(_log_err)
        else:
            _emit_demo(out_npz, self.status_path, self.video_dir, a, recd, emb_seq, emb_end1,
                       img_end1, meta, posts_dir=self.posts_dir)
        return T

    def _finish_job(self, job):
        si = job.si
        dt_job = time.time() - job.t0
        self.recent_jobs.append(dt_job)
        self.n_fin += 1
        avg = (time.time() - self.t_start) / max(1, self.n_fin)
        avg_r = float(np.mean(self.recent_jobs[-20:]))
        left = max(0, self._n_todo - self.n_fin)
        eta = f"单条={dt_job:.1f}s 平均={avg:.1f}s/条 近20条={avg_r:.1f}s/条 " \
              f"预计剩余={left * avg_r / 3600:.1f}h"
        if job.ok:
            self.n_ok_jobs += 1
            print(f"[bc] {self.n_fin}/{self._n_todo} snap={si:5d} C_before={job.c_before:.3f} "
                  f"候选={job.cand.size} 尝试={job.n_att} → 成功 "
                  f"grid={job.dt_grid:.1f}s {eta}", flush=True)
        elif job.best_saved:
            self.n_ok_jobs += 1
            self.c_after_log.append(job.best_c)
            with _WRITE_LOCK, open(self.status_path, "a") as f:
                f.write(json.dumps({"snapshot_index": int(si), "status": "ok_best",
                                    "c_after": job.best_c}) + "\n")
            print(f"[bc] {self.n_fin}/{self._n_todo} snap={si:5d} C_before={job.c_before:.3f} "
                  f"候选={job.cand.size} 尝试={job.n_att} ⇒ 构建完成"
                  f"（C_after={job.best_c:.3f} < {self.args.success_c}，终点固定 ⇒ 保留为演示）"
                  f" grid={job.dt_grid:.1f}s {eta}",
                  flush=True)
        else:
            self.n_bad_jobs += 1
            with open(self.infeasible_path, "a") as f:
                f.write(json.dumps({
                    "snapshot_index": int(si), "carrot_idx": self.rel_carrot,
                    "episode_id": self.eid, "c_before": job.c_before,
                    "snap_xy_rel": job.snap_rel.tolist(),
                    "plate_xy_rel": job.plate_rel.tolist(),
                    "n_grid_c_ge_target": job.n_grid_ge_target,
                    "n_candidates": int(job.cand.size), "c_levels": job.levels,
                    "reasons": job.reasons,
                }) + "\n")
            with _WRITE_LOCK, open(self.status_path, "a") as f:
                f.write(json.dumps({"snapshot_index": int(si), "status": "infeasible"}) + "\n")
            print(f"[bc] {self.n_fin}/{self._n_todo} snap={si:5d} C_before={job.c_before:.3f} "
                  f"候选={job.cand.size} 尝试={job.n_att} ⇒ 全部档位尝试失败："
                  f"{job.reasons[-2:]} grid={job.dt_grid:.1f}s {eta}", flush=True)

    def run(self, todo):
        import torch
        from concurrent.futures import ThreadPoolExecutor

        a = self.args
        B = max(1, int(a.batch_slots))
        n_slot = int(self.unwrapped.num_envs)
        assert B <= n_slot, f"batch_slots={B} > demo env num_envs={n_slot}"
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bc-writer")
        self._n_todo = len(todo)
        slots = [None] * n_slot
        recs = [SlotRec() for _ in range(n_slot)]
        st = RoundState(None, self.cv2)
        queue = deque()
        state = {"ti": 0}

        def _fill():
            for i in range(n_slot):
                if slots[i] is not None:
                    continue
                while True:
                    if queue:
                        job, gi, ai = queue.popleft()
                        slots[i] = self._prepare(job, gi, ai)
                        break
                    if state["ti"] >= len(todo):
                        break
                    si = int(todo[state["ti"]])
                    state["ti"] += 1
                    job = self._open_job(si)
                    if job is None:
                        continue
                    nxt = self._next_attempt(job)
                    if nxt is None:
                        self._finish_job(job)
                        continue
                    slots[i] = self._prepare(job, nxt[0], nxt[1])
                    break

        while True:
            _fill()
            m = 0
            while m < n_slot and slots[m] is not None:
                m += 1
            if m == 0:
                break
            atts = slots[:m]
            for i in range(m, n_slot):
                assert slots[i] is None
            if m < n_slot:
                atts = atts + [dict(atts[-1]) for _ in range(n_slot - m)]
            _t_round = time.time()
            _attempt_round(self.unwrapped, self.carrot, atts, a, self.dev, self.cv2,
                           st, recs, self.q_home_w)
            self.n_att += m
            self._round += 1
            print(f"[bc][round {self._round}] 本轮 m={m}/{n_slot} 耗时={time.time() - _t_round:.1f}s "
                  f"尝试累计={self.n_att} 墙钟={(time.time() - self.t_start) / 60:.1f}min", flush=True)

            obs_end = self.unwrapped.get_obs()
            cam = obs_end["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)[:m]
            seg = obs_end["sensor_data"]["3rd_view_camera"]["segmentation"][..., 0]
            img_end224 = _to224(cam, self.cv2)
            emb_end = _encode_images(self.policy, self.base_vla, img_end224, self.instruction,
                                     a.infer_batch, self.dev)
            c_after_all = _score(self.scorer, np.repeat(self.text_vec1, m, axis=0), emb_end,
                                 self.dev)
            print(f"[bc][round {self._round}] 含结束态评分总耗时="
                  f"{time.time() - _t_round:.1f}s", flush=True)
            fin_p_all = self.carrot.pose.p.to(torch.float32).detach().cpu().numpy()
            fin_q_all = self.carrot.pose.q.to(torch.float32).detach().cpu().numpy()
            try:
                st_end_all = self.unwrapped.get_state().to(torch.float32).detach().cpu().numpy()
                _pl = self.unwrapped.objs_plate[self.unwrapped.target_obj_name]
                pl_p_all = _pl.pose.p.to(torch.float32).detach().cpu().numpy()
                pl_q_all = _pl.pose.q.to(torch.float32).detach().cpu().numpy()
            except Exception as _e:
                print(f"[bc] 搬运后状态采集失败: {_e!r}", flush=True)
                st_end_all = None
            cid_t = self.carrot.per_scene_id

            save_idx, recd_pre, emb_pre = [], {}, {}
            for i in range(m):
                att_i = atts[i]
                if att_i["fail"] is not None:
                    continue
                c_i = float(c_after_all[i])
                fin_p_i = fin_p_all[i].astype(np.float64)
                out_tab_i = bool(fin_p_i[2] > (att_i["z_rest"] - a.on_table_tol))
                if not out_tab_i:
                    continue
                if self.H == 0:
                    self.H, self.W = int(seg.shape[1]), int(seg.shape[2])
                fif_i = bool(_seg_in_frame(seg[i], cid_t[i], 8, self.H, self.W)[1])
                if not fif_i:
                    continue
                final_ok_i = bool(c_i >= a.success_c and out_tab_i and fif_i)
                if not final_ok_i and c_i <= att_i["job"].best_c:
                    continue
                save_idx.append(i)
            if save_idx:
                for i in save_idx:
                    recd_pre[i] = recs[i].stack()
                _t_enc = time.time()
                imgs_cat = np.concatenate([recd_pre[i]["images"] for i in save_idx], axis=0)
                emb_cat = _encode_images(self.policy, self.base_vla, imgs_cat, self.instruction,
                                         a.infer_batch, self.dev)
                off = 0
                for i in save_idx:
                    T_i = int(recd_pre[i]["actions"].shape[0])
                    emb_pre[i] = emb_cat[off:off + T_i]
                    off += T_i
                print(f"[bc][round {self._round}] 批量编码 {len(save_idx)} 条 × {off} 帧 "
                      f"耗时={time.time() - _t_enc:.1f}s", flush=True)
                del imgs_cat, emb_cat

            for i in range(m):
                att = atts[i]
                job = att["job"]
                job.n_att += 1
                fail = att["fail"]
                si, gi, ai = att["si"], att["gi"], att["ai"]
                if fail is not None:
                    job.tried.append(f"cand{gi}/ang{ai}: {fail}")
                    job.reasons.append(job.tried[-1])
                    if fail.startswith(("抓取失败", "旋转不可达", "搬运目标 IK",
                                        "搬运脱落", "搬运未到位")):
                        job.bad_ang.add(ai)
                    else:
                        job.ang_queue = None
                    nxt = self._next_attempt(job)
                    if nxt is None:
                        self._finish_job(job)
                    else:
                        queue.append((job, nxt[0], nxt[1]))
                    slots[i] = None
                    continue

                fin_p = fin_p_all[i].astype(np.float64)
                fin_q = fin_q_all[i].astype(np.float64)
                fin_rel = fin_p[:2] - self.base_np
                out_tab = bool(fin_p[2] > (att["z_rest"] - a.on_table_tol))
                if self.H == 0:
                    self.H, self.W = int(seg.shape[1]), int(seg.shape[2])
                fif_after = bool(_seg_in_frame(seg[i], cid_t[i], 8, self.H, self.W)[1])
                pdrift = float(np.linalg.norm(fin_rel - job.grid_xy[gi]))
                c_after = float(c_after_all[i])
                final_ok = bool(c_after >= a.success_c and out_tab and fif_after)
                if os.environ.get("BC_DEBUG"):
                    print(f"[bc][dbg-end] slot{i} fail={fail} c_after={c_after:.3f} "
                          f"out_tab={out_tab} fif={fif_after} "
                          f"drift={pdrift * 100:.1f}cm fin_p={fin_p.round(4)}", flush=True)

                if not (out_tab and fif_after):
                    job.tried.append(f"cand{gi}/ang{ai}: C_after={c_after:.3f}"
                                     + ("" if out_tab else " 掉下桌")
                                     + ("" if fif_after else " 出画")
                                     + f" place_drift={pdrift * 100:.1f}cm")
                    job.reasons.append(job.tried[-1])
                    job.ang_queue = None
                    nxt = self._next_attempt(job)
                elif not final_ok and c_after <= job.best_c:
                    job.tried.append(f"cand{gi}/ang{ai}: C_after={c_after:.3f}"
                                     f"（未超过当前最佳 {job.best_c:.3f}）")
                    job.reasons.append(job.tried[-1])
                    job.ang_queue = None
                    nxt = self._next_attempt(job)
                else:
                    self._save(att, recs[i], img_end224[i:i + 1], emb_end[i],
                               c_after, final_ok, out_tab, fif_after, pdrift, fin_p, fin_q,
                               recd=recd_pre.get(i), emb_seq=emb_pre.get(i),
                               final_state=(st_end_all[i] if st_end_all is not None else None),
                               plate_p=(pl_p_all[i] if st_end_all is not None else None),
                               plate_q=(pl_q_all[i] if st_end_all is not None else None))
                    if final_ok:
                        job.ok = True
                        self.c_after_log.append(c_after)
                        print(f"[bc] snap={si:5d} 目标#{att['rank']}(档={att['thr']:.2f},"
                              f"d={job.dist[gi] * 100:.1f}cm,C={job.grid_c[gi]:.3f}) → 成功 "
                              f"C_after={c_after:.3f} T={len(recs[i].act)} "
                              f"yaw={att['yaw_deg']:+.1f}° drift={pdrift * 100:.1f}cm", flush=True)
                        self._finish_job(job)
                        nxt = None
                    else:
                        d_pl = float(np.linalg.norm(fin_rel - job.plate_rel))
                        job.best_c = c_after
                        job.best_saved = True
                        if str(a.global_target).strip():
                            print(f"[bc] snap={si:5d} 目标#{att['rank']} ⇒ "
                                  f"C_after={c_after:.3f} < {a.success_c}，终点固定 ⇒ "
                                  f"保留为演示并结束该快照"
                                  f"（物体-盘子中心距 {d_pl * 100:.1f}cm，"
                                  f"{'重叠/贴边' if d_pl < float(a.search_min_obj_plate_dist) else '未重叠'}）",
                                  flush=True)
                            self._finish_job(job)
                            nxt = None
                        elif d_pl < float(a.search_min_obj_plate_dist):
                            print(f"[bc] snap={si:5d} 目标#{att['rank']} ⇒ "
                                  f"C_after={c_after:.3f} < {a.success_c}，但物体与盘子重叠"
                                  f"（中心距 {d_pl * 100:.1f}cm）⇒ 直接保留，不再找", flush=True)
                            self._finish_job(job)
                            nxt = None
                        else:
                            print(f"[bc] snap={si:5d} 目标#{att['rank']}(档={att['thr']:.2f},"
                                  f"d={job.dist[gi] * 100:.1f}cm,C={job.grid_c[gi]:.3f}) ⇒ "
                                  f"C_after={c_after:.3f} < {a.success_c}，暂存为最佳（继续找更好的）",
                                  flush=True)
                            job.ang_queue = None
                            nxt = self._next_attempt(job)
                slots[i] = None
                if nxt is not None:
                    queue.append((job,) + nxt)

        dt = time.time() - self.t_start
        if self._writer is not None:
            self._writer.shutdown(wait=True)
            self._writer = None
        self.elapsed_min = dt / 60
        return self.n_ok_jobs, self.n_bad_jobs, dt


# ======================================================================================
# ======================================================================================
def _close_envs(*envs) -> None:
    import gc

    import torch

    for e in envs:
        if e is None:
            continue
        try:
            e.close()
        except Exception:
            pass
    gc.collect()
    torch.cuda.empty_cache()


def main():
    args = tyro.cli(Args)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import cv2
    import torch
    from mani_skill.utils.structs.pose import Pose

    import simpler_env
    from simpler_env.env.simpler_wrapper import SimlerWrapper
    from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy
    from dcap_step1 import _compute_text_features, _resolve_base_vla
    from mani_skill.utils.visualization.misc import images_to_video
    from probe_grasp_scan import gpu_sync_settle
    from train_recover import CapabilityScorer, gpu_sync, snap_home

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    yaws = _parse_floats(args.grasp_yaws_deg)
    pitches = _parse_floats(args.grasp_approach_pitch_deg)
    gt_mode = args.global_target

    _grid_pre, _, _ = _build_grid(args)
    n_slot = max(1, int(args.batch_slots))
    policy = OpenVLAPolicy(args, device_id=0)
    policy.prep_rollout()
    base_vla = _resolve_base_vla(policy.vla)

    grid_args = copy.copy(args)
    grid_args.num_envs = int(min(args.num_envs, _grid_pre.shape[0]))
    wrapper_g = SimlerWrapper(grid_args, unnorm_state=None)
    env_g = wrapper_g.env
    unwrapped_g = env_g.unwrapped
    try:
        unwrapped_g.agent.controller.controllers["arm"].config.use_target = False
    except Exception:
        pass
    n_g = int(grid_args.num_envs)

    demo_args = copy.copy(args)
    demo_args.num_envs = n_slot
    wrapper_d = SimlerWrapper(demo_args, unnorm_state=None)
    env_d = wrapper_d.env
    unwrapped_d = env_d.unwrapped
    try:
        unwrapped_d.agent.controller.controllers["arm"].config.use_target = False
    except Exception:
        pass
    del _grid_pre

    for rel_carrot in args.carrot_idx:
        args.global_target = gt_mode
        rel_carrot = int(rel_carrot)
        cid = f"carrot_{rel_carrot:02d}"
        step1_dir = Path(args.record_dir) / "step1" / cid
        snap_path = step1_dir / "snapshots.npz"
        gf_path = step1_dir / "grasp_filter.npz"
        assert snap_path.exists(), f"找不到 step1 快照：{snap_path}（先跑 dcap_step1.py）"
        assert gf_path.exists(), f"找不到可抓过滤：{gf_path}（先跑 dcap_step1_grasp_filter.py）"
        shared = Path(args.record_dir) / "capability" / "carrot_multi" / "capability.pt"
        ckpt = args.cap_ckpt or (str(shared) if shared.exists() else str(
            Path(args.record_dir) / "capability" / cid / "capability.pt"))
        assert Path(ckpt).exists(), f"找不到 C 权重：{ckpt}（先跑 train_capability.py）"

        out_dir = Path(args.record_dir) / args.out_subdir / cid
        demo_dir = out_dir / "demos" / "t1"
        demo_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "demos" / "t2").mkdir(parents=True, exist_ok=True)
        (out_dir / "posts" / "t1").mkdir(parents=True, exist_ok=True)
        (out_dir / "posts" / "t2").mkdir(parents=True, exist_ok=True)
        video_dir = out_dir / "videos"
        if args.save_video:
            video_dir.mkdir(parents=True, exist_ok=True)
        infeasible_path = out_dir / "infeasible_t1.jsonl"
        status_path = out_dir / "status_t1.jsonl"

        z = np.load(snap_path, allow_pickle=True)
        states = z["states"].astype(np.float32)
        in_frame = z["in_frame"].astype(bool)
        on_table = z["on_table"].astype(bool)
        carrot_p = z["carrot_p"].astype(np.float64)
        carrot_q = z["carrot_q"].astype(np.float32)
        carrot_xy = z["carrot_x"].astype(np.float64)
        carrot_yy = z["carrot_y"].astype(np.float64)
        plate_xy = np.stack([z["plate_x"], z["plate_y"]], axis=1).astype(np.float64)
        yaw0 = z["yaw_deg"].astype(np.float32)
        img_emb = np.asarray(z["image_emb"], dtype=np.float32)
        S = states.shape[0]

        gf = np.load(gf_path, allow_pickle=True)
        graspable = gf["graspable"].astype(bool)
        first_ok = gf["first_ok_angle"].astype(np.int64)
        analytic_pair = "angles_yaw_rel" in gf.files
        if analytic_pair:
            pair_saved = gf["angles_yaw_rel"].astype(np.float32)      # [S,2]
            pitch_saved = gf["angles_pitch"].astype(np.float32)       # [S]
            angles = []
            n_ang = 2
        else:
            angles = [(float(y), float(p)) for y, p in zip(gf["angles_yaw"], gf["angles_pitch"])]
            n_ang = len(angles)

        eid = args.episode_id
        if eid < 0:
            eid = _read_episode_id(step1_dir / "stats.yaml", fallback=rel_carrot)

        scorer = CapabilityScorer(ckpt, dev)

        grid_rel, grid_nx, grid_ny = _build_grid(args)
        G = grid_rel.shape[0]
        print(f"\n[bc] ===== carrot={cid} episode_id={eid} snapshots={S} grid={grid_nx}x{grid_ny}={G} "
              f"target_c={args.target_c} success_c={args.success_c} τ={args.tau} =====", flush=True)

        eid_g = torch.full((n_g,), int(eid), dtype=torch.long, device=dev)
        unwrapped_g.reset(options={"obj_set": args.obj_set, "episode_id": eid_g})
        carrot_g = unwrapped_g.objs_carrot[unwrapped_g.source_obj_name]
        base_xy_g = torch.tensor(
            [[unwrapped_g.agent.robot.pose.p[0, 0].item(),
              unwrapped_g.agent.robot.pose.p[0, 1].item()]],
            device=dev, dtype=torch.float32)

        eid_d = torch.full((n_slot,), int(eid), dtype=torch.long, device=dev)
        unwrapped_d.reset(options={"obj_set": args.obj_set, "episode_id": eid_d})
        carrot_d = unwrapped_d.objs_carrot[unwrapped_d.source_obj_name]
        base_xy_d = torch.tensor(
            [[unwrapped_d.agent.robot.pose.p[0, 0].item(),
              unwrapped_d.agent.robot.pose.p[0, 1].item()]],
            device=dev, dtype=torch.float32)
        instruction = unwrapped_d.get_language_instruction()[0]
        snap_home(unwrapped_d, args.settle_a, args.settle_b)
        q_home_w = unwrapped_d.agent.tcp.pose.q.to(torch.float32)[0].clone()
        base_np = base_xy_d[0].detach().cpu().numpy().astype(np.float64)
        print(f"[bc] instruction='{instruction}' base_xy={base_np.tolist()} "
              f"q_home_w={[round(float(v), 3) for v in q_home_w]}", flush=True)

        closing_yaw_home_deg = _home_closing_yaw_deg(unwrapped_d)
        long_axis_off = _object_long_axis_offset_deg(unwrapped_d)
        snap_rel_xy_all = np.stack([carrot_xy - base_np[0], carrot_yy - base_np[1]], axis=1)
        if analytic_pair:
            yaw_pair_all = pair_saved.copy()
            swap = (first_ok == 1)
            yaw_pair_all[swap] = yaw_pair_all[swap][:, ::-1]
            pitch_all = np.where(np.isfinite(pitch_saved), pitch_saved, 0.0)
        else:
            yaw_pair_all = np.asarray(
                [_analytic_grasp_yaw_rel_pair_deg(
                    yaw0[i] + long_axis_off, snap_rel_xy_all[i], closing_yaw_home_deg,
                    angles[int(first_ok[i])][0] if 0 <= int(first_ok[i]) < n_ang else None)
                 for i in range(S)], dtype=np.float32)
            pitch_all = np.asarray(
                [angles[int(first_ok[i])][1] if 0 <= int(first_ok[i]) < n_ang else 0.0
                 for i in range(S)], dtype=np.float32)
        _mode_s = ("逐快照验证解已提到首位" if analytic_pair
                   else f"不再试 {n_ang} 个角度，每快照最多两个等价解")
        print(f"[bc] 解析抓取朝向：闭合轴@home={closing_yaw_home_deg:.2f}° "
              f"长轴偏置={long_axis_off:+.1f}° "
              f"首选 yaw_rel p10/p50/p90="
              f"{np.percentile(yaw_pair_all[:, 0], [10, 50, 90]).round(1).tolist()}° "
              f"pitch={np.unique(pitch_all).tolist()}（{_mode_s}）", flush=True)

        text_live, _, _ = _compute_text_features(policy, base_vla, [instruction], dev, np.float32)
        text_vec1 = np.repeat(text_live, 1, axis=0).astype(np.float32)   # [1,4096]
        c_stored = _score(scorer, np.repeat(text_vec1, S, axis=0), img_emb, dev)
        pool = graspable & in_frame & on_table & (c_stored < args.tau)
        sel = np.nonzero(pool)[0]
        sel = sel[:: max(1, int(args.snapshot_stride))]
        if len(args.snap_ids) > 0:
            want = [int(v) for v in args.snap_ids]
            sel = np.asarray([s for s in sel.tolist() if s in set(want)], dtype=np.int64)
        if int(args.max_snapshots) > 0:
            sel = sel[: int(args.max_snapshots)]

        done = set()
        if args.skip_done and status_path.exists():
            with open(status_path) as f:
                for line in f:
                    try:
                        o = json.loads(line)
                        si_d = int(o["snapshot_index"])
                    except Exception:
                        continue
                    if o.get("status") in ("ok", "ok_best") \
                            and not (demo_dir / f"demo_{si_d:05d}.npz").exists():
                        continue
                    done.add(si_d)
        todo = [int(i) for i in sel if int(i) not in done]
        print(f"[bc] 池: graspable∧in_frame∧on_table∧C<τ = {int(pool.sum())}/{S}；"
              f"本次待建 {len(todo)} 条（已跳过 {len(sel) - len(todo)} 条）", flush=True)

        assert not (str(args.global_target).strip() and n_slot <= 1), \
            "全局固定终点 + 旋转相位只实现了批量路径，请把 --batch_slots 调到 >1"
        target_means_plot = None
        if str(args.global_target).strip().lower() == "auto":
            fp = _file_fingerprint(snap_path, ckpt)
            cache_path = out_dir / "global_target.json"
            cached = None
            if args.target_cache and cache_path.exists():
                try:
                    with open(cache_path) as f:
                        cached = json.load(f)
                except Exception:
                    cached = None
                if cached is not None and cached.get("fingerprint") != fp:
                    print(f"[bc][target] 缓存指纹已变（step1 快照或 C 权重更新）⇒ 重新搜索", flush=True)
                    cached = None
                elif cached is not None and bool(args.search_two_targets) \
                        and len(_parse_targets(str(cached.get("global_target", "")))) < 2:
                    print(f"[bc][target] 缓存里只有单终点（旧口径），本次要求双终点 ⇒ 重新搜索", flush=True)
                    cached = None
                elif cached is not None and not cached.get("yaw_scanned"):
                    print(f"[bc][target] 缓存是 yaw=0 旧口径（未扫方向）⇒ 重新搜索", flush=True)
                    cached = None
            if cached is not None:
                args.global_target = str(cached["global_target"])
                _ts = cached.get("target_scores")
                if isinstance(_ts, list):
                    target_means_plot = [float(t.get("mean", float("nan")))
                                         if isinstance(t, dict) else float("nan") for t in _ts]
                print(f"[bc][target] 复用缓存 {cache_path}：--global_target {args.global_target} "
                      f"(med={cached.get('med')} ov={cached.get('ov')}) "
                      f"（要强制重算用 --no-target_cache 或删除该文件）", flush=True)
            else:
                plate_g = unwrapped_g.objs_plate[unwrapped_g.target_obj_name]
                base_g_np = base_xy_g[0].detach().cpu().numpy().astype(np.float64)
                targets, info = _search_global_target(
                    args, dev, cv2, unwrapped_g, carrot_g, plate_g, base_g_np,
                    states, carrot_p, carrot_q, plate_xy, grid_rel, c_stored,
                    graspable & in_frame & on_table,
                    policy, base_vla, scorer, text_vec1, instruction,
                    save_img_dir=str(out_dir / "target_images"))
                args.global_target = ";".join(f"{x:.4f},{y:.4f},{yaw:.2f}"
                                              for x, y, yaw in targets)
                try:
                    with open(cache_path, "w") as f:
                        json.dump({"global_target": args.global_target, "fingerprint": fp,
                                   **info}, f)
                except OSError:
                    pass
                print(f"[bc][target] 运行时搜索结果：--global_target {args.global_target} "
                      f"(med={info['med']:.3f} mean={info['mean']:.3f} "
                      f"p10={info['p10']:.3f} ov={info['ov']:.2f} "
                      f"n={info.get('n_targets')}) ⇒ 已保存 {cache_path}", flush=True)
                target_means_plot = [float(t["mean"]) for t in info.get("target_scores", [])] or None
        _gt = _parse_targets(str(args.global_target))
        if _gt:
            try:
                _map = _save_target_map(out_dir / "target_map.png", _gt, target_means_plot)
                print(f"[bc][target] 目标/区域示意图 ⇒ {_map}", flush=True)
            except Exception as _e:
                print(f"[bc][target] 示意图保存失败：{_e}", flush=True)
        print(f"[bc] 终点口径："
              f"{'旧方案（逐快照挑最近高 C 点）' if not str(args.global_target).strip() else '全局固定终点 ' + str(args.global_target)}",
              flush=True)

        if n_slot > 1:
            builder = BatchBuilder(
                args, dev, cv2, unwrapped_d, carrot_d, base_np, instruction,
                policy, base_vla, scorer, text_vec1,
                states, carrot_p, carrot_q, carrot_xy, carrot_yy, plate_xy, yaw0, c_stored,
                grid_rel, grid_nx, grid_ny, (unwrapped_g, carrot_g, base_xy_g, n_g),
                yaw_pair_all, pitch_all, first_ok, rel_carrot, eid, demo_dir, status_path,
                infeasible_path, video_dir, q_home_w)
            n_ok_b, n_bad_b, dt_b = builder.run(todo)
            print(f"\n[bc] carrot={cid} 完成：成功 {n_ok_b}，不可构建 {n_bad_b}，"
                  f"用时 {dt_b / 60:.1f} min；输出 {out_dir}", flush=True)
            if builder.c_after_log:
                q = np.percentile(np.asarray(builder.c_after_log), [0, 50, 100])
                print(f"[bc] C_after: min={q[0]:.3f} p50={q[1]:.3f} max={q[2]:.3f}", flush=True)
            _write_stats(out_dir, args, rel_carrot, eid, S, int(pool.sum()), len(todo),
                         n_ok_b, n_bad_b, grid_nx, grid_ny, G, angles, dt_b)
            _merge_post_snapshots(out_dir / "posts" / "t1", stats_src=step1_dir / "stats.yaml")

            _tg2 = _parse_targets(str(args.global_target))
            if len(_tg2) >= 2:
                _t2dir = out_dir / "demos" / "t2"
                have = np.zeros(S, dtype=bool)
                t1_xy = np.zeros((S, 2), dtype=np.float64)
                t1_pl = np.zeros((S, 2), dtype=np.float64)
                for f in sorted(demo_dir.glob("demo_*.npz")):
                    zz = np.load(f, allow_pickle=True)
                    si_d = int(zz["snapshot_index"])
                    if np.size(zz["final_state"]) == 0:
                        continue
                    t1_xy[si_d] = np.asarray(zz["final_carrot_p"], np.float64)[:2]
                    t1_pl[si_d] = np.asarray(zz["final_plate_p"], np.float64)[:2]
                    have[si_d] = True
                dmin2 = float(args.search_min_obj_plate_dist)
                d_pl2 = np.linalg.norm(t1_xy - t1_pl, axis=1)
                need = have & (d_pl2 < dmin2)
                todo2 = [int(i) for i in np.nonzero(need)[0]
                         if not (_t2dir / f"demo_{int(i):05d}.npz").exists()]
                print(f"[bc][t2] T1 落点贴盘（<{dmin2 * 100:.1f}cm）且有 T1 数据："
                      f"{int(need.sum())} 条，本次待建 {len(todo2)} 条"
                      f"（轨迹起点 = 快照初始态）", flush=True)
                if todo2:
                    builder2 = BatchBuilder(
                        args, dev, cv2, unwrapped_d, carrot_d, base_np, instruction,
                        policy, base_vla, scorer, text_vec1,
                        states, carrot_p, carrot_q, carrot_xy, carrot_yy, plate_xy, yaw0,
                        c_stored,
                        grid_rel, grid_nx, grid_ny, (unwrapped_g, carrot_g, base_xy_g, n_g),
                        yaw_pair_all, pitch_all, first_ok, rel_carrot, eid, _t2dir,
                        out_dir / "status_t2.jsonl", out_dir / "infeasible_t2.jsonl",
                        video_dir, q_home_w, stage="t2", target_pick=1)
                    n_ok2, n_bad2, dt2 = builder2.run(todo2)
                    print(f"\n[bc][t2] carrot={cid} T2 完成：成功 {n_ok2}，不可构建 {n_bad2}，"
                          f"用时 {dt2 / 60:.1f} min", flush=True)
                    _merge_post_snapshots(out_dir / "posts" / "t2",
                                          stats_src=step1_dir / "stats.yaml")
            _write_t1_t2_summary(out_dir)
            continue

        runner = DemoRunner(unwrapped_d, carrot_d, args, dev, cv2)
        H = W = 0
        t_start = time.time()

        recent = []

        def _prog(kk: int, t0_: float) -> str:
            dt_item = time.time() - t0_
            recent.append(dt_item)
            done_n = kk + 1
            avg = (time.time() - t_start) / max(1, done_n)
            avg_r = float(np.mean(recent[-30:]))
            left = max(0, len(todo) - done_n)
            return (f"单条={dt_item:.1f}s 平均={avg:.1f}s/条 近30条={avg_r:.1f}s/条 "
                    f"预计剩余={left * avg_r / 3600:.1f}h")

        n_ok = n_bad = 0
        c_after_log = []

        for k, si in enumerate(todo):
            t0 = time.time()
            snap_p = carrot_p[si]
            snap_q = carrot_q[si]
            snap_rel = np.array([carrot_xy[si] - base_np[0], carrot_yy[si] - base_np[1]])
            plate_rel = plate_xy[si] - base_np
            c_before = float(c_stored[si])

            grid_c = np.full(G, np.nan)
            grid_xy = np.full((G, 2), np.nan)
            grid_z = np.full(G, np.nan)
            grid_fif = np.zeros(G, dtype=bool)
            t_grid = time.time()
            for s in range(0, G, n_g):
                idx = np.arange(s, min(s + n_g, G))
                m = idx.size
                pad = _pad_index(idx, n_g)
                st = torch.as_tensor(np.repeat(states[si][None], n_g, 0), dtype=torch.float32, device=dev)
                unwrapped_g.set_state(st)
                p = carrot_g.pose.p.to(torch.float32).clone()
                p[:, 0] = base_xy_g[0, 0] + torch.as_tensor(grid_rel[pad, 0], dtype=torch.float32, device=dev)
                p[:, 1] = base_xy_g[0, 1] + torch.as_tensor(grid_rel[pad, 1], dtype=torch.float32, device=dev)
                p[:, 2] = float(snap_p[2])
                q = torch.as_tensor(snap_q[None].repeat(n_g, 0), dtype=torch.float32, device=dev)
                carrot_g.set_pose(Pose.create_from_pq(p=p, q=q))
                gpu_sync(unwrapped_g)
                _settle_object(unwrapped_g, carrot_g, args.grid_settle_iter,
                               args.grid_settle_chunk, args.grid_lin_eps, args.grid_ang_eps)

                p_set = carrot_g.pose.p.to(torch.float32)
                xy_set = (p_set[:, :2] - base_xy_g).detach().cpu().numpy().astype(np.float64)
                z_set = p_set[:, 2].detach().cpu().numpy().astype(np.float64)
                obs = unwrapped_g.get_obs()
                cam = obs["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
                seg = obs["sensor_data"]["3rd_view_camera"]["segmentation"][..., 0]
                if H == 0:
                    H, W = int(seg.shape[1]), int(seg.shape[2])
                cur = _to224(cam, cv2)[:m]
                carrot_id = carrot_g.per_scene_id.to(seg.dtype)
                drift_bad = np.zeros(G, dtype=bool)
                for j in range(m):
                    i = int(idx[j])
                    grid_xy[i] = xy_set[j]
                    grid_z[i] = z_set[j]
                    drift = float(np.linalg.norm(xy_set[j] - grid_rel[i]))
                    grid_fif[i] = bool(_seg_in_frame(seg[j], carrot_id[j], 8, H, W)[1])
                    if drift > args.max_grid_drift:
                        grid_fif[i] = False
                        drift_bad[i] = True
                emb = _encode_images(policy, base_vla, cur, instruction, args.infer_batch, dev)
                gc = _score(scorer, np.repeat(text_vec1, m, axis=0), emb, dev)
                gc[drift_bad[idx]] = np.nan
                grid_c[idx] = gc

            dt_grid = time.time() - t_grid
            dist = np.linalg.norm(grid_xy - snap_rel[None, :], axis=1)
            finite = np.isfinite(grid_c)
            levels = [float(t) for t in _thresholds(args)]
            if finite.any() and not np.any(finite & (grid_c >= levels[-1])):
                levels.append(float(np.nanmax(grid_c)))
            p_d = np.linalg.norm(grid_xy - plate_rel[None, :], axis=1)
            cand_idx, cand_thr = [], []
            picked = set()
            for thr in levels:
                sel = finite & (grid_c >= thr - 1e-9)
                if float(args.min_carrot_plate_dist) > 0:
                    sel &= p_d >= float(args.min_carrot_plate_dist)
                ids = [int(i) for i in np.nonzero(sel)[0] if int(i) not in picked]
                ids.sort(key=lambda i: float(dist[i]))
                ids = ids[: int(args.max_candidates)]
                picked.update(ids)
                cand_idx.extend(ids)
                cand_thr.extend([thr] * len(ids))
            cand = np.asarray(cand_idx, dtype=np.int64)
            thr_used = float(cand_thr[0]) if cand_thr else np.nan

            reasons = []
            if cand.size == 0:
                n_best = int(np.nansum(finite & (grid_c >= args.target_c)))
                reasons.append(f"no_candidate(网格 C 全为 NaN：物体在所有格点都漂走，C≥{args.target_c} 共 {n_best} 格)")
                n_bad += 1
                with open(infeasible_path, "a") as f:
                    f.write(json.dumps({
                        "snapshot_index": int(si), "carrot_idx": rel_carrot, "episode_id": int(eid),
                        "c_before": c_before, "snap_xy_rel": snap_rel.tolist(),
                        "plate_xy_rel": plate_rel.tolist(),
                        "n_grid_c_ge_target": n_best,
                        "n_candidates": 0, "reasons": reasons,
                    }) + "\n")
                with open(status_path, "a") as f:
                    f.write(json.dumps({"snapshot_index": int(si), "status": "infeasible"}) + "\n")
                print(f"[bc] {k + 1}/{len(todo)} snap={si:5d} C_before={c_before:.3f} "
                      f"⇒ 无候选目标点（网格 C 全为 NaN）；grid={dt_grid:.1f}s {_prog(k, t0)}",
                      flush=True)
                continue

            bad_ang = set()
            ok = False
            tried = []
            best_c = -1.0
            best_saved = False
            for cj, gi in enumerate(cand.tolist()):
                thr_cj = float(cand_thr[cj])
                target_rel = grid_xy[gi]
                target_w = torch.tensor(
                    [[base_np[0] + target_rel[0], base_np[1] + target_rel[1]]],
                    device=dev, dtype=torch.float32)
                if best_c >= 0 and np.isfinite(grid_c[gi]) and float(grid_c[gi]) <= best_c:
                    reasons.append(f"cand{gi}: 静态 C={grid_c[gi]:.3f} ≤ 当前最佳 {best_c:.3f}，跳过")
                    continue
                if len(bad_ang) >= 2:
                    reasons.append("解析抓取角度的两个等价解都已判死（抓取成败与目标点无关）")
                    break
                for ai in [x for x in (0, 1) if x not in bad_ang]:
                    yaw_rel, pitch = float(yaw_pair_all[si, ai]), float(pitch_all[si])

                    from mani_skill.utils.geometry.rotation_conversions import quaternion_multiply
                    _snap_w = torch.tensor(
                        [[base_np[0] + snap_rel[0], base_np[1] + snap_rel[1], float(snap_p[2])]],
                        device=dev, dtype=torch.float32)
                    _ap0, _qt_w = _grasp_geometry(_snap_w, base_xy_d, q_home_w, yaw_rel, pitch)
                    _qb0 = quaternion_multiply(
                        unwrapped_d.agent.robot.pose.inv().q.to(torch.float32), _qt_w)
                    z_ck = float(snap_p[2])
                    tx, ty = float(target_w[0, 0]), float(target_w[0, 1])
                    if not (_ik_ok(unwrapped_d, [tx, ty, z_ck + args.transport_height], _qb0)
                            and _ik_ok(unwrapped_d, [tx, ty, z_ck + args.release_clearance], _qb0)):
                        reasons.append(f"cand{gi}/ang{ai}: 目标点 IK 不可达（搬运/下放）")
                        continue

                    st = torch.as_tensor(states[si][None], dtype=torch.float32, device=dev)
                    unwrapped_d.set_state(st)
                    _reset_ctrl_targets(unwrapped_d)
                    p_now = carrot_d.pose.p.to(torch.float32)
                    drift0 = float((p_now[0] - torch.as_tensor(snap_p, device=dev, dtype=torch.float32)).norm())
                    if drift0 > 0.01:
                        reasons.append(f"cand{gi}: set_state 后物体漂移 {drift0 * 1000:.1f} mm")
                        continue

                    runner.clear()
                    runner.start()
                    c0 = p_now.clone()
                    ap, q_tgt_w = _grasp_geometry(c0, base_xy_d, q_home_w, yaw_rel, pitch)
                    q_robot_inv = unwrapped_d.agent.robot.pose.inv().q.to(torch.float32)
                    from mani_skill.utils.geometry.rotation_conversions import quaternion_multiply
                    q_tgt_base = quaternion_multiply(q_robot_inv, q_tgt_w)

                    gp = torch.cat([c0[:, :2], (c0[:, 2] + args.grasp_z_offset).unsqueeze(1)], dim=1)
                    hover = gp - ap * args.hover_height
                    lift = gp - ap * args.lift_height

                    runner.drive(hover, q_tgt_base, args.hover_steps, True, 0,
                                 step=args.hover_ee_step)
                    runner.drive(gp, q_tgt_base, args.descend_steps, True, 1, hold_rot=False)
                    for _ in range(int(args.close_steps)):
                        runner.drive(gp, q_tgt_base, 1, False, 2, force=True, hold_rot=False)
                    runner.drive(lift, q_tgt_base, args.lift_steps, False, 3, hold_rot=False)
                    dz = float(carrot_d.pose.p[0, 2] - c0[0, 2])
                    gap_lift = float((unwrapped_d.agent.tcp.pose.p.to(torch.float32)
                                      - carrot_d.pose.p.to(torch.float32)).norm())
                    if dz <= args.grasp_lift_eps or gap_lift > args.gripper_gap_tol:
                        tried.append(f"cand{gi}/ang{ai}: 抓取失败 dz={dz:+.4f} gap={gap_lift * 100:.1f}cm")
                        reasons.append(tried[-1])
                        bad_ang.add(ai)
                        continue

                    z_rest = float(snap_p[2])
                    z_transport = z_rest + args.transport_height
                    st_t = args.transport_ee_step
                    q_home_q = torch.as_tensor(np.asarray(unwrapped_d.initial_qpos), device=dev,
                                               dtype=torch.float32).reshape(-1)[:6]
                    q_ref = unwrapped_d.agent.robot.get_qpos().to(torch.float32)[:, :6].clone()
                    p_tgt = torch.tensor([[float(target_w[0, 0]), float(target_w[0, 1]), z_transport]],
                                         device=dev, dtype=torch.float32)
                    qA = _ik_solve_wrap(unwrapped_d, p_tgt, q_tgt_base, q_ref.reshape(-1)[:6],
                                        extra_seeds=[q_home_q])
                    if qA is None:
                        tried.append(f"cand{gi}/ang{ai}: 搬运目标 IK 无（限位内）可行解")
                        reasons.append(tried[-1])
                        bad_ang.add(ai)
                        continue
                    runner.drive_joint(qA, 4)
                    gap = float((unwrapped_d.agent.tcp.pose.p.to(torch.float32)
                                 - carrot_d.pose.p.to(torch.float32)).norm())
                    tcp_now = unwrapped_d.agent.tcp.pose.p.to(torch.float32)
                    move_err = float((tcp_now[0, :2] - target_w[0]).norm())
                    if not (gap <= args.gripper_gap_tol and move_err <= args.move_tol):
                        tried.append(
                            f"cand{gi}/ang{ai}: 搬运{'脱落 gap=%.1fcm' % (gap * 100) if gap > args.gripper_gap_tol else '未到位 err=%.1fcm' % (move_err * 100)}"
                            f" tcp=[{tcp_now[0, 0]:.3f},{tcp_now[0, 1]:.3f},{tcp_now[0, 2]:.3f}]"
                            f" target=[{target_w[0, 0]:.3f},{target_w[0, 1]:.3f}]")
                        reasons.append(tried[-1])
                        bad_ang.add(ai)
                        continue
                    off_z = float(unwrapped_d.agent.tcp.pose.p[0, 2] - carrot_d.pose.p[0, 2])
                    z_release = z_rest + off_z + args.release_clearance
                    p_rel = torch.tensor([[float(target_w[0, 0]), float(target_w[0, 1]), z_release]],
                                         device=dev, dtype=torch.float32)
                    qB = _ik_solve_wrap(unwrapped_d, p_rel, q_tgt_base, qA.reshape(-1)[:6],
                                        extra_seeds=[q_home_q])
                    if qB is not None:
                        runner.drive_joint(qB, 5)
                    else:
                        runner.drive(
                            torch.cat([target_w, torch.full((1, 1), z_release, device=dev)], dim=1),
                            q_tgt_base, args.lower_steps, False, 5, step=st_t)
                    for _ in range(int(args.open_steps)):
                        runner.drive(
                            torch.cat([target_w, torch.full((1, 1), z_release, device=dev)], dim=1),
                            q_tgt_base, 1, True, 6, force=True)
                    runner.drive(
                        torch.cat([target_w, torch.full((1, 1), z_release + args.retreat_height,
                                                        device=dev)], dim=1),
                        q_tgt_base, args.retreat_steps, True, 7)

                    snap_home(unwrapped_d, args.settle_a, args.settle_b)
                    gpu_sync_settle(unwrapped_d, carrot_d, args)
                    obs_end = unwrapped_d.get_obs()
                    cam_end = obs_end["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
                    seg_end = obs_end["sensor_data"]["3rd_view_camera"]["segmentation"][..., 0]
                    img_end224 = _to224(cam_end, cv2)
                    emb_end = _encode_images(policy, base_vla, img_end224, instruction,
                                             args.infer_batch, dev)
                    c_after = float(_score(scorer, text_vec1, emb_end, dev)[0])

                    p_fin = carrot_d.pose.p.to(torch.float32)
                    fin_rel = (p_fin[0, :2] - base_xy_d[0]).detach().cpu().numpy().astype(np.float64)
                    fin_z = float(p_fin[0, 2])
                    out_tab = fin_z > (z_rest - args.on_table_tol)
                    fif_after = bool(_seg_in_frame(seg_end[0], carrot_d.per_scene_id[0], 8, H, W)[1])
                    pdrift = float(np.linalg.norm(fin_rel - target_rel))

                    final_ok = bool(c_after >= args.success_c and out_tab and fif_after)
                    if not (out_tab and fif_after):
                        tried.append(
                            f"cand{gi}/ang{ai}: C_after={c_after:.3f}"
                            + ("" if out_tab else " 掉下桌")
                            + ("" if fif_after else " 出画")
                            + f" place_drift={pdrift * 100:.1f}cm")
                        reasons.append(tried[-1])
                        break
                    if not final_ok and c_after <= best_c:
                        tried.append(f"cand{gi}/ang{ai}: C_after={c_after:.3f}"
                                     f"（未超过当前最佳 {best_c:.3f}）")
                        reasons.append(tried[-1])
                        break

                    rec = runner.stack()
                    T = rec["actions"].shape[0]
                    emb_seq = _encode_images(policy, base_vla, rec["images"], instruction,
                                             args.infer_batch, dev)
                    key = []
                    if args.save_key_images:
                        ph = rec["phase"]
                        idx_lift = int(np.nonzero(ph == 3)[0][0]) if np.any(ph == 3) else T - 1
                        idx_place = int(np.nonzero(ph == 6)[0][0]) if np.any(ph == 6) else T - 1
                        key = [rec["images"][0], rec["images"][idx_lift],
                               rec["images"][idx_place], img_end224[0]]
                        key = np.asarray(key, dtype=np.uint8)
                    else:
                        key = np.zeros((0, 224, 224, 3), dtype=np.uint8)
                    out_npz = demo_dir / f"demo_{int(si):05d}.npz"
                    np.savez_compressed(
                        out_npz,
                        snapshot_index=np.int64(si), carrot_idx=np.int64(rel_carrot),
                        episode_id=np.int64(eid),
                        c_before=np.float32(c_before), c_target=np.float32(grid_c[gi]),
                        c_after=np.float32(c_after), success_c=np.float32(args.success_c),
                        target_c=np.float32(args.target_c), c_threshold=np.float32(thr_cj),
                        tau=np.float32(args.tau),
                        snap_xy_rel=snap_rel.astype(np.float32),
                        target_xy_rel=target_rel.astype(np.float32),
                        target_xy_world=(target_rel + base_np).astype(np.float32),
                        target_yaw_deg=np.float32("nan"),
                        move_dist=np.float32(dist[gi]),
                        plate_xy_rel=plate_rel.astype(np.float32),
                        grasp_yaw_rel=np.float32(yaw_rel), grasp_pitch=np.float32(pitch),
                        grasp_angle_index=np.int64(ai), first_ok_angle=np.int64(a0),
                        actions=rec["actions"], phase=rec["phase"],
                        image_emb=emb_seq,
                        tcp_p=rec["tcp_p"], carrot_p=rec["carrot_p"], qpos=rec["qpos"],
                        images=(rec["images"] if args.save_step_images
                                else np.zeros((0, 224, 224, 3), dtype=np.uint8)),
                        images_key=key,
                        image_emb_end=emb_end[0],
                        snapshot_state=states[si].astype(np.float32),
                        instruction=np.asarray(instruction),
                        base_xy=base_np.astype(np.float32),
                        snap_carrot_p=carrot_p[si].astype(np.float32),
                        snap_carrot_q=carrot_q[si].astype(np.float32),
                        final_carrot_p=p_fin[0].detach().cpu().numpy().astype(np.float32),
                        final_carrot_q=carrot_d.pose.q[0].detach().cpu().numpy().astype(np.float32),
                        transport_dq_max=np.float32(args.transport_dq_max),
                        transport_dcart_max=np.float32(args.transport_dcart_max),
                        yaw_before=np.float32(yaw0[si]),
                        yaw_after=np.float32(_yaw_deg_from_quat(carrot_d.pose.q[0].detach().cpu().numpy())),
                        final_carrot_xy_rel=fin_rel.astype(np.float32),
                        final_carrot_z=np.float32(fin_z),
                        place_drift=np.float32(pdrift),
                        on_table_after=np.bool_(out_tab), in_frame_after=np.bool_(fif_after),
                        grid_xy_rel=grid_xy.astype(np.float32),
                        grid_c=grid_c.astype(np.float32),
                        grid_nx=np.int64(grid_nx), grid_ny=np.int64(grid_ny),
                        grid_in_frame=grid_fif,
                        settle_a=np.float32(args.settle_a),
                        demo_status=np.asarray("ok" if final_ok else "ok_best"),
                        success=np.bool_(final_ok),
                        final_state=unwrapped_d.get_state()[0].to(torch.float32)
                        .detach().cpu().numpy(),
                        final_plate_p=unwrapped_d.objs_plate[unwrapped_d.target_obj_name]
                        .pose.p[0].to(torch.float32).detach().cpu().numpy(),
                        final_plate_q=unwrapped_d.objs_plate[unwrapped_d.target_obj_name]
                        .pose.q[0].to(torch.float32).detach().cpu().numpy(),
                    )
                    _write_post_snapshot(
                        out_dir / "posts" / "t1", int(si),
                        final_state=unwrapped_d.get_state()[0].to(torch.float32)
                        .detach().cpu().numpy(),
                        carrot_p=p_fin[0].detach().cpu().numpy(),
                        carrot_q=carrot_d.pose.q[0].detach().cpu().numpy(),
                        plate_p=unwrapped_d.objs_plate[unwrapped_d.target_obj_name]
                        .pose.p[0].to(torch.float32).detach().cpu().numpy(),
                        plate_q=unwrapped_d.objs_plate[unwrapped_d.target_obj_name]
                        .pose.q[0].to(torch.float32).detach().cpu().numpy(),
                        base_xy=base_np, yaw_after=_yaw_deg_from_quat(
                            carrot_d.pose.q[0].detach().cpu().numpy()),
                        on_table=out_tab, in_frame=fif_after,
                        img224=img_end224[0], emb_end=emb_end[0],
                        c_after=c_after, success=bool(final_ok))
                    if final_ok:
                        with open(status_path, "a") as f:
                            f.write(json.dumps({
                                "snapshot_index": int(si), "status": "ok",
                                "c_before": c_before, "c_target": float(grid_c[gi]),
                                "c_after": c_after, "candidate_rank": int(cj),
                                "c_threshold": float(thr_cj),
                                "move_dist": float(dist[gi]),
                            }) + "\n")
                    if args.save_video:
                        fr = [f for f in rec["images"]] + [img_end224[0]]
                        images_to_video(fr, str(video_dir), f"demo_{int(si):05d}",
                                        fps=int(args.video_fps), verbose=False)
                    if final_ok:
                        n_ok += 1
                        c_after_log.append(c_after)
                        ok = True
                        ph_cnt = [int((rec["phase"] == i).sum())
                                  for i in range(int(rec["phase"].max()) + 1)]
                        print(f"[bc] {k + 1}/{len(todo)} snap={si:5d} C_before={c_before:.3f} "
                              f"候选={cand.size} 目标#{cj}(档={thr_cj:.2f},d={dist[gi] * 100:.1f}cm,C={grid_c[gi]:.3f}) "
                              f"→ 成功 C_after={c_after:.3f} T={T} "
                              f"相位={ph_cnt} yaw={yaw_rel:+.1f}° "
                              f"drift={pdrift * 100:.1f}cm grid={dt_grid:.1f}s {_prog(k, t0)}",
                              flush=True)
                    else:
                        best_c = c_after
                        best_saved = True
                        print(f"[bc] {k + 1}/{len(todo)} snap={si:5d} C_before={c_before:.3f} "
                              f"候选={cand.size} 目标#{cj}(档={thr_cj:.2f},d={dist[gi] * 100:.1f}cm,C={grid_c[gi]:.3f}) "
                              f"⇒ C_after={c_after:.3f} < {args.success_c}，暂存为最佳（继续找更好的）",
                              flush=True)
                    break
                if ok:
                    break

            if not ok and best_saved:
                with open(status_path, "a") as f:
                    f.write(json.dumps({"snapshot_index": int(si), "status": "ok_best",
                                        "c_after": best_c}) + "\n")
                n_ok += 1
                c_after_log.append(best_c)
                print(f"[bc] {k + 1}/{len(todo)} snap={si:5d} C_before={c_before:.3f} "
                      f"候选={cand.size} ⇒ 全部 C_after < {args.success_c}，保留最佳 "
                      f"C_after={best_c:.3f} 作为演示 grid={dt_grid:.1f}s {_prog(k, t0)}", flush=True)
            elif not ok:
                n_bad += 1
                with open(infeasible_path, "a") as f:
                    f.write(json.dumps({
                        "snapshot_index": int(si), "carrot_idx": rel_carrot, "episode_id": int(eid),
                        "c_before": c_before, "snap_xy_rel": snap_rel.tolist(),
                        "plate_xy_rel": plate_rel.tolist(),
                        "n_grid_c_ge_target": int(np.nansum(np.isfinite(grid_c) & (grid_c >= args.target_c))),
                        "n_candidates": int(cand.size), "c_levels": levels, "reasons": reasons,
                    }) + "\n")
                with open(status_path, "a") as f:
                    f.write(json.dumps({"snapshot_index": int(si), "status": "infeasible"}) + "\n")
                print(f"[bc] {k + 1}/{len(todo)} snap={si:5d} C_before={c_before:.3f} "
                      f"候选={cand.size} ⇒ 全部档位尝试失败：{reasons[-2:]} grid={dt_grid:.1f}s {_prog(k, t0)}", flush=True)

        dt = time.time() - t_start
        print(f"\n[bc] carrot={cid} 完成：成功 {n_ok}，不可构建 {n_bad}，用时 {dt / 60:.1f} min；"
              f"输出 {out_dir}", flush=True)
        if c_after_log:
            q = np.percentile(np.asarray(c_after_log), [0, 50, 100])
            print(f"[bc] C_after: min={q[0]:.3f} p50={q[1]:.3f} max={q[2]:.3f}", flush=True)

        _merge_post_snapshots(out_dir / "posts" / "t1", stats_src=step1_dir / "stats.yaml")
        _write_t1_t2_summary(out_dir)
        try:
            import yaml
            with open(out_dir / "stats.yaml", "w") as f:
                yaml.safe_dump({
                    "carrot_idx": rel_carrot, "episode_id": int(eid),
                    "num_snapshots": int(S), "pool_size": int(pool.sum()),
                    "num_processed_this_run": int(len(todo)),
                    "num_ok": int(n_ok), "num_infeasible": int(n_bad),
                    "target_c": args.target_c, "success_c": args.success_c, "tau": args.tau,
                    "grid": {"nx": grid_nx, "ny": grid_ny, "num": int(G),
                             "step": float(args.grid_step), "margin": float(args.grid_margin),
                             "x": [args.x_min, args.x_max], "y": [args.y_min, args.y_max]},
                    "target_c_floor": args.target_c_floor, "target_c_step": args.target_c_step,
                    "min_carrot_plate_dist": args.min_carrot_plate_dist,
                    "max_candidates": args.max_candidates,
                    "max_angle_tries": args.max_angle_tries,
                    "transport_height": args.transport_height,
                    "grasp_angles": [[a[0], a[1]] for a in angles],
                    "action_dim": 7,
                    "image_emb_dim": 2176,
                    "elapsed_min": round(dt / 60, 2),
                }, f, allow_unicode=True, sort_keys=False)
        except Exception as e:
            print(f"[bc] stats.yaml 写入失败（忽略）：{e}", flush=True)


    _close_envs(env_g, env_d)


if __name__ == "__main__":
    main()
