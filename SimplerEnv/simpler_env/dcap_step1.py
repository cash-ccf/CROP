import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import tyro


@dataclass
class Args:
    env_id: str = "PutOnPlateInScene25Main-v3"
    num_envs: int = 42
    episode_len: int = 80
    seed: int = 0

    target_name: str = "plate"

    obj_set: str = "train"  # train / test / all
    overlay_id: int = 0
    carrot_idx: Tuple[int, ...] = (0,)

    x_min: float = -0.4427
    x_max: float = -0.181
    y_min: float = -0.3235
    y_max: float = 0.17
    obj_candidates: int = 180
    num_points: int = 100
    min_carrot_plate_dist: float = 0.02

    plate_x_min: float = -0.412
    plate_x_max: float = -0.202
    plate_y_min: float = -0.133
    plate_y_max: float = 0.077
    num_plates: int = 1
    plate_fixed_x: float = float("nan")
    plate_fixed_y: float = float("nan")

    random_yaw: bool = True

    jitter_cells: float = 1.0

    margin_px: int = 8

    image_size: int = 224

    save_raw_image: bool = True
    save_position_map: bool = True

    save_features: bool = True
    save_token_features: bool = True
    feature_dtype: str = "float16"

    infer_batch: int = 4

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

    record_dir: str = "dcap"


def _place_and_settle(unwrapped, carrot_actor, plate_actor,
                      dx_b, dy_b, dpx_b, dpy_b, base_x, base_y, yaw_deg_b=None):
    import torch
    from mani_skill.utils.structs.pose import Pose

    p_plate = plate_actor.pose.p.clone().to(torch.float32)
    q_plate = plate_actor.pose.q.clone().to(torch.float32)
    p_carrot = carrot_actor.pose.p.clone().to(torch.float32)
    q_carrot = carrot_actor.pose.q.clone().to(torch.float32)
    if yaw_deg_b is not None:
        yaw = torch.as_tensor(yaw_deg_b, device=p_carrot.device, dtype=torch.float32) * (3.141592653589793 / 180.0)
        half = 0.5 * yaw
        q_carrot = torch.stack(
            [torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)], dim=1
        )

    p_carrot_new = p_carrot.clone()
    p_carrot_new[:, 0] = base_x + dx_b
    p_carrot_new[:, 1] = base_y + dy_b
    p_plate_new = p_plate.clone()
    p_plate_new[:, 0] = base_x + dpx_b
    p_plate_new[:, 1] = base_y + dpy_b
    carrot_actor.set_pose(Pose.create_from_pq(p=p_carrot_new, q=q_carrot))
    plate_actor.set_pose(Pose.create_from_pq(p=p_plate_new, q=q_plate))

    unwrapped._settle(0.5)
    unwrapped._settle(6)

    unwrapped.agent.robot.set_pose(unwrapped.initial_robot_pos)
    unwrapped.agent.reset(init_qpos=unwrapped.initial_qpos)
    if unwrapped.gpu_sim_enabled:
        unwrapped.scene._gpu_apply_all()
        unwrapped.scene.px.gpu_update_articulation_kinematics()
        unwrapped.scene._gpu_fetch_all()
    return (carrot_actor.pose.p.to(torch.float32), plate_actor.pose.p.to(torch.float32))


def _grid_exact(n_points, x_min, x_max, y_min, y_max):
    import numpy as np

    n_points = int(n_points)
    if n_points < 1:
        raise ValueError(f"n_points={n_points} 必须 ≥ 1")
    wx = x_max - x_min
    wy = y_max - y_min
    if not (wx > 0 and wy > 0):
        raise ValueError(f"invalid bounds: wx={wx}, wy={wy}")
    nx = max(1, int(round(np.sqrt(n_points * wx / wy))))
    ny = max(1, int(-(-n_points // nx)))  # ceil(n_points / nx)
    while nx * ny < n_points:
        ny += 1
    xs = np.linspace(x_min, x_max, nx, dtype=np.float64) if nx > 1 else np.array([(x_min + x_max) / 2])
    ys = np.linspace(y_min, y_max, ny, dtype=np.float64) if ny > 1 else np.array([(y_min + y_max) / 2])
    cells = [(float(xs[ix]), float(ys[iy]), ix, iy)
             for iy in range(ny) for ix in range(nx)]
    if len(cells) > n_points:
        keep = np.unique(np.round(np.linspace(0, len(cells) - 1, n_points)).astype(int))
        cells = [cells[int(i)] for i in keep]
    assert len(cells) == n_points, f"grid {len(cells)} != n_points {n_points}"
    return cells, nx, ny


def _even_indices(m, q):
    import numpy as np

    m, q = int(m), int(q)
    if q <= 0 or m <= 0:
        return []
    if q >= m:
        return list(range(m))
    if q == 1:
        return [(m - 1) // 2]
    pos = np.round(np.linspace(0, m - 1, q)).astype(int)
    out, seen = [], set()
    for p in pos:
        i = int(p)
        if i not in seen:
            seen.add(i)
            out.append(i)
    j = 0
    while len(out) < q and j < m:
        if j not in seen:
            seen.add(j)
            out.append(j)
        j += 1
    return sorted(out[:q])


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


def _resolve_base_vla(vla):
    import torch

    m = getattr(vla, "base_model", None)
    if not (isinstance(m, torch.nn.Module) and hasattr(m, "vision_backbone")):
        inner = getattr(m, "model", None) if isinstance(m, torch.nn.Module) else None
        if isinstance(inner, torch.nn.Module) and hasattr(inner, "vision_backbone"):
            m = inner
        else:
            m = vla
    if not (hasattr(m, "vision_backbone") and hasattr(m, "language_model")):
        raise RuntimeError("无法定位基座 VLA 模块（vision_backbone / language_model）")
    return m


def _compute_text_features(policy, base_vla, instructions, device, dtype):
    import numpy as np
    import torch

    tok = policy.tokenizer(list(instructions), return_tensors="pt", padding=True, truncation=True)
    input_ids = tok["input_ids"].to(device)
    attn = tok["attention_mask"].to(device)
    with torch.no_grad():
        tokens = base_vla.language_model.get_input_embeddings()(input_ids)  # [B, L, Ld]
        m = attn.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)  # [B, Ld]
    pooled_np = pooled.float().cpu().numpy().astype(dtype)
    tokens_np = tokens.float().cpu().numpy().astype(dtype)
    mask_np = attn.cpu().numpy().astype(np.int64)
    return pooled_np, tokens_np, mask_np


def _compute_image_features(policy, base_vla, images_uint8, instructions, dtype,
                            need_patch: bool = True):
    import numpy as np
    import torch

    with torch.no_grad():
        feats = policy._preprocess_obs(dict(image=images_uint8, task_description=list(instructions)))
        pixel_values = feats["pixel_values"]  # [B, 6, 224, 224]
        patch_features = base_vla.vision_backbone(pixel_values)  # [B, P, Vd]
        pooled = patch_features.mean(dim=1)  # [B, Vd]
    pooled_np = pooled.float().cpu().numpy().astype(dtype)
    if not need_patch:
        return pooled_np, None
    patch_np = patch_features.float().cpu().numpy().astype(dtype)
    return pooled_np, patch_np


def _make_projector(sensor_param, cam_name, ref_pts_w, H, W):
    import numpy as np

    def _mat(x):
        a = np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, dtype=np.float64)
        return a[0] if a.ndim == 3 else a

    try:
        p = sensor_param[cam_name]
        K = _mat(p["intrinsic_cv"])
        E = _mat(p["extrinsic_cv"])
        C = _mat(p["cam2world_gl"])
    except Exception as exc:
        return None, f"sensor_param 不可用: {exc}"
    if K.shape != (3, 3) or C.shape != (4, 4) or E.shape not in ((4, 4), (3, 4)):
        return None, f"相机参数形状异常 K={K.shape} E={E.shape} C={C.shape}"
    if E.shape == (3, 4):
        E = np.vstack([E, np.array([0.0, 0.0, 0.0, 1.0])])

    flip = np.diag([1.0, -1.0, -1.0, 1.0])

    def _proj(pts, M):
        P = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ M.T
        z = P[:, 2]
        uv_h = P[:, :3] @ K.T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = uv_h[:, :2] / z[:, None]
        ok = (z > 1e-6) & np.isfinite(uv).all(axis=1)
        inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        return uv, ok, inside

    cands = [("extrinsic_cv", E)]
    try:
        cands.append(("inv(cam2world_gl)·flip", flip @ np.linalg.inv(C)))
    except np.linalg.LinAlgError:
        pass

    best = None
    for name, M in cands:
        _, _, inside = _proj(ref_pts_w, M)
        score = int(inside.sum())
        if best is None or score > best[0]:
            best = (score, name, M)
    score, name, M = best
    if score == 0:
        return None, "相机两种约定下参考点均不在画面内"
    return (lambda pts: _proj(pts, M)), f"{name} (ref in-frame {score}/{len(ref_pts_w)})"


def _save_position_map(out_dir, entries, base_x, base_y, obj_bounds, plate_xy,
                       z_obj, z_plate, bg_img=None, sensor_param=None,
                       cam_name="3rd_view_camera"):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ox0, ox1, oy0, oy1 = obj_bounds
    if plate_xy is None or not np.all(np.isfinite(np.asarray(plate_xy, dtype=float))):
        pfx, pfy = float("nan"), float("nan")
    else:
        pfx, pfy = float(plate_xy[0]), float(plate_xy[1])

    carrot_pts = np.array([[float(e["carrot_x"]), float(e["carrot_y"]), z_obj] for e in entries])
    plate_pts = np.array(sorted({(round(float(e["plate_x"]), 4), round(float(e["plate_y"]), 4))
                                 for e in entries}))
    plate_pts = np.concatenate([plate_pts, np.full((len(plate_pts), 1), z_plate)], axis=1)

    proj, proj_info = None, "no camera params"
    use_img = False
    if bg_img is not None and sensor_param is not None and len(carrot_pts) > 0:
        H, W = int(bg_img.shape[0]), int(bg_img.shape[1])
        proj, proj_info = _make_projector(sensor_param, cam_name, carrot_pts, H, W)
        use_img = proj is not None

    fig, ax = plt.subplots(figsize=(9.0, 6.75), dpi=120)
    if use_img:
        ax.imshow(bg_img)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_xlabel("image u (px)")
        ax.set_ylabel("image v (px)")
    else:
        ax.set_facecolor("#dcc9a6")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(ox0 - 0.03, ox1 + 0.03)
        ax.set_ylim(oy0 - 0.03, oy1 + 0.03)
        ax.set_xlabel("base-relative x (m)")
        ax.set_ylabel("base-relative y (m)")

    ring = np.array([
        [base_x + ox0, base_y + oy0, z_obj],
        [base_x + ox1, base_y + oy0, z_obj],
        [base_x + ox1, base_y + oy1, z_obj],
        [base_x + ox0, base_y + oy1, z_obj],
        [base_x + ox0, base_y + oy0, z_obj],
    ])
    if use_img:
        uv, ok, _ = proj(ring)
        if ok.all():
            ax.plot(uv[:, 0], uv[:, 1], color="tab:green", lw=2.2,
                    label="object sampling region")
        else:
            print("[dcap1] position_map: object sampling region 投影后越出画面，未绘制")
    else:
        ax.add_patch(Rectangle((ox0, oy0), ox1 - ox0, oy1 - oy0, fill=False,
                               edgecolor="tab:green", linewidth=2.2,
                               label="object sampling region"))

    if np.isfinite(pfx) and np.isfinite(pfy):
        fx, fy = base_x + pfx, base_y + pfy
        if use_img:
            fuv, fok, _ = proj(np.array([[fx, fy, z_plate]]))
            if fok.all():
                ax.plot(fuv[0, 0], fuv[0, 1], marker="x", ms=11, mew=2.6, color="tab:red",
                        label="fixed plate position")
        else:
            ax.plot(pfx, pfy, marker="x", ms=11, mew=2.6, color="tab:red",
                    label="fixed plate position")

    p_style = dict(s=7, c="red", marker=".", linewidths=0, alpha=0.55, zorder=5)
    if use_img:
        cuv, cok, _ = proj(carrot_pts)
        puv, pok, _ = proj(plate_pts)
        ax.scatter(cuv[cok, 0], cuv[cok, 1], s=8, c="lime", alpha=0.75, linewidths=0, zorder=4,
                   label=f"carrot landed (n={int(cok.sum())})")
        ax.scatter(puv[pok, 0], puv[pok, 1], **p_style,
                   label=f"plate landed (n={int(pok.sum())})")
    else:
        ax.scatter(carrot_pts[:, 0] - base_x, carrot_pts[:, 1] - base_y, s=8, c="tab:green",
                   alpha=0.75, linewidths=0, zorder=4, label=f"carrot landed (n={len(carrot_pts)})")
        ax.scatter(plate_pts[:, 0] - base_x, plate_pts[:, 1] - base_y, **p_style,
                   label=f"plate landed (n={len(plate_pts)})")

    plate_desc = (f"plate fixed at base-relative ({pfx:.3f}, {pfy:.3f}) m"
                  if np.isfinite(pfx) and np.isfinite(pfy)
                  else f"plate sampled ({len(plate_pts)} landed positions)")
    ax.set_title(
        f"sampling position distribution  |  object {ox1 - ox0:.3f}x{oy1 - oy0:.3f} m "
        f"(n={len(entries)})  |  {plate_desc}",
        fontsize=10,
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    out_path = out_dir / "position_map.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[dcap1] saved position map -> {out_path}  ({proj_info})")
    return out_path, proj_info


def main():
    args = tyro.cli(Args)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import cv2
    import random

    import numpy as np
    import torch
    import yaml

    from simpler_env.env.simpler_wrapper import SimlerWrapper
    from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    assert args.x_max < 0, (
        f"x_max 必须为负（整张网格落在 base 一侧），当前 x_max={args.x_max}；"
        f"采样点到 base 的最近距离 = |x_max|"
    )
    assert args.x_min < args.x_max, f"需要 x_min < x_max，当前 {args.x_min}, {args.x_max}"
    assert len(args.carrot_idx) >= 1, "--carrot_idx 至少给一个 train carrot 序号"

    feat_dtype = np.float16 if args.feature_dtype == "float16" else np.float32

    policy = OpenVLAPolicy(args, device_id=0)
    policy.prep_rollout()
    unnorm_state = policy.vla.get_action_stats(args.vla_unnorm_key)
    base_vla = _resolve_base_vla(policy.vla)

    wrapper = SimlerWrapper(args, unnorm_state)
    env = wrapper.env
    unwrapped = env.unwrapped
    dev = unwrapped.device

    mdb_c = unwrapped.model_db_carrot
    mdb_p = unwrapped.model_db_plate
    carrot_names = unwrapped.carrot_names
    plate_names = unwrapped.plate_names

    def _find_name_idx(names, mdb, target):
        hits = [i for i, k in enumerate(names) if mdb[k].get("name") == target]
        if len(hits) != 1:
            raise RuntimeError(f"asset name '{target}' -> indices {hits} (expected exactly 1)")
        return hits[0]

    plate_idx = _find_name_idx(plate_names, mdb_p, args.target_name)

    def _bbox(name):
        v = unwrapped.model_bbox_sizes[name]
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        return np.asarray(v, dtype=np.float32).reshape(-1)

    if args.obj_set == "train":
        lc, lc_offset, lo, lo_offset = 16, 0, 16, 0
    elif args.obj_set == "test":
        lc, lc_offset, lo, lo_offset = 9, 16, 5, 16
    elif args.obj_set == "all":
        lc, lc_offset, lo, lo_offset = 25, 0, 21, 0
    else:
        raise ValueError(f"Unknown obj_set: {args.obj_set}")

    lp = len(plate_names)
    l1 = len(unwrapped.xyz_configs)
    l2 = len(unwrapped.quat_configs)
    n = args.num_envs

    for rel_carrot in args.carrot_idx:
        rel_carrot = int(rel_carrot)
        assert 0 <= rel_carrot < lc, (
            f"carrot_idx {rel_carrot} 超出 obj_set '{args.obj_set}' 的序号范围 [0,{lc - 1}]"
        )
        carrot_idx = rel_carrot + lc_offset
        src_key = carrot_names[carrot_idx]
        source_name = mdb_c[src_key]["name"]
        tgt_key = plate_names[plate_idx]
        expected_instruction = f"put {source_name} on {args.target_name}"

        rel_overlay = args.overlay_id - lo_offset
        assert 0 <= rel_overlay < lo, f"overlay {args.overlay_id} not in obj_set {args.obj_set}"
        episode_id = rel_carrot * (lp * lo * l1 * l2) + rel_overlay * (l1 * l2)

        out_dir = Path(args.record_dir) / "step1" / f"carrot_{rel_carrot:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"\n[dcap1] ===== carrot_idx={rel_carrot} (abs={carrot_idx}, key={src_key}, "
            f"name={source_name}) episode_id={episode_id} -> {out_dir} ====="
        )

        eid = torch.full((n,), int(episode_id), dtype=torch.long, device=dev)
        carrot_actor = unwrapped.objs_carrot[src_key]
        plate_actor = unwrapped.objs_plate[tgt_key]

        env.reset(seed=args.seed, options={"obj_set": args.obj_set, "episode_id": eid})
        p_plate_probe = plate_actor.pose.p.to(torch.float32)
        p_carrot_probe = carrot_actor.pose.p.to(torch.float32)
        p_base_probe = unwrapped.agent.robot.pose.p.to(torch.float32)
        base_x = float(p_base_probe[0, 0])
        base_y = float(p_base_probe[0, 1])
        ref_z_carrot = float(p_carrot_probe[0, 2])
        ref_z_plate = float(p_plate_probe[0, 2])

        assert int(args.num_points) >= 1, f"num_points={args.num_points} 必须 ≥ 1"
        assert int(args.num_plates) >= 1, f"num_plates={args.num_plates} 必须 ≥ 1"
        target_total = int(args.num_points)

        def _reflect(v, lo, hi):
            if v < lo:
                return 2.0 * lo - v
            if v > hi:
                return 2.0 * hi - v
            return v

        n_cand = int(args.obj_candidates)
        if n_cand < target_total:
            n_cand = int(np.ceil(target_total * 1.15))
            print(f"[dcap1] obj_candidates={args.obj_candidates} < num_points={target_total}，"
                  f"自动放大候选格点到 {n_cand}（预留过滤余量）")
        obj_cells, onx, ony = _grid_exact(
            n_cand, args.x_min, args.x_max, args.y_min, args.y_max,
        )

        if int(args.num_plates) <= 1:
            if np.isfinite(args.plate_fixed_x) and np.isfinite(args.plate_fixed_y):
                pfx, pfy = float(args.plate_fixed_x), float(args.plate_fixed_y)
            else:
                pfx = 0.5 * (args.plate_x_min + args.plate_x_max)
                pfy = 0.5 * (args.plate_y_min + args.plate_y_max)
            plate_cells = [(pfx, pfy, -1, -1)]
            step_px = step_py = 0.0
        else:
            p_cells, pnx, pny = _grid_exact(
                int(args.num_plates),
                args.plate_x_min, args.plate_x_max, args.plate_y_min, args.plate_y_max,
            )
            step_px = (args.plate_x_max - args.plate_x_min) / (pnx - 1) if pnx > 1 else 0.0
            step_py = (args.plate_y_max - args.plate_y_min) / (pny - 1) if pny > 1 else 0.0
            plate_cells = [(float(pcx), float(pcy), int(pix), int(piy))
                           for (pcx, pcy, pix, piy) in p_cells]
            pfx, pfy = float("nan"), float("nan")

        rs_pair = np.random.RandomState(int(args.seed * 100003 + 10007 * rel_carrot + 43))
        perm = rs_pair.permutation(n_cand)
        plate_of = (perm % len(plate_cells)).astype(np.int64)

        step_ox = (args.x_max - args.x_min) / (onx - 1) if onx > 1 else 0.0
        step_oy = (args.y_max - args.y_min) / (ony - 1) if ony > 1 else 0.0

        jit_on = float(args.jitter_cells) > 0.0 and (step_ox > 0.0 or step_oy > 0.0)

        pairs = []
        rs = np.random.RandomState(int(args.seed * 100003 + 10007 * rel_carrot + 29))
        for oi, oc in enumerate(obj_cells):
            if args.random_yaw:
                ry = np.random.RandomState(int(args.seed * 100003 + 10007 * rel_carrot
                                               + 1013 * oi + 31))
                yaw_deg = float(ry.uniform(0.0, 360.0))
            else:
                yaw_deg = 0.0
            pcell = plate_cells[int(plate_of[oi])]
            if float(args.jitter_cells) > 0.0 and (step_px > 0.0 or step_py > 0.0):
                rp = np.random.RandomState(int(args.seed * 100003 + 10007 * rel_carrot
                                               + 1013 * oi + 53))
                pcx = float(pcell[0]) + float(rp.uniform(-1.0, 1.0)) * float(args.jitter_cells) * step_px
                pcy = float(pcell[1]) + float(rp.uniform(-1.0, 1.0)) * float(args.jitter_cells) * step_py
                pc = (_reflect(pcx, args.plate_x_min, args.plate_x_max),
                      _reflect(pcy, args.plate_y_min, args.plate_y_max),
                      pcell[2], pcell[3])
            else:
                pc = pcell
            if not jit_on:
                pairs.append((oc, pc, yaw_deg))
                continue
            jx = float(oc[0]) + float(rs.uniform(-1.0, 1.0)) * float(args.jitter_cells) * step_ox
            jy = float(oc[1]) + float(rs.uniform(-1.0, 1.0)) * float(args.jitter_cells) * step_oy
            jx = _reflect(jx, args.x_min, args.x_max)
            jy = _reflect(jy, args.y_min, args.y_max)
            pairs.append(((jx, jy, oc[2], oc[3]), pc, yaw_deg))
        cand_total_expected = len(pairs)  # = n_cand
        print(
            f"[dcap1] base_xy=({base_x:.4f},{base_y:.4f}) "
            f"plates={len(plate_cells)}"
            + (f" [fixed=({pfx:.4f},{pfy:.4f})]" if len(plate_cells) == 1 else
               f" [标称区 {args.plate_x_min:.3f}..{args.plate_x_max:.3f} × "
               f"{args.plate_y_min:.3f}..{args.plate_y_max:.3f}]")
            + f" ref_z(carrot,plate)=({ref_z_carrot:.4f},{ref_z_plate:.4f}); "
            f"obj_grid {onx}x{ony}={len(obj_cells)} (格距 {step_ox:.4f}×{step_oy:.4f}) "
            f"jitter=±{args.jitter_cells:g}格(obj/plate 均逐条) random_yaw={args.random_yaw} "
            f"target={target_total} candidates={cand_total_expected}"
        )

        pts, n_filtered = [], 0
        for (oc, pc, yaw_deg) in pairs:
            if np.hypot(oc[0] - pc[0], oc[1] - pc[1]) < args.min_carrot_plate_dist:
                n_filtered += 1
                continue
            pts.append((oc, pc, yaw_deg))
        total_cand = len(pts)
        assert total_cand >= 1, "所有候选对都被过滤掉，请调整 bounds 或 min_carrot_plate_dist"
        print(f"[dcap1] filtered full-overlap={n_filtered}; remaining={total_cand}")

        n_cand_batches = (total_cand + n - 1) // n
        valid_pts = []
        for batch_i, start in enumerate(range(0, total_cand, n)):
            chunk = pts[start:start + n]
            clen = len(chunk)
            pad = chunk + [chunk[-1]] * (n - clen)
            dx_b = torch.tensor([c[0][0] for c in pad], device=dev, dtype=torch.float32)
            dy_b = torch.tensor([c[0][1] for c in pad], device=dev, dtype=torch.float32)
            dpx_b = torch.tensor([c[1][0] for c in pad], device=dev, dtype=torch.float32)
            dpy_b = torch.tensor([c[1][1] for c in pad], device=dev, dtype=torch.float32)
            yaw_b = torch.tensor([c[2] for c in pad], device=dev, dtype=torch.float32)
            env.reset(seed=args.seed, options={"obj_set": args.obj_set, "episode_id": eid})
            p_cw, p_pw = _place_and_settle(
                unwrapped, carrot_actor, plate_actor, dx_b, dy_b, dpx_b, dpy_b, base_x, base_y, yaw_b
            )
            obs_r = unwrapped.get_obs()
            seg2 = obs_r["sensor_data"]["3rd_view_camera"]["segmentation"][..., 0]
            H, W = int(seg2.shape[1]), int(seg2.shape[2])
            carrot_id = carrot_actor.per_scene_id.to(seg2.dtype)
            plate_id = plate_actor.per_scene_id.to(seg2.dtype)
            on_carrot = np.abs(p_cw[:, 2].detach().cpu().numpy() - ref_z_carrot) < 0.05
            on_plate = np.abs(p_pw[:, 2].detach().cpu().numpy() - ref_z_plate) < 0.05
            state_batch = unwrapped.get_state().detach().to(torch.float32).cpu().numpy()  # [n, D]
            for i in range(clen):
                (odx, ody, oix, oiy), (pdx, pdy, pix, piy), yaw_i = chunk[i]
                if not (bool(on_carrot[i]) and bool(on_plate[i])):
                    continue
                c_npix, c_fif = _seg_in_frame(seg2[i], carrot_id[i], args.margin_px, H, W)
                p_npix, p_fif = _seg_in_frame(seg2[i], plate_id[i], args.margin_px, H, W)
                if not (c_fif and p_fif):
                    continue
                valid_pts.append(dict(
                    dx=odx, dy=ody, ix=oix, iy=oiy,
                    pdx=pdx, pdy=pdy, pix=pix, piy=piy,
                    yaw_deg=float(yaw_i),
                    carrot_in_frame=1, carrot_n_pixels=c_npix,
                    plate_in_frame=1, plate_n_pixels=p_npix,
                    state=state_batch[i].copy(),
                ))
            print(f"[dcap1]   pass1 batch {batch_i + 1}/{n_cand_batches}: valid={len(valid_pts)}")

        assert len(valid_pts) >= 1, (
            f"{target_total} 个目标的候选全部被剔除（完全重叠/落桌/出画）：请检查 bounds / "
            f"min_carrot_plate_dist / margin_px，或调大 obj_candidates"
        )
        selected = [
            valid_pts[t]
            for t in _even_indices(len(valid_pts), min(target_total, len(valid_pts)))
        ]
        total = len(selected)
        if total < target_total:
            factor_hint = int(np.ceil(args.obj_candidates * target_total / max(1, total)))
            print(
                f"[dcap1] 警告：实存 {total} < 目标 {target_total}"
                f"（候选存活率 {len(valid_pts) / max(1, total_cand):.1%}）——"
                f"请调大 obj_candidates（建议 ≥ {factor_hint}）或减小 num_points"
            )
        print(
            f"[dcap1] 容器位置 {len(plate_cells)} 个；候选 {total_cand}；有效 {len(valid_pts)}"
            f"（占候选 {len(valid_pts) / max(1, total_cand):.1%}）；实存 {total}"
        )
        num_batches = (total + n - 1) // n
        print(f"[dcap1] selected {total} snapshots; batches={num_batches} of {n}")

        states_chunks, entries = [], []
        img_chunks, raw_img_chunks = [], []
        text_emb_chunks, image_emb_chunks = [], []
        text_tok_chunks, text_mask_chunks, image_patch_chunks = [], [], []
        c_p_chunks, c_q_chunks, p_p_chunks, p_q_chunks = [], [], [], []
        grasp_chunks, contact_force_chunks = [], []
        bg_img, sensor_param = None, None
        for batch_i, start in enumerate(range(0, total, n)):
            chunk = selected[start:start + n]
            clen = len(chunk)

            print(f"\n[dcap1]   pass2 batch {batch_i + 1}/{num_batches}: snapshots "
                  f"{start}..{start + clen - 1}")

            env.reset(seed=args.seed, options={"obj_set": args.obj_set, "episode_id": eid})

            sel_c = unwrapped.select_carrot_ids.reshape(-1)
            sel_p = unwrapped.select_plate_ids.reshape(-1)
            assert bool((sel_c == carrot_idx).all()), f"select_carrot_ids {sel_c.unique().tolist()} != {carrot_idx}"
            assert bool((sel_p == plate_idx).all()), f"select_plate_ids {sel_p.unique().tolist()} != {plate_idx}"
            unwrapped.source_obj_name = src_key
            unwrapped.target_obj_name = tgt_key
            instruction = unwrapped.get_language_instruction()
            assert all(ins == expected_instruction for ins in instruction), (
                f"instruction mismatch: {instruction[:3]} != '{expected_instruction}'"
            )
            if batch_i == 0:
                print(
                    f"[dcap1] instruction='{instruction[0]}'; "
                    f"overlay_ids={unwrapped.select_overlay_ids.unique().tolist()} "
                    f"pos_ids={unwrapped.select_pos_ids.unique().tolist()} "
                    f"reset_quat_ids={unwrapped.select_quat_ids.unique().tolist()}"
                    f"（基准值，实际朝向来自 set_state/快照）"
                )

            state_list = [p["state"] for p in chunk]
            state_list += [state_list[-1]] * (n - clen)
            state_t = torch.as_tensor(np.stack(state_list), dtype=torch.float32, device=dev)
            unwrapped.set_state(state_t)

            obs_r = unwrapped.get_obs()
            cam = obs_r["sensor_data"]["3rd_view_camera"]
            cur_img = cam["rgb"].to(torch.uint8)  # [n,H,W,3]
            H, W = int(cur_img.shape[1]), int(cur_img.shape[2])
            if bg_img is None:
                bg_img = cur_img[0].cpu().numpy()
                sensor_param = obs_r.get("sensor_param")

            p_carrot_w = carrot_actor.pose.p.to(torch.float32)
            q_carrot_w = carrot_actor.pose.q.to(torch.float32)
            p_plate_w = plate_actor.pose.p.to(torch.float32)
            q_plate_w = plate_actor.pose.q.to(torch.float32)
            p_base_w = unwrapped.agent.robot.pose.p.to(torch.float32)
            c2b = torch.linalg.norm((p_carrot_w - p_base_w)[:, :2], dim=1)
            c2p = torch.linalg.norm((p_carrot_w - p_plate_w)[:, :2], dim=1)
            carrot_dz = p_carrot_w[:, 2] - ref_z_carrot
            plate_dz = p_plate_w[:, 2] - ref_z_plate
            on_table = (carrot_dz.abs() < 0.05) & (plate_dz.abs() < 0.05)
            assert bool(on_table[:clen].all()), (
                f"读回 Pass 1 状态后 on_table 与 Pass 1 不一致（set_state 未忠实还原）："
                f"{on_table[:clen].cpu().numpy().tolist()}"
            )
            states_chunks.append(state_t[:clen].cpu().numpy().astype(np.float32))

            isg = obs_r.get("is_src_obj_grasped")
            if isg is not None:
                grasp_chunks.append(isg.to(torch.int64).cpu().numpy().reshape(-1)[:clen])
            else:
                grasp_chunks.append(np.zeros(clen, dtype=np.int64))
            cf = obs_r.get("contact_force")
            if cf is not None:
                contact_force_chunks.append(cf.to(torch.float32).cpu().numpy().reshape(clen, -1))
            else:
                contact_force_chunks.append(np.zeros((clen, 1), dtype=np.float32))

            text_emb = text_tok = text_mask = image_emb = image_patch = None
            if args.save_features:
                ins_c = instruction[:clen]
                text_emb, text_tok, text_mask = _compute_text_features(
                    policy, base_vla, ins_c, dev, feat_dtype
                )
                image_emb, image_patch = _compute_image_features(
                    policy, base_vla, cur_img[:clen], ins_c, feat_dtype
                )

            img_small = np.stack([
                cv2.resize(cur_img[i].cpu().numpy(), (args.image_size, args.image_size),
                           interpolation=cv2.INTER_AREA)
                for i in range(n)
            ])
            img_chunks.append(img_small[:clen])
            if args.save_raw_image and len(raw_img_chunks) == 0:
                raw_img_chunks.append(cur_img[:1].cpu().numpy())
            c_p_chunks.append(p_carrot_w[:clen].detach().cpu().numpy().astype(np.float32))
            c_q_chunks.append(q_carrot_w[:clen].detach().cpu().numpy().astype(np.float32))
            p_p_chunks.append(p_plate_w[:clen].detach().cpu().numpy().astype(np.float32))
            p_q_chunks.append(q_plate_w[:clen].detach().cpu().numpy().astype(np.float32))
            if args.save_features:
                text_emb_chunks.append(text_emb[:clen])
                image_emb_chunks.append(image_emb[:clen])
                if args.save_token_features:
                    text_tok_chunks.append(text_tok[:clen])
                    text_mask_chunks.append(text_mask[:clen])  # [clen, L]
                    image_patch_chunks.append(image_patch[:clen])

            c2b_l = c2b.detach().cpu().numpy().tolist()
            c2p_l = c2p.detach().cpu().numpy().tolist()
            dz_l = carrot_dz.detach().cpu().numpy().tolist()
            pdz_l = plate_dz.detach().cpu().numpy().tolist()
            ot_l = on_table.cpu().numpy().astype(int).tolist()
            c_p_np = p_carrot_w.detach().cpu().numpy()
            pl_p_np = p_plate_w.detach().cpu().numpy()  # [n,3]
            for i in range(clen):
                pt = chunk[i]
                gidx = start + i
                entries.append(dict(
                    snapshot_id=f"carrot{rel_carrot:02d}_{gidx:04d}",
                    index=gidx,
                    grid_ix=int(pt["ix"]), grid_iy=int(pt["iy"]),
                    yaw_deg=round(float(pt["yaw_deg"]), 3),
                    x_offset=round(float(pt["dx"]), 6), y_offset=round(float(pt["dy"]), 6),
                    target_x=round(base_x + float(pt["dx"]), 6),
                    target_y=round(base_y + float(pt["dy"]), 6),
                    plate_grid_ix=int(pt["pix"]), plate_grid_iy=int(pt["piy"]),
                    plate_x_offset=round(float(pt["pdx"]), 6),
                    plate_y_offset=round(float(pt["pdy"]), 6),
                    plate_target_x=round(base_x + float(pt["pdx"]), 6),
                    plate_target_y=round(base_y + float(pt["pdy"]), 6),
                    carrot_x=round(float(c_p_np[i, 0]), 6), carrot_y=round(float(c_p_np[i, 1]), 6),
                    plate_x=round(float(pl_p_np[i, 0]), 6), plate_y=round(float(pl_p_np[i, 1]), 6),
                    carrot_to_base_dist=round(float(c2b_l[i]), 6),
                    carrot_to_plate_dist=round(float(c2p_l[i]), 6),
                    carrot_dz=round(float(dz_l[i]), 6),
                    plate_dz=round(float(pdz_l[i]), 6),
                    on_table=int(ot_l[i]),
                    in_frame=int(pt["carrot_in_frame"]), n_pixels=int(pt["carrot_n_pixels"]),
                    plate_in_frame=int(pt["plate_in_frame"]),
                    plate_n_pixels=int(pt["plate_n_pixels"]),
                    success=None,
                ))
            print(f"[dcap1]   pass2 batch {batch_i + 1}/{num_batches} done")

        states_all = np.concatenate(states_chunks, axis=0)
        images_all = np.concatenate(img_chunks, axis=0)

        arrays = {
            "states": states_all,
            "snapshot_id": np.asarray([e["snapshot_id"] for e in entries]),
            "index": np.asarray([e["index"] for e in entries], dtype=np.int64),
            "grid_ix": np.asarray([e["grid_ix"] for e in entries], dtype=np.int64),
            "grid_iy": np.asarray([e["grid_iy"] for e in entries], dtype=np.int64),
            "yaw_deg": np.asarray([e["yaw_deg"] for e in entries], dtype=np.float32),
            "x_offset": np.asarray([e["x_offset"] for e in entries], dtype=np.float32),
            "y_offset": np.asarray([e["y_offset"] for e in entries], dtype=np.float32),
            "target_offset": np.asarray([e["y_offset"] for e in entries], dtype=np.float32),
            "target_x": np.asarray([e["target_x"] for e in entries], dtype=np.float32),
            "target_y": np.asarray([e["target_y"] for e in entries], dtype=np.float32),
            "plate_grid_ix": np.asarray([e["plate_grid_ix"] for e in entries], dtype=np.int64),
            "plate_grid_iy": np.asarray([e["plate_grid_iy"] for e in entries], dtype=np.int64),
            "plate_x_offset": np.asarray([e["plate_x_offset"] for e in entries], dtype=np.float32),
            "plate_y_offset": np.asarray([e["plate_y_offset"] for e in entries], dtype=np.float32),
            "plate_target_x": np.asarray([e["plate_target_x"] for e in entries], dtype=np.float32),
            "plate_target_y": np.asarray([e["plate_target_y"] for e in entries], dtype=np.float32),
            "carrot_x": np.asarray([e["carrot_x"] for e in entries], dtype=np.float32),
            "carrot_y": np.asarray([e["carrot_y"] for e in entries], dtype=np.float32),
            "plate_x": np.asarray([e["plate_x"] for e in entries], dtype=np.float32),
            "plate_y": np.asarray([e["plate_y"] for e in entries], dtype=np.float32),
            "carrot_to_base_dist": np.asarray([e["carrot_to_base_dist"] for e in entries], dtype=np.float32),
            "carrot_to_plate_dist": np.asarray([e["carrot_to_plate_dist"] for e in entries], dtype=np.float32),
            "carrot_dz": np.asarray([e["carrot_dz"] for e in entries], dtype=np.float32),
            "plate_dz": np.asarray([e["plate_dz"] for e in entries], dtype=np.float32),
            "on_table": np.asarray([e["on_table"] for e in entries], dtype=np.int64),
            "in_frame": np.asarray([e["in_frame"] for e in entries], dtype=np.int64),
            "n_pixels": np.asarray([e["n_pixels"] for e in entries], dtype=np.int64),
            "plate_in_frame": np.asarray([e["plate_in_frame"] for e in entries], dtype=np.int64),
            "plate_n_pixels": np.asarray([e["plate_n_pixels"] for e in entries], dtype=np.int64),
            "images": images_all,
            "carrot_p": np.concatenate(c_p_chunks, 0),
            "carrot_q": np.concatenate(c_q_chunks, 0),
            "plate_p": np.concatenate(p_p_chunks, 0),
            "plate_q": np.concatenate(p_q_chunks, 0),
            "carrot_bbox": np.tile(_bbox(src_key), (len(entries), 1)),
            "plate_bbox": np.tile(_bbox(tgt_key), (len(entries), 1)),
            "is_src_obj_grasped": np.concatenate(grasp_chunks, 0),
            "contact_force": np.concatenate(contact_force_chunks, 0),
        }
        if args.save_features:
            arrays["text_emb"] = np.concatenate(text_emb_chunks, axis=0)
            arrays["image_emb"] = np.concatenate(image_emb_chunks, axis=0)
            if args.save_token_features:
                arrays["text_tokens"] = np.concatenate(text_tok_chunks, axis=0)
                arrays["text_token_mask"] = np.concatenate(text_mask_chunks, axis=0)  # [S, L]
                arrays["image_patch_tokens"] = np.concatenate(image_patch_chunks, axis=0)

        np.savez_compressed(out_dir / "snapshots.npz", **arrays)

        if args.save_raw_image:
            raw_dir = out_dir / "raw_images"
            raw_dir.mkdir(parents=True, exist_ok=True)
            raw_arr = np.concatenate(raw_img_chunks, axis=0)  # [1, H, W, 3] uint8 RGB
            assert raw_arr.shape[0] == 1, f"raw images {raw_arr.shape[0]} != 1"
            fname = f"first_{entries[0]['snapshot_id']}_container_table_check.png"
            bgr = np.ascontiguousarray(raw_arr[0][:, :, ::-1])
            cv2.imwrite(str(raw_dir / fname), bgr)
            print(f"[dcap1] saved 1 raw image ({H}x{W}) -> {raw_dir / fname}")

        pos_map_path, pos_map_info = None, None
        if args.save_position_map:
            pos_map_path, pos_map_info = _save_position_map(
                out_dir, entries, base_x, base_y,
                (args.x_min, args.x_max, args.y_min, args.y_max),
                (pfx, pfy) if len(plate_cells) == 1 else None,
                ref_z_carrot, ref_z_plate,
                bg_img=bg_img, sensor_param=sensor_param,
            )

        stats = {
            "env_id": args.env_id,
            "obj_set": args.obj_set,
            "overlay_id": args.overlay_id,
            "carrot_idx": rel_carrot,
            "carrot_abs_idx": carrot_idx,
            "episode_id": int(episode_id),
            "base_xy": [round(base_x, 6), round(base_y, 6)],
            "fixed_plate_xy": ([round(base_x + pfx, 6), round(base_y + pfy, 6)]
                               if len(plate_cells) == 1 else None),
            "fixed_plate_xy_base": ([round(pfx, 6), round(pfy, 6)]
                                    if len(plate_cells) == 1 else None),
            "plate_position_note": (
                "容器位置固定为标称区中心（单点），所有快照共享；不是采样轴"
                if len(plate_cells) == 1 else
                "容器位置在标称区上采 num_plates 个低差异格点（+抖动），与物体位置独立配对"
            ),
            "plate_positions_xy_base": [[round(float(c[0]), 6), round(float(c[1]), 6)]
                                        for c in plate_cells],
            "ref_z_carrot": round(ref_z_carrot, 6),
            "ref_z_plate": round(ref_z_plate, 6),
            "source_obj_name": src_key,
            "source_name": source_name,
            "target_obj_name": tgt_key,
            "target_name": args.target_name,
            "instruction": expected_instruction,
            "x_min": args.x_min, "x_max": args.x_max,
            "y_min": args.y_min, "y_max": args.y_max,
            "obj_region_size_xy": [round(args.x_max - args.x_min, 6),
                                   round(args.y_max - args.y_min, 6)],
            "plate_x_min": args.plate_x_min, "plate_x_max": args.plate_x_max,
            "plate_y_min": args.plate_y_min, "plate_y_max": args.plate_y_max,
            "plate_region_size_xy": [round(args.plate_x_max - args.plate_x_min, 6),
                                     round(args.plate_y_max - args.plate_y_min, 6)],
            "grid_nx": onx, "grid_ny": ony,
            "grid_step_xy": [round(step_ox, 6), round(step_oy, 6)],
            "num_plate_positions": len(plate_cells),
            "plate_jitter_per_snapshot": bool(float(args.jitter_cells) > 0.0 and len(plate_cells) > 1),
            "num_points": int(args.num_points),
            "num_obj_candidates": n_cand,
            "num_candidate_combinations": cand_total_expected,
            "num_candidates_after_intersect_filter": total_cand,
            "jitter_cells": float(args.jitter_cells),
            "random_yaw": bool(args.random_yaw),
            "yaw_deg_stats": {
                "min": round(float(np.min([e["yaw_deg"] for e in entries])), 3),
                "max": round(float(np.max([e["yaw_deg"] for e in entries])), 3),
                "mean": round(float(np.mean([e["yaw_deg"] for e in entries])), 3),
            },
            "yaw_deg_hist_30deg": {
                f"{int(b * 30)}-{int(b * 30 + 30)}": int(c) for b, c in zip(
                    *np.unique(np.floor(np.asarray([e["yaw_deg"] for e in entries]) / 30.0),
                               return_counts=True))
            },
            "plate_quat_note": "容器朝向由环境固定（quat_configs 第二列恒为单位四元数），本步只随机物体朝向",
            "num_target_snapshots": int(target_total),
            "num_filtered_intersecting": n_filtered,
            "num_valid_combinations": len(valid_pts),
            "num_plate_positions_valid": len(valid_pts),
            "num_plate_positions_covered": len(selected),
            "num_snapshots": total,
            "site_seed": args.seed,
            "state_api": "env.get_state()/env.set_state()",
            "min_carrot_plate_dist": args.min_carrot_plate_dist,
            "margin_px": args.margin_px,
            "image_resolution": [args.image_size, args.image_size],
            "source_image_native_hw": [H, W],
            "save_raw_image": bool(args.save_raw_image),
            "raw_image_dir": f"{(out_dir / 'raw_images').as_posix()}" if args.save_raw_image else None,
            "raw_image_note": "只保存第一张快照的原生原图，用于核对整批共用同一容器与桌面",
            "save_position_map": bool(args.save_position_map),
            "position_map_path": pos_map_path.as_posix() if pos_map_path is not None else None,
            "position_map_projection": pos_map_info,
            "save_features": bool(args.save_features),
            "save_token_features": bool(args.save_features and args.save_token_features),
            "text_emb_dim": int(arrays["text_emb"].shape[1]) if args.save_features else None,
            "image_emb_dim": int(arrays["image_emb"].shape[1]) if args.save_features else None,
            "text_tokens_shape": list(arrays["text_tokens"].shape)
            if (args.save_features and args.save_token_features) else None,
            "image_patch_tokens_shape": list(arrays["image_patch_tokens"].shape)
            if (args.save_features and args.save_token_features) else None,
            "feature_dtype": args.feature_dtype,
            "state_dim": int(states_all.shape[1]),
            "entries": entries,
        }
        with open(out_dir / "stats.yaml", "w") as f:
            yaml.dump(stats, f, default_flow_style=False, sort_keys=False)

        print(
            f"[dcap1] carrot_idx={rel_carrot}: saved {total} snapshots -> {out_dir / 'snapshots.npz'}"
            f" (state_dim={states_all.shape[1]}, img={args.image_size}x{args.image_size}, "
            f"raw_img={H}x{W}, text_emb_dim={stats['text_emb_dim']}, "
            f"image_emb_dim={stats['image_emb_dim']})"
        )

    print("\n[dcap1] done.")


if __name__ == "__main__":
    main()
