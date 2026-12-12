import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import tyro

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@dataclass
class Args:
    env_id: str = "PutOnPlateInScene25Main-v3"
    obj_set: str = "train"
    seed: int = 0
    num_envs: int = 36
    episode_len: int = 80
    overlay_id: int = 0
    episode_id: int = -1

    record_dir: str = "dcap"
    out_subdir: str = "container_probe"
    carrot_idx: Tuple[int, ...] = (0,)
    cap_ckpt: str = ""

    target_xy: str = ""
    target_yaw_deg: float = 0.0
    target_cache: bool = True
    x_min: float = -0.4427
    x_max: float = -0.181
    y_min: float = -0.3235
    y_max: float = 0.17
    grid_margin: float = 0.03
    grid_step: float = 0.02
    nx: int = 8
    ny: int = 15
    search_plates: int = 6
    search_top_k: int = 8
    search_yaw_step_deg: float = 15.0
    search_yaw_prior_deg: float = 0.0
    search_yaw0_only: bool = True
    search_two_targets: bool = False
    search_min_obj_plate_dist: float = 0.09
    search_max_overlap: float = 0.25
    search_max_drift: float = 0.02
    grid_settle_iter: int = 4
    grid_settle_chunk: float = 0.25
    grid_lin_eps: float = 2e-3
    grid_ang_eps: float = 2e-2

    plate_grid_n: int = 6
    plate_grid_step: float = 0.03
    plate_grid_x0: float = -0.235
    plate_grid_y0: float = -0.075

    min_obj_plate_dist: float = 0.09
    max_obj_drift: float = 0.02
    margin_px: int = 8
    on_table_tol: float = 0.05

    sigma: float = 0.001
    n_rollouts: int = 10
    sigma_rot_scale: float = 1.0
    infer_batch: int = 4
    freeze_on_success: bool = True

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


def _ts(t=None) -> str:
    return time.strftime("%H:%M:%S", time.localtime(time.time() if t is None else t))


def _branch_seed(base: int, s_idx: int, rep: int) -> int:
    return (base * 1000003 + s_idx * 10007 + 1013 + rep * 97) % 2147483647


def _parse_xy(s: str):
    v = [float(x) for x in str(s).replace(";", ",").split(",") if x.strip() != ""]
    if len(v) < 2:
        raise ValueError(f"--target_xy 需要 'x,y'（base 相对），收到 {s!r}")
    return float(v[0]), float(v[1])


def _save_probe_map(out_path, obj_xy, plate_xy, dist, c, k, n_roll):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    dist = np.asarray(dist, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    k = np.asarray(k, dtype=np.int64)
    plate_xy = np.asarray(plate_xy, dtype=np.float64)

    fig, (ax, axt) = plt.subplots(1, 2, figsize=(16, 8),
                                  gridspec_kw={"width_ratios": [1.05, 1.0]})

    x_lo, x_hi = -0.48, 0.06
    y_lo, y_hi = -0.36, 0.22
    ax.add_patch(Rectangle((-0.4427, -0.3235), -0.1809 + 0.4427, y_hi + 0.3235,
                           fc="#d9d9d9", ec="#888888", lw=1.0, zorder=1,
                           label="desktop"))
    ax.add_patch(Rectangle((-0.382, -0.103), 0.15, 0.15, fc="none", ec="#ff8c00",
                           ls="--", lw=1.4, zorder=2, label="nominal region (6x6)"))
    ax.scatter([0.0], [0.0], marker="^", s=90, c="k", zorder=6, label="robot base")
    ax.scatter(plate_xy[:, 0], plate_xy[:, 1], s=42, c="#d62728", marker="o",
               zorder=5, label=f"containers (N={len(plate_xy)})")
    for i, (x, y) in enumerate(plate_xy):
        ax.annotate(str(i + 1), (x, y), textcoords="offset points", xytext=(3, 3),
                    fontsize=6, color="#8c1a1a", zorder=7)
    ax.scatter([obj_xy[0]], [obj_xy[1]], marker="*", s=320, c="#2ca02c",
               edgecolors="k", linewidths=0.6, zorder=8,
               label="object (mean settled position)")
    ax.annotate("object\ntarget", (obj_xy[0], obj_xy[1]), textcoords="offset points",
                xytext=(8, -16), fontsize=7, color="#1a661a")

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, base-relative)")
    ax.set_ylabel("y (m, base-relative)")
    ax.set_title("Fixed object + container grid (after settle)")
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=8)

    order = np.argsort(dist)
    cell = [[f"{dist[i] * 100:.1f}", f"{c[i]:.3f}", f"{int(k[i])}/{int(n_roll)}"]
            for i in order]
    axt.axis("off")
    tbl = axt.table(cellText=cell,
                    colLabels=["dist (cm)", "C", f"succ (k/{int(n_roll)})"],
                    loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(max(4.0, min(9.0, 300.0 / (len(cell) + 1))))
    axt.set_title("Container vs object distance / C / VLA success")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def main():
    args = tyro.cli(Args)

    import cv2
    import torch
    import yaml

    from simpler_env.env.simpler_wrapper import SimlerWrapper
    from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy

    from dcap_step1 import (_compute_text_features, _place_and_settle,
                            _resolve_base_vla, _seg_in_frame)
    from dcap_bc_demo import _build_grid, _encode_images, _score, _search_global_target, _to224
    from train_recover import CapabilityScorer, resolve_cap_ckpt

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    assert args.num_envs >= 1
    n = int(args.num_envs)
    blocks = (n + args.infer_batch - 1) // args.infer_batch

    policy = OpenVLAPolicy(args, device_id=0)
    policy.prep_rollout()
    unnorm_state = policy.vla.get_action_stats(args.vla_unnorm_key)
    wrapper = SimlerWrapper(args, unnorm_state)
    env = wrapper.env
    unwrapped = env.unwrapped
    dev = unwrapped.device
    base_vla = _resolve_base_vla(policy.vla)

    print(f"[probe] 启动 {_ts()}：num_envs={n} infer_batch={args.infer_batch} "
          f"episode_len={args.episode_len}（每步 {blocks} 块）", flush=True)

    @torch.no_grad()
    def get_raw_action(obs_image, task_description):
        outs = []
        for i in range(0, obs_image.shape[0], args.infer_batch):
            sl = slice(i, min(i + args.infer_batch, obs_image.shape[0]))
            o = dict(image=obs_image[sl], task_description=list(task_description[sl]))
            _, action, _ = policy.get_action(o, deterministic=True, action_only=True)
            outs.append(action)
        return torch.cat(outs, dim=0)

    def rollout_batch(batch_states_np, batch_tasks, instruction_l, eid):
        env.reset(seed=args.seed, options={"obj_set": args.obj_set, "episode_id": eid})
        unwrapped.set_state(torch.as_tensor(batch_states_np, dtype=torch.float32, device=dev))
        cur_img = unwrapped.get_obs()["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)

        noise_t = torch.zeros(n, args.episode_len, 3, device=dev)
        noise_r = torch.zeros(n, args.episode_len, 3, device=dev)
        for slot, (s_idx, rep) in enumerate(batch_tasks):
            rs = np.random.RandomState(_branch_seed(args.seed, s_idx, rep))
            noise_t[slot] = torch.from_numpy(rs.randn(args.episode_len, 3)).to(dev) * args.sigma
            noise_r[slot] = (torch.from_numpy(rs.randn(args.episode_len, 3)).to(dev)
                             * args.sigma * args.sigma_rot_scale)

        ever = torch.zeros(n, dtype=torch.bool, device=dev)
        final = torch.zeros(n, dtype=torch.bool, device=dev)
        active = torch.ones(n, dtype=torch.bool, device=dev)
        for step in range(args.episode_len):
            sub = active.nonzero(as_tuple=False).flatten() if args.freeze_on_success else None
            if sub is not None and sub.numel() == 0:
                break
            if sub is None:
                raw = get_raw_action(cur_img, instruction_l)
                action = wrapper._process_action(raw).clone()
                action[:, :3] += noise_t[:, step, :]
                action[:, 3:6] += noise_r[:, step, :]
                step_action = action
            else:
                raw = get_raw_action(cur_img[sub], [instruction_l[int(i)] for i in sub.tolist()])
                action = wrapper._process_action(raw).clone()
                action[:, :3] += noise_t[sub, step, :]
                action[:, 3:6] += noise_r[sub, step, :]
                step_action = torch.zeros(n, action.shape[1], dtype=action.dtype, device=dev)
                step_action[sub] = action
            obs, _r, _te, _tr, info = wrapper.env.step(step_action)
            cur_img = obs["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
            succ = info["success"].reshape(-1).to(torch.bool)
            ever |= succ
            final = succ
            if args.freeze_on_success:
                active &= ~succ
        return ever.cpu().numpy().astype(np.int64), final.cpu().numpy().astype(np.int64)

    for rel_carrot in args.carrot_idx:
        rel_carrot = int(rel_carrot)
        cid = f"carrot_{rel_carrot:02d}"
        step1_dir = Path(args.record_dir) / "step1" / cid
        snap_path = step1_dir / "snapshots.npz"
        stats_path = step1_dir / "stats.yaml"
        assert snap_path.exists(), f"找不到 step1 快照：{snap_path}（先跑 dcap_step1.py）"
        assert stats_path.exists(), f"找不到 step1 元信息：{stats_path}"
        z1 = np.load(snap_path, allow_pickle=True)
        with open(stats_path) as f:
            st1 = yaml.safe_load(f)
        episode_id = int(args.episode_id if args.episode_id >= 0 else st1["episode_id"])
        instruction = str(st1["instruction"])
        ref_z_carrot = float(st1["ref_z_carrot"])
        ref_z_plate = float(st1["ref_z_plate"])

        out_dir = Path(args.record_dir) / args.out_subdir / cid
        out_dir.mkdir(parents=True, exist_ok=True)

        ckpt = resolve_cap_ckpt(args.record_dir, rel_carrot, args.cap_ckpt)
        assert Path(ckpt).exists(), f"找不到 C 权重：{ckpt}（先跑 train_capability.py）"
        scorer = CapabilityScorer(ckpt, dev)
        text_vec1, _, _ = _compute_text_features(policy, base_vla, [instruction], dev, np.float32)

        eid = torch.full((n,), int(episode_id), dtype=torch.long, device=dev)
        env.reset(seed=args.seed, options={"obj_set": args.obj_set, "episode_id": eid})
        carrot = unwrapped.objs_carrot[unwrapped.source_obj_name]
        plate = unwrapped.objs_plate[unwrapped.target_obj_name]
        base_x = float(unwrapped.agent.robot.pose.p[0, 0].item())
        base_y = float(unwrapped.agent.robot.pose.p[0, 1].item())
        instruction_l = unwrapped.get_language_instruction()
        print(f"\n[probe] ===== {cid} episode_id={episode_id} base=({base_x:.4f},{base_y:.4f}) "
              f"instruction='{instruction}' ckpt={ckpt} =====", flush=True)

        cache_path = out_dir / "target.json"
        tgt = None
        if str(args.target_xy).strip():
            tx, ty = _parse_xy(args.target_xy)
            tgt = {"x": tx, "y": ty, "yaw": float(args.target_yaw_deg), "source": "explicit"}
        elif args.target_cache and cache_path.exists():
            try:
                with open(cache_path) as f:
                    tgt = json.load(f)
            except Exception:
                tgt = None
            if tgt is not None:
                print(f"[probe][target] 复用 {cache_path}：x={tgt['x']:+.4f} y={tgt['y']:+.4f} "
                      f"yaw={tgt['yaw']:+.1f}°（--no-target_cache 或删文件可重算）", flush=True)
        if tgt is None:
            c_stored = _score(scorer, np.repeat(text_vec1, z1["states"].shape[0], axis=0),
                              np.asarray(z1["image_emb"], dtype=np.float32), dev)
            grid_rel, _, _ = _build_grid(args)
            ref_mask = (z1["on_table"].astype(bool) & z1["in_frame"].astype(bool))
            gf_path = step1_dir / "grasp_filter.npz"
            if gf_path.exists():
                gmask = np.load(gf_path)["graspable"].astype(bool)
                if gmask.shape[0] == ref_mask.shape[0]:
                    ref_mask &= gmask
            targets, info = _search_global_target(
                args, dev, cv2, unwrapped, carrot, plate,
                np.asarray([base_x, base_y], dtype=np.float64),
                np.asarray(z1["states"], dtype=np.float32),
                np.asarray(z1["carrot_p"], dtype=np.float32),
                np.asarray(z1["carrot_q"], dtype=np.float32),
                np.asarray(z1["plate_p"], dtype=np.float32)[:, :2],
                grid_rel, c_stored, ref_mask,
                policy, base_vla, scorer, text_vec1, instruction)
            x, y, yaw = targets[0]
            tgt = {"x": float(x), "y": float(y), "yaw": float(yaw), "source": "search",
                   "c_mean": float(info["mean"]), "c_med": float(info["med"]),
                   "c_scores": info["target_scores"][0]["scores"]}
            with open(cache_path, "w") as f:
                json.dump(tgt, f)
            print(f"[probe][target] 单终点搜索结果：x={x:+.4f} y={y:+.4f} yaw={yaw:+.1f}° "
                  f"mean C={info['mean']:.3f} med={info['med']:.3f} ⇒ {cache_path}", flush=True)
        assert abs(float(tgt["yaw"]) - float(args.target_yaw_deg)) < 1e-6, (
            f"缓存终点朝向 {tgt['yaw']}° != 要求的 yaw={args.target_yaw_deg}°（换 --out_subdir 或删缓存）"
        )
        tx_rel, ty_rel = float(tgt["x"]), float(tgt["y"])
        print(f"[probe] 物体固定在 base 相对 ({tx_rel:+.4f},{ty_rel:+.4f}) yaw=0°", flush=True)

        cells = [(args.plate_grid_x0 + args.plate_grid_step * i,
                  args.plate_grid_y0 + args.plate_grid_step * j)
                 for i in range(args.plate_grid_n) for j in range(args.plate_grid_n)]
        P = len(cells)
        print(f"[probe] 容器格点 {args.plate_grid_n}x{args.plate_grid_n}={P} "
              f"(world x∈[{cells[0][0]:+.3f},{cells[-1][0]:+.3f}] "
              f"y∈[{cells[0][1]:+.3f},{cells[-1][1]:+.3f}])", flush=True)

        kept = []
        n_ov = n_push = n_off = n_oof = 0
        for start in range(0, P, n):
            chunk = cells[start:start + n]
            clen = len(chunk)
            pad = chunk + [chunk[-1]] * (n - clen)
            env.reset(seed=args.seed, options={"obj_set": args.obj_set, "episode_id": eid})
            dx_b = torch.full((n,), tx_rel, device=dev, dtype=torch.float32)
            dy_b = torch.full((n,), ty_rel, device=dev, dtype=torch.float32)
            dpx_b = torch.tensor([c[0] - base_x for c in pad], device=dev, dtype=torch.float32)
            dpy_b = torch.tensor([c[1] - base_y for c in pad], device=dev, dtype=torch.float32)
            yaw_b = torch.full((n,), float(args.target_yaw_deg), device=dev, dtype=torch.float32)
            p_cw, p_pw = _place_and_settle(unwrapped, carrot, plate,
                                           dx_b, dy_b, dpx_b, dpy_b, base_x, base_y, yaw_b)
            obs_r = unwrapped.get_obs()
            seg2 = obs_r["sensor_data"]["3rd_view_camera"]["segmentation"][..., 0]
            H, W = int(seg2.shape[1]), int(seg2.shape[2])
            state_batch = unwrapped.get_state().detach().to(torch.float32).cpu().numpy()
            carrot_id = carrot.per_scene_id.to(seg2.dtype)
            plate_id = plate.per_scene_id.to(seg2.dtype)
            on_c = np.abs(p_cw[:, 2].detach().cpu().numpy() - ref_z_carrot) < args.on_table_tol
            on_p = np.abs(p_pw[:, 2].detach().cpu().numpy() - ref_z_plate) < args.on_table_tol
            pc = p_cw.detach().cpu().numpy()
            pp = p_pw.detach().cpu().numpy()
            for i in range(clen):
                d = float(np.hypot(pc[i, 0] - pp[i, 0], pc[i, 1] - pp[i, 1]))
                if d < args.min_obj_plate_dist:
                    n_ov += 1
                    continue
                if not (bool(on_c[i]) and bool(on_p[i])):
                    n_off += 1
                    continue
                if float(np.hypot(pc[i, 0] - (base_x + tx_rel), pc[i, 1] - (base_y + ty_rel))) \
                        > args.max_obj_drift:
                    n_push += 1
                    continue
                c_npix, c_fif = _seg_in_frame(seg2[i], carrot_id[i], args.margin_px, H, W)
                p_npix, p_fif = _seg_in_frame(seg2[i], plate_id[i], args.margin_px, H, W)
                if not (c_fif and p_fif):
                    n_oof += 1
                    continue
                gi = start + i
                kept.append(dict(
                    grid_ix=gi // args.plate_grid_n,
                    grid_iy=gi % args.plate_grid_n,
                    plate_target_x=float(chunk[i][0]), plate_target_y=float(chunk[i][1]),
                    carrot_x=float(pc[i, 0]), carrot_y=float(pc[i, 1]), carrot_z=float(pc[i, 2]),
                    plate_x=float(pp[i, 0]), plate_y=float(pp[i, 1]), plate_z=float(pp[i, 2]),
                    dist=d, carrot_n_pixels=c_npix, plate_n_pixels=p_npix,
                    state=state_batch[i].copy(),
                ))
            print(f"[probe]   放置批 {start // n + 1}: {clen} 点，累计保留 {len(kept)}"
                  f"（重叠 {n_ov} / 挤出 {n_push} / 未落桌 {n_off} / 出画 {n_oof}）", flush=True)

        S = len(kept)
        assert S >= 1, "过滤后没有剩余快照，请检查 min_obj_plate_dist / 终点位置"
        dist = np.asarray([r["dist"] for r in kept], dtype=np.float64)
        state_np = np.stack([r["state"] for r in kept])
        images = np.empty((S, 224, 224, 3), dtype=np.uint8)

        img_emb = np.empty((S, z1["image_emb"].shape[1]), dtype=np.float16)
        for start in range(0, S, n):
            m = min(n, S - start)
            states_pad = state_np[start:start + m]
            if m < n:
                states_pad = np.concatenate([states_pad, states_pad[-1:].repeat(n - m, 0)], 0)
            env.reset(seed=args.seed, options={"obj_set": args.obj_set, "episode_id": eid})
            unwrapped.set_state(torch.as_tensor(states_pad, dtype=torch.float32, device=dev))
            cam = unwrapped.get_obs()["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
            cur224 = _to224(cam, cv2)
            emb = _encode_images(policy, base_vla, cur224, instruction, args.infer_batch, dev)
            images[start:start + m] = cur224[:m]
            img_emb[start:start + m] = emb[:m]

        c_score = _score(scorer, np.repeat(text_vec1, S, axis=0),
                         np.asarray(img_emb, dtype=np.float32), dev)
        ids = np.asarray([f"{cid}_{k:03d}" for k in range(S)])

        snap_out = out_dir / "snapshots.npz"
        np.savez_compressed(
            snap_out,
            states=state_np.astype(np.float32),
            snapshot_id=ids,
            snapshot_index=np.arange(S, dtype=np.int64),
            plate_grid_ix=np.asarray([r["grid_ix"] for r in kept], dtype=np.int64),
            plate_grid_iy=np.asarray([r["grid_iy"] for r in kept], dtype=np.int64),
            plate_target_x=np.asarray([r["plate_target_x"] for r in kept], dtype=np.float32),
            plate_target_y=np.asarray([r["plate_target_y"] for r in kept], dtype=np.float32),
            plate_x=np.asarray([r["plate_x"] for r in kept], dtype=np.float32),
            plate_y=np.asarray([r["plate_y"] for r in kept], dtype=np.float32),
            plate_z=np.asarray([r["plate_z"] for r in kept], dtype=np.float32),
            carrot_x=np.asarray([r["carrot_x"] for r in kept], dtype=np.float32),
            carrot_y=np.asarray([r["carrot_y"] for r in kept], dtype=np.float32),
            carrot_z=np.asarray([r["carrot_z"] for r in kept], dtype=np.float32),
            carrot_target_x=np.full(S, tx_rel, dtype=np.float32),
            carrot_target_y=np.full(S, ty_rel, dtype=np.float32),
            carrot_yaw_deg=np.full(S, float(args.target_yaw_deg), dtype=np.float32),
            carrot_to_plate_dist=dist.astype(np.float32),
            carrot_n_pixels=np.asarray([r["carrot_n_pixels"] for r in kept], dtype=np.int64),
            plate_n_pixels=np.asarray([r["plate_n_pixels"] for r in kept], dtype=np.int64),
            on_table=np.ones(S, dtype=np.int64),
            in_frame=np.ones(S, dtype=np.int64),
            c_score=c_score.astype(np.float32),
            images=images,
            image_emb=img_emb,
            text_emb=np.repeat(np.asarray(text_vec1, dtype=np.float16), S, axis=0),
            base_xy=np.asarray([base_x, base_y], dtype=np.float32),
            episode_id=np.asarray([episode_id], dtype=np.int64),
        )
        print(f"[probe] 过滤后保留 {S}/{P}；快照与 C ⇒ {snap_out}", flush=True)
        print(f"[probe] C: min={c_score.min():.3f} max={c_score.max():.3f} "
              f"mean={c_score.mean():.3f} | dist(cm): min={dist.min()*100:.1f} "
              f"max={dist.max()*100:.1f}", flush=True)

        tasks = [(s, rep) for s in range(S) for rep in range(args.n_rollouts)]
        k_ever = np.zeros(S, dtype=np.int64)
        k_final = np.zeros(S, dtype=np.int64)
        print(f"\n[probe] ===== 续跑 {S} 快照 × {args.n_rollouts} 次 = {len(tasks)} rollouts "
              f"| σ={args.sigma} | {_ts()} =====", flush=True)
        t0 = time.time()
        for start in range(0, len(tasks), n):
            chunk = tasks[start:start + n]
            clen = len(chunk)
            pad = chunk + [chunk[-1]] * (n - clen)
            states_pad = state_np[[t[0] for t in pad]]
            ev, fin = rollout_batch(states_pad, pad, instruction_l, eid)
            for j, (s, _rep) in enumerate(chunk):
                k_ever[s] += int(ev[j])
                k_final[s] += int(fin[j])
            print(f"[probe]   续跑 {start + clen}/{len(tasks)} {_ts()} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
        print(f"[probe] 续跑完成 {_ts()}，用时 {time.time() - t0:.0f}s", flush=True)

        p_hat = k_ever.astype(np.float64) / float(args.n_rollouts)
        res_out = out_dir / "results.npz"
        np.savez(
            res_out,
            snapshot_id=ids,
            snapshot_index=np.arange(S, dtype=np.int64),
            plate_grid_ix=np.asarray([r["grid_ix"] for r in kept], dtype=np.int64),
            plate_grid_iy=np.asarray([r["grid_iy"] for r in kept], dtype=np.int64),
            plate_x=np.asarray([r["plate_x"] for r in kept], dtype=np.float32),
            plate_y=np.asarray([r["plate_y"] for r in kept], dtype=np.float32),
            carrot_x=np.asarray([r["carrot_x"] for r in kept], dtype=np.float32),
            carrot_y=np.asarray([r["carrot_y"] for r in kept], dtype=np.float32),
            carrot_to_plate_dist=dist.astype(np.float32),
            c_score=c_score.astype(np.float32),
            k_success=k_ever.astype(np.int64),
            k_final=k_final.astype(np.int64),
            p_hat=p_hat.astype(np.float32),
            n_rollouts=np.asarray([args.n_rollouts], dtype=np.int64),
            sigma=np.asarray([args.sigma], dtype=np.float32),
        )
        print(f"[probe] 成功率标签 k/{args.n_rollouts} ⇒ {res_out}", flush=True)

        obj_xy = (float(np.mean([r["carrot_x"] for r in kept])) - base_x,
                  float(np.mean([r["carrot_y"] for r in kept])) - base_y)
        plate_xy = np.asarray([[r["plate_x"] - base_x, r["plate_y"] - base_y]
                               for r in kept], dtype=np.float64)
        png = _save_probe_map(out_dir / "probe_map.png", obj_xy, plate_xy,
                              dist, c_score, k_ever, args.n_rollouts)
        print(f"[probe] 位置/分数/成功率对照图 ⇒ {png}", flush=True)
        for s in range(S):
            print(f"[probe]   #{s:02d} grid=({kept[s]['grid_ix']},{kept[s]['grid_iy']}) "
                  f"dist={dist[s]*100:5.1f}cm C={c_score[s]:.3f} "
                  f"succ={int(k_ever[s])}/{int(args.n_rollouts)}", flush=True)


if __name__ == "__main__":
    main()
