from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import tyro


@dataclass
class Args:
    env_id: str = "PutOnPlateInScene25Main-v3"
    obj_set: str = "train"
    seed: int = 0
    device: str = "cuda"
    episode_len: int = 100000
    num_envs: int = 60

    record_dir: str = "dcap"
    carrot_idx: Tuple[int, ...] = (0,)
    episode_id: int = -1
    snapshot_stride: int = 1
    max_snapshots: int = 0

    ee_step: float = 0.05
    rot_step: float = 0.25
    rot_step_hover: float = 0.30
    rot_tol: float = 0.02
    hover_ee_step: float = 0.05
    hover_height: float = 0.06
    hover_steps: int = 12
    descend_steps: int = 20
    close_steps: int = 3
    lift_steps: int = 8
    lift_height: float = 0.06
    grasp_z_offset: float = 0.0
    grasp_lift_eps: float = 0.02
    gripper_gap_tol: float = 0.05

    grasp_pitch_deg: str = "0"
    verbose: bool = False

    save_map: bool = True


def _parse_floats(s: str):
    return [float(x) for x in s.split(",") if x.strip() != ""]


def _reset_ctrl_targets(unwrapped):
    ctrl = unwrapped.agent.controller
    ctrl.reset()
    for c in ctrl.controllers.values():
        c.set_drive_targets(c.qpos)
    import train_recover as tr
    tr.gpu_sync(unwrapped)


def _grasp_attempt_demo(unwrapped, carrot, base_xy, q_home_w, yaw_rel, pitch_deg, args, dev):
    import torch
    from mani_skill.utils.geometry.rotation_conversions import quaternion_multiply

    from dcap_bc_demo import _drive_batch, _grasp_geometry_b

    B = carrot.pose.p.shape[0]
    p0 = carrot.pose.p.to(torch.float32).clone()
    yaw_b = torch.as_tensor(yaw_rel, dtype=torch.float32, device=dev).reshape(B)
    pitch_b = torch.as_tensor(pitch_deg, dtype=torch.float32, device=dev).reshape(B)
    base_b = base_xy.to(torch.float32).expand(B, 2)
    ap, q_tgt_w = _grasp_geometry_b(p0, base_b, q_home_w, yaw_b, pitch_b)
    qb = quaternion_multiply(unwrapped.agent.robot.pose.inv().q.to(torch.float32), q_tgt_w)
    gp = torch.cat([p0[:, :2], (p0[:, 2] + float(args.grasp_z_offset)).unsqueeze(1)], dim=1)
    hover = gp - ap * float(args.hover_height)
    lift = gp - ap * float(args.lift_height)
    alive = [True] * B
    _drive_batch(unwrapped, carrot, hover, qb, args.hover_steps, True, 0, args, None, None,
                 alive, step=args.hover_ee_step)
    _drive_batch(unwrapped, carrot, gp, qb, args.descend_steps, True, 1, args, None, None,
                 alive, hold_rot=False)
    for _ in range(int(args.close_steps)):
        _drive_batch(unwrapped, carrot, gp, qb, 1, False, 2, args, None, None, alive,
                     force=True, hold_rot=False)
    _drive_batch(unwrapped, carrot, lift, qb, args.lift_steps, False, 3, args, None, None,
                 alive, hold_rot=False)
    dz = (carrot.pose.p[:, 2] - p0[:, 2]).detach().to(torch.float32)
    gap = (unwrapped.agent.tcp.pose.p.to(torch.float32)
           - carrot.pose.p.to(torch.float32)).norm(dim=1)
    return {"dz": dz, "gap": gap}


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


def _read_float_fields(stats_path: Path, keys) -> dict:
    out = {}
    try:
        with open(stats_path) as f:
            for _ in range(60):
                line = f.readline()
                if not line:
                    break
                k, sep, v = line.partition(":")
                k = k.strip()
                if sep and k in keys:
                    try:
                        out[k] = float(v.strip())
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def _save_grasp_filter_map(
    out_path: Path,
    carrot_idx: int,
    carrot_x,
    carrot_y,
    base_xy,
    c2b,
    graspable,
    dz,
    angles,
    obj_bounds=None,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Arc, Rectangle
    except ImportError:
        print("[graspf] 未安装 matplotlib，跳过 grasp_filter_map.pdf", flush=True)
        return

    rx = np.asarray(carrot_x, dtype=np.float64) - float(base_xy[0])
    ry = np.asarray(carrot_y, dtype=np.float64) - float(base_xy[1])
    good = np.asarray(graspable, dtype=bool)
    bad = ~good
    best_dz = np.nanmin(np.where(np.isnan(dz), np.inf, dz), axis=1)
    knock = bad & (best_dz < -0.5)
    far = bad & (c2b >= 0.48)
    yplus = bad & (c2b < 0.48) & (ry > 0.02)
    other = bad & (c2b < 0.48) & (ry <= 0.02)

    fig, ax = plt.subplots(figsize=(9.2, 6.6))
    if obj_bounds is not None:
        x0, x1, y0, y1 = obj_bounds
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#2f7d32", lw=1.4,
                               ls="--", label="object sampling area"))
    for r, c in [(0.48, "#888888"), (0.52, "#444444")]:
        ax.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=-180, theta2=0, ec=c, lw=1.1, ls=":",
                         alpha=0.9))
    ax.scatter(rx[good], ry[good], s=9, c="#2ca02c", alpha=0.45, lw=0,
               label=f"graspable {int(good.sum())}")
    if (bad & ~knock).any():
        ax.scatter(rx[bad & ~knock], ry[bad & ~knock], s=16, c="#d62728", alpha=0.9, lw=0,
                   label=f"ungraspable: descend blocked {int((bad & ~knock).sum())}")
    if knock.any():
        ax.scatter(rx[knock], ry[knock], s=22, c="#7f0000", marker="X", alpha=0.9, lw=0,
                   label=f"ungraspable: knocked off table {int(knock.sum())}")
    ax.plot(0, 0, marker="*", ms=18, c="#1f77b4", label="robot base")
    ax.set_xlabel("base-relative x (m)")
    ax.set_ylabel("base-relative y (m)")
    sub = (f"far r>=0.48: {int(far.sum())}"
           + (f" (c2b {c2b[bad].min():.3f}-{c2b[bad].max():.3f})" if bad.any() else "")
           + f" | +y band: {int(yplus.sum())} | other: {int(other.sum())}")
    ax.set_title(
        f"carrot_{carrot_idx:02d} grasp recheck ({len(angles)} attempts, n={good.size}, "
        f"unfiltered {int(bad.sum())} = {100.0 * bad.sum() / max(1, good.size):.2f}%)\n{sub}",
        fontsize=10,
    )
    ax.grid(alpha=0.25)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95, borderaxespad=0.4)
    ax.set_xlim(min(float(rx.min()), 0.0) - 0.03, 0.03)
    ax.set_ylim(min(float(ry.min()), 0.0) - 0.03, max(float(ry.max()), 0.0) + 0.03)
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    args = tyro.cli(Args)
    import time

    import torch
    import yaml

    from dcap_bc_demo import (
        _analytic_grasp_yaw_rel_pair_deg,
        _home_closing_yaw_deg,
        _object_long_axis_offset_deg,
    )
    from simpler_env.env.simpler_wrapper import SimlerWrapper
    import train_recover as tr

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    pitches = _parse_floats(args.grasp_pitch_deg)
    combos = [(float(p), ai) for p in pitches for ai in (0, 1)]
    n_ang = len(combos)

    for rel_carrot in args.carrot_idx:
        rel_carrot = int(rel_carrot)
        step1_dir = Path(args.record_dir) / "step1" / f"carrot_{rel_carrot:02d}"
        snap_path = step1_dir / "snapshots.npz"
        assert snap_path.exists(), f"找不到 step1 快照：{snap_path}（请先跑 dcap_step1.py）"
        z = np.load(snap_path, allow_pickle=True)
        states = z["states"].astype(np.float32)  # [S, D]
        c2b = z["carrot_to_base_dist"].astype(np.float64) if "carrot_to_base_dist" in z.files else None
        in_frame = z["in_frame"].astype(np.int64) if "in_frame" in z.files else None
        carrot_x = z["carrot_x"].astype(np.float64) if "carrot_x" in z.files else None
        carrot_y = z["carrot_y"].astype(np.float64) if "carrot_y" in z.files else None
        carrot_p = z["carrot_p"].astype(np.float32) if "carrot_p" in z.files else None
        yaw_deg = z["yaw_deg"].astype(np.float32) if "yaw_deg" in z.files else None
        assert carrot_x is not None and carrot_y is not None and yaw_deg is not None, (
            "snapshots.npz 缺少 carrot_x / carrot_y / yaw_deg，无法解析抓取朝向"
        )
        S, D = states.shape

        eid = args.episode_id
        if eid < 0:
            eid = _read_episode_id(step1_dir / "stats.yaml", fallback=rel_carrot)

        sel = np.arange(0, S, max(1, int(args.snapshot_stride)))
        if int(args.max_snapshots) > 0:
            sel = sel[: int(args.max_snapshots)]
        print(
            f"\n[graspf] ===== carrot_idx={rel_carrot} episode_id={eid} "
            f"snapshots={S} 待测={len(sel)} (stride={args.snapshot_stride}) "
            f"attempts={n_ang}（pitch={pitches} × 解析 yaw 两等价解）"
            f"逐档收缩（每档只扫上一档后仍未抓到的快照）=====\n",
            flush=True,
        )

        args.num_envs = int(max(1, args.num_envs))
        wrapper = SimlerWrapper(args, unnorm_state=None)
        env = wrapper.env
        unwrapped = env.unwrapped
        try:
            unwrapped.agent.controller.controllers["arm"].config.use_target = False
        except Exception:
            pass

        n = int(args.num_envs)
        eid_t = torch.full((n,), int(eid), dtype=torch.long, device=dev)
        unwrapped.reset(options={"obj_set": args.obj_set, "episode_id": eid_t})
        unwrapped._settle(1.0)
        carrot_actor = unwrapped.objs_carrot[unwrapped.source_obj_name]
        base_xy = torch.tensor(
            [[unwrapped.agent.robot.pose.p[0, 0].item(),
              unwrapped.agent.robot.pose.p[0, 1].item()]],
            device=dev, dtype=torch.float32,
        )
        tr.snap_home(unwrapped, 0.5, 0.5)
        q_home_w = unwrapped.agent.tcp.pose.q.to(torch.float32)[0].clone()
        closing_yaw_home_deg = _home_closing_yaw_deg(unwrapped)
        long_axis_off = _object_long_axis_offset_deg(unwrapped)
        base_np = base_xy[0].detach().cpu().numpy().astype(np.float64)
        snap_rel = np.stack([carrot_x - base_np[0], carrot_y - base_np[1]], axis=1).astype(np.float32)
        yaw_pair_all = np.asarray(
            [_analytic_grasp_yaw_rel_pair_deg(float(yaw_deg[i]) + long_axis_off, snap_rel[i],
                                              closing_yaw_home_deg)
             for i in range(S)], dtype=np.float32,
        )
        print(
            f"[graspf] base_xy={base_xy[0].tolist()} episode_id={eid} "
            f"source_obj={unwrapped.source_obj_name} 长轴偏置={long_axis_off:+.1f}° "
            f"q_home_w={[round(float(v), 3) for v in q_home_w]} "
            f"闭合轴@home={closing_yaw_home_deg:.2f}° "
            f"解析 yaw_rel p10/p50/p90={np.percentile(yaw_pair_all[:, 0], [10, 50, 90]).round(1).tolist()}",
            flush=True,
        )

        graspable = np.zeros(S, dtype=bool)
        first_ok = np.full(S, -1, dtype=np.int64)
        ok_pitch = np.full(S, np.nan, dtype=np.float32)
        attempts = np.zeros(S, dtype=np.int64)
        dz_log = np.full((S, n_ang), np.nan, dtype=np.float32)
        out_npz = step1_dir / "grasp_filter.npz"

        def _dump_npz():
            np.savez_compressed(
                out_npz,
                index=np.arange(S, dtype=np.int64),
                graspable=graspable,
                first_ok_angle=first_ok,
                attempts=attempts,
                dz=dz_log,
                angles_yaw_rel=yaw_pair_all,
                angles_pitch=ok_pitch,
                grasp_mode=np.asarray(["analytic_pair"]),
                carrot_idx=np.asarray([rel_carrot], dtype=np.int64),
                episode_id=np.asarray([eid], dtype=np.int64),
                snapshot_stride=np.asarray([int(args.snapshot_stride)], dtype=np.int64),
                max_snapshots=np.asarray([int(args.max_snapshots)], dtype=np.int64),
            )

        t0 = time.time()
        t_set = t_grasp = 0.0
        remaining = np.asarray(sel, dtype=np.int64)
        carrot_p_t = (torch.as_tensor(carrot_p, dtype=torch.float32, device=dev)
                      if carrot_p is not None else None)
        n_drive = 0
        for a, (pitch, ai) in enumerate(combos):
            if remaining.size == 0:
                break
            for start in range(0, remaining.size, n):
                idx = remaining[start:start + n]
                m = idx.size
                pad = np.concatenate([idx, np.repeat(idx[-1:], n - m)]) if m < n else idx
                states_pad = torch.as_tensor(states[pad], dtype=torch.float32, device=dev)
                _t = time.time()
                unwrapped.set_state(states_pad)
                _reset_ctrl_targets(unwrapped)
                drift = None
                if carrot_p_t is not None:
                    drift = (carrot_actor.pose.p.to(torch.float32)
                             - carrot_p_t[pad]).norm(dim=1)
                t_set += time.time() - _t
                _t = time.time()
                info = _grasp_attempt_demo(
                    unwrapped, carrot_actor, base_xy, q_home_w,
                    yaw_pair_all[pad, ai], np.full(n, pitch, dtype=np.float32), args, dev,
                )
                t_grasp += time.time() - _t
                dz = info["dz"].detach().cpu().numpy()
                gap = info["gap"].detach().cpu().numpy()
                ok = (dz > float(args.grasp_lift_eps)) & (gap <= float(args.gripper_gap_tol))
                if drift is not None:
                    ok &= drift.detach().cpu().numpy() <= 0.01
                for j in range(m):
                    i = int(idx[j])
                    attempts[i] += 1
                    dz_log[i, a] = dz[j]
                    if ok[j] and not graspable[i]:
                        graspable[i] = True
                        first_ok[i] = ai
                        ok_pitch[i] = pitch
                    if args.verbose:
                        c2b_s = f"{c2b[i]:.3f}" if c2b is not None else "n/a"
                        print(
                            f"    snap{i:5d} c2b={c2b_s} yaw_rel={yaw_pair_all[i, ai]:+.1f} "
                            f"pitch={pitch:+.0f} dz={dz[j]:+.4f} gap={gap[j] * 100:.1f}cm "
                            f"ok={int(ok[j])}",
                            flush=True,
                        )
                n_drive += 1
            remaining = remaining[~graspable[remaining]]
            print(
                f"[graspf] attempt {a + 1}/{n_ang} pitch={pitch:+.0f} yaw解={ai} 完成："
                f"剩余未抓到 {remaining.size}，累计可抓 {int(graspable.sum())}，"
                f"驱动批次 {n_drive}，用时 {time.time() - t0:.0f}s"
                f" [set_state={t_set:.1f}s grasp={t_grasp:.1f}s]",
                flush=True,
            )
            _dump_npz()

        tr.snap_home(unwrapped, 0.5, 0.5)
        dt = time.time() - t0

        tested_mask = attempts > 0
        n_tested = int(tested_mask.sum())
        n_ok = int(graspable.sum())
        rate = float(n_ok / max(1, n_tested))
        print(
            f"\n[graspf] 汇总：已测 {n_tested}/{S}，可抓 {n_ok}（{rate * 100:.1f}%），"
            f"过滤掉 {n_tested - n_ok}；用时 {dt:.0f}s",
            flush=True,
        )
        if c2b is not None:
            for lo, hi in [(0.0, 0.30), (0.30, 0.40), (0.40, 0.48), (0.48, 9.9)]:
                b = tested_mask & (c2b >= lo) & (c2b < hi)
                if b.any():
                    print(
                        f"  c2b [{lo:.2f},{hi:.2f}): {int(graspable[b].sum())}/{int(b.sum())} "
                        f"= {graspable[b].mean() * 100:.1f}%",
                        flush=True,
                    )
        n_ok_ang = int((first_ok >= 0).sum())
        if n_ok_ang:
            dist = []
            for p in pitches:
                for k in (0, 1):
                    m = (ok_pitch == p) & (first_ok == k)
                    dist.append(f"pitch={p:+.0f}/yaw解{k}→{int(m.sum())}")
            print("  首次成功组合分布：" + "  ".join(dist), flush=True)

        _dump_npz()
        yaml_path = step1_dir / "grasp_filter.yaml"
        with open(yaml_path, "w") as f:
            yaml.safe_dump(
                {
                    "carrot_idx": rel_carrot,
                    "episode_id": eid,
                    "num_snapshots": int(S),
                    "num_tested": n_tested,
                    "num_graspable": n_ok,
                    "grasp_rate": round(rate, 4),
                    "grasp_lift_eps": float(args.grasp_lift_eps),
                    "gripper_gap_tol": float(args.gripper_gap_tol),
                    "grasp_mode": "analytic_pair",
                    "attempts_order": [{"pitch": p, "yaw_solution": ai} for p, ai in combos],
                    "closing_yaw_home_deg": round(float(closing_yaw_home_deg), 2),
                    "per_angle_shrink": True,
                    "snapshot_stride": int(args.snapshot_stride),
                    "max_snapshots": int(args.max_snapshots),
                    "in_frame_all": bool(in_frame.all()) if in_frame is not None else None,
                    "elapsed_s": round(dt, 1),
                },
                f, allow_unicode=True, sort_keys=False,
            )
        print(f"[graspf] 保存 {out_npz}  {yaml_path}\n", flush=True)

        if args.save_map and carrot_x is not None and carrot_y is not None and c2b is not None:
            sc = _read_float_fields(
                step1_dir / "stats.yaml",
                {"x_min", "x_max", "y_min", "y_max"},
            )
            obj_bounds = (
                (sc["x_min"], sc["x_max"], sc["y_min"], sc["y_max"])
                if {"x_min", "x_max", "y_min", "y_max"} <= set(sc) else None
            )
            map_path = step1_dir / "grasp_filter_map.pdf"
            _save_grasp_filter_map(
                map_path, rel_carrot, carrot_x, carrot_y, base_xy[0].tolist(), c2b,
                graspable, dz_log, combos, obj_bounds,
            )
            print(f"[graspf] 保存 {map_path}\n", flush=True)

        try:
            wrapper.env.close()
        except Exception as e:
            print(f"[graspf] 警告：关闭环境失败（{type(e).__name__}: {e}）")
        del wrapper, env, unwrapped, carrot_actor, z, states
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
