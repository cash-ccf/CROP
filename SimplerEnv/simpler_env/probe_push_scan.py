from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

import train_recover as tr


@dataclass
class Args:
    env_id: str = "PutOnPlateInScene25Main-v3"
    carrot_idx: int = 0
    record_dir: str = "dcap"
    obj_set: str = "train"
    episode_id: int = -1
    num_envs: int = 50
    seed: int = 0
    device: str = "cuda"

    mode: str = "push"
    push_dir: str = "base"
    center_x: float = -0.16
    center_y: float = 0.0

    x_min: float = -0.4427
    x_max: float = -0.181
    y_min: float = -0.3235
    y_max: float = 0.1735
    nx: int = 15
    ny: int = 26
    carrot_yaw_deg: float = 0.0

    L: float = 0.15
    z_drop: float = 0.95

    ik_seeds: int = 6
    ik_jitter: float = 1.2
    ik_orient_samples: int = 16
    reach_thresh: float = 0.01
    n_ood: int = 8
    ood_half: float = 0.075

    extra_npz: str = ""

    L_min: float = 0.09
    L_max: float = 0.30
    ee_step: float = 0.05
    approach_steps: int = 12
    descend_steps: int = 8
    push_steps: int = 12
    lift_steps: int = 4
    lift_height: float = 0.06
    push_clearance: float = 0.10
    push_approach_height: float = 0.06
    push_z_offset: float = 0.0
    gripper_open_push: bool = False
    settle_a: float = 0.5
    settle_b: float = 0.5

    push_rot: str = "lock"
    rot_step: float = 0.25

    plate_x: float = -0.16
    plate_y: float = 0.0

    episode_len: int = 100000
    out: str = "dcap/push_scan"
    tau: float = 0.7
    cap_ckpt: str = ""


def build_env_only(args: Args):
    import simpler_env
    from simpler_env.env.simpler_wrapper import SimlerWrapper

    wrapper = SimlerWrapper(args, unnorm_state=None)
    env = wrapper.env
    try:
        env.unwrapped.agent.controller.controllers["arm"].config.use_target = False
    except Exception:
        pass
    return env


# ======================================================================================
# ======================================================================================
def build_ik(unwrapped, dev, seed):
    arm_ctrl = unwrapped.agent.controller.controllers["arm"]
    arm_kin = arm_ctrl.kinematics
    init_qpos = torch.as_tensor(np.asarray(unwrapped.initial_qpos), device=dev, dtype=torch.float32)
    dof = int(init_qpos.shape[-1])
    to_base = unwrapped.agent.robot.pose.inv()
    return dict(arm=arm_ctrl, arm_kin=arm_kin, init_qpos=init_qpos, dof=dof,
                to_base=to_base, tcp=unwrapped.agent.tcp, seed=seed)


def plan_qstar(ik, Pb, args):
    dev, dof = Pb.device, ik["dof"]
    n = Pb.shape[0]
    base_q0 = ik["init_qpos"].reshape(1, -1).repeat(n, 1)
    q0_list = [base_q0]
    gq = torch.Generator(device=dev); gq.manual_seed(int(ik["seed"]) + 13)
    for _ in range(max(0, args.ik_seeds - 1)):
        jit = (torch.rand((n, dof), generator=gq, device=dev) - 0.5) * (2 * args.ik_jitter)
        q0_list.append(base_q0 + jit)
    return _plan_core(ik, Pb, args, q0_list)


def _plan_core(ik, Pb, args, q0_list):
    from mani_skill.utils.structs.pose import Pose

    arm_kin, to_base, dev = ik["arm_kin"], ik["to_base"], Pb.device
    n = Pb.shape[0]
    q_home = (to_base * ik["tcp"].pose).q.to(torch.float32)
    oris = [q_home]
    go = torch.Generator(device=dev); go.manual_seed(int(ik["seed"]) + 7)
    for _ in range(max(0, args.ik_orient_samples - 1)):
        qq = torch.randn((n, 4), generator=go, device=dev)
        oris.append(qq / qq.norm(dim=1, keepdim=True))

    best_score = torch.full((n,), float("inf"), device=dev, dtype=torch.float32)
    best_r = torch.full((n,), float("inf"), device=dev, dtype=torch.float32)
    best_q = q_home.clone()
    for q_tgt in oris:
        tgt = Pose.create_from_pq(p=Pb, q=q_tgt)
        for q0 in q0_list:
            sol = arm_kin.compute_ik(tgt, q0, pos_only=False)
            fk = arm_kin.compute_fk(sol)
            resid = (fk.p - Pb).norm(dim=1).to(torch.float32)
            dot = (fk.q.to(torch.float32) * q_home).sum(dim=1).abs().clamp(0.0, 1.0)
            ang = 2 * torch.arccos(dot)
            feas = resid <= args.reach_thresh
            score = torch.where(feas, ang, 1000.0 + resid)
            upd = score < best_score
            best_score = torch.where(upd, score, best_score)
            best_r = torch.where(upd, resid, best_r)
            best_q = torch.where(upd[:, None], fk.q.to(torch.float32), best_q)
    return best_q, best_r


def drive_pose(unwrapped, target, q_tgt_base, n_steps, args, gripper_open, tol=2e-3):
    from mani_skill.utils.geometry.rotation_conversions import (
        quaternion_multiply, quaternion_invert, quaternion_to_matrix, matrix_to_euler_angles)

    B = target.shape[0]
    act_grip = torch.full((B, 1), 1.0 if gripper_open else -1.0,
                          device=target.device, dtype=torch.float32)
    q_tgt_base = q_tgt_base.to(torch.float32)
    for _ in range(int(n_steps)):
        p_w = unwrapped.agent.tcp.pose.p.to(torch.float32)
        err = tr.world_to_base(unwrapped, target) - tr.world_to_base(unwrapped, p_w)
        if float(err.norm(dim=1).max()) < tol:
            break
        d = torch.clamp(err, -args.ee_step, args.ee_step)
        q_cur = (unwrapped.agent.robot.pose.inv() * unwrapped.agent.tcp.pose).q.to(torch.float32)
        dq = quaternion_multiply(q_tgt_base, quaternion_invert(q_cur))
        euler = matrix_to_euler_angles(quaternion_to_matrix(dq), "XYZ")
        act_rot = torch.clamp(euler, -args.rot_step, args.rot_step)
        unwrapped.step(torch.cat([d, act_rot, act_grip], dim=1))


def execute_push_free(unwrapped, body_p, theta, L, qstar_base, ik, args):
    u = torch.stack([torch.cos(theta), torch.sin(theta), torch.zeros_like(theta)], dim=1)
    pre_xy = body_p[:, :2] - args.push_clearance * u[:, :2]
    z_obj = body_p[:, 2] + args.push_z_offset
    gopen = args.gripper_open_push
    qstar_base = qstar_base.to(torch.float32)

    z_now = unwrapped.agent.tcp.pose.p[:, 2].to(torch.float32)
    z_high = torch.maximum(z_now, z_obj + args.push_approach_height)
    drive_pose(unwrapped, torch.cat([pre_xy, z_high.unsqueeze(1)], dim=1), qstar_base,
               args.approach_steps, args, gopen)
    pre = torch.cat([pre_xy, z_obj.unsqueeze(1)], dim=1)
    drive_pose(unwrapped, pre, qstar_base, args.descend_steps, args, gopen)
    tcp_pre = unwrapped.agent.tcp.pose.p.to(torch.float32)
    tip = torch.cat([pre_xy + L.unsqueeze(1) * u[:, :2], z_obj.unsqueeze(1)], dim=1)
    drive_pose(unwrapped, tip, qstar_base, args.push_steps, args, gopen)
    tcp_tip = unwrapped.agent.tcp.pose.p.to(torch.float32)
    lift = torch.cat([tcp_tip[:, :2], (tcp_tip[:, 2] + args.lift_height).unsqueeze(1)], dim=1)
    drive_pose(unwrapped, lift, qstar_base, args.lift_steps, args, gopen)
    return {"pre_err": (tcp_pre - pre).norm(dim=1), "tip_err": (tcp_tip - tip).norm(dim=1)}


def main(args: Args):
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env = build_env_only(args)
    unwrapped = env.unwrapped

    cid = f"carrot_{args.carrot_idx:02d}"
    eid = args.episode_id if args.episode_id >= 0 else tr.read_episode_id(
        Path(args.record_dir) / "step1" / cid / "stats.yaml", fallback=args.carrot_idx)
    b0 = args.num_envs
    unwrapped.reset(options={"obj_set": args.obj_set,
                            "episode_id": torch.full((b0,), int(eid), dtype=torch.long, device=dev)})
    unwrapped._settle(1.0)
    carrot_actor = unwrapped.objs_carrot[unwrapped.source_obj_name]
    plate_actor = unwrapped.objs_plate[unwrapped.target_obj_name]
    base_xy = torch.tensor([[unwrapped.agent.robot.pose.p[0, 0].item(),
                             unwrapped.agent.robot.pose.p[0, 1].item()]], device=dev).to(torch.float32)
    ref_z = float(carrot_actor.pose.p[0, 2].item())
    print(f"[env] base_xy={base_xy.tolist()} ref_z(carrot)={ref_z:.4f} "
          f"carrot={unwrapped.source_obj_name} plate={unwrapped.target_obj_name}", flush=True)

    if args.mode == "reach":
        run_reach(args, unwrapped, dev, base_xy, ref_z)
        return

    xs = np.linspace(args.x_min, args.x_max, args.nx)
    ys = np.linspace(args.y_min, args.y_max, args.ny)
    YY, XX = np.meshgrid(ys, xs, indexing="ij")           # [ny, nx]
    grid_rel = np.stack([XX.ravel(), YY.ravel()], axis=1)
    N_grid = grid_rel.shape[0]
    base_np = base_xy[0].cpu().numpy()
    ood_off = (np.arange(args.n_ood) * 0.4 - 1.4) * args.ood_half          # {-1.4,−1.0,...,1.4}·0.075
    ood_ring = np.array([[args.center_x + ood_off[i], args.center_y + ood_off[j]]
                         for i in range(args.n_ood) for j in range(args.n_ood)
                         if i in (0, args.n_ood - 1) or j in (0, args.n_ood - 1)])
    nom_off = (np.arange(6) * 0.4 - 1.0) * args.ood_half                   # {-1,−0.6,−0.2,0.2,0.6,1}·0.075
    nom_grid = np.array([[args.center_x + a, args.center_y + b]
                         for a in nom_off for b in nom_off])
    if args.extra_npz:
        _e = np.load(args.extra_npz)
        n_extra_pts = np.stack([_e["px"], _e["py"]], axis=1).astype(np.float64)
        print(f"[scan] 追加自定义点集 {n_extra_pts.shape[0]} 点（{args.extra_npz}）", flush=True)
    else:
        n_extra_pts = np.empty((0, 2), dtype=np.float64)
    extra_w = np.concatenate([ood_ring, nom_grid, n_extra_pts], axis=0)
    extra_rel = extra_w - base_np[None, :]
    rel = np.concatenate([grid_rel, extra_rel], axis=0)
    N = rel.shape[0]
    n_ring, n_nom = ood_ring.shape[0], nom_grid.shape[0]
    n_extra = n_extra_pts.shape[0]
    print(f"[scan] 网格 {args.nx}x{args.ny}={N_grid} 点 + OOD 外圈 {n_ring} + 标称网格 {n_nom} "
          f"+ 自定义 {n_extra} = {N} 点  格距 x={xs[1]-xs[0]:.4f} y={ys[1]-ys[0]:.4f} m  "
          f"L={args.L:.3f} 推向=朝 {args.push_dir} push_rot={args.push_rot}", flush=True)

    from mani_skill.utils.structs.pose import Pose

    def tonp(v):
        if torch.is_tensor(v):
            v = v.detach().cpu()
            return np.asarray(v.numpy()) if v.dtype == torch.bool else np.asarray(v.float().numpy())
        return np.asarray(v)

    yaw = float(np.deg2rad(args.carrot_yaw_deg))
    q_carrot = torch.tensor([[np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]], device=dev,
                            dtype=torch.float32)

    out = {k: [] for k in ["rel_x", "rel_y", "x0", "y0", "x1", "y1", "z0", "z1",
                           "theta_deg", "L_cmd", "disp", "dir_err", "ratio",
                           "pre_err", "tip_err", "fell", "off_table", "plate_disp",
                           "q_plan_resid"]}

    def place(carrot_world_xy: torch.Tensor):
        p_c = carrot_actor.pose.p.clone().to(torch.float32)
        p_c[:, 0] = carrot_world_xy[:, 0]
        p_c[:, 1] = carrot_world_xy[:, 1]
        p_c[:, 2] = args.z_drop
        carrot_actor.set_pose(Pose.create_from_pq(p=p_c, q=q_carrot.repeat(p_c.shape[0], 1)))
        p_t = plate_actor.pose.p.clone().to(torch.float32)
        p_t[:, 0] = base_xy[0, 0] + args.plate_x
        p_t[:, 1] = base_xy[0, 1] + args.plate_y
        p_t[:, 2] = args.z_drop
        plate_actor.set_pose(Pose.create_from_pq(p=p_t, q=plate_actor.pose.q.clone().to(torch.float32)))

    ik = build_ik(unwrapped, dev, args.seed) if args.push_rot == "free" else None
    if args.push_rot == "free":
        print(f"[free-rot] 不固定旋转推：IK 选朝向  orient_samples={args.ik_orient_samples} "
              f"seeds={args.ik_seeds}  rot_step={args.rot_step}", flush=True)

    for s in range(0, N, args.num_envs):
        n = min(args.num_envs, N - s)
        rel_b = torch.tensor(rel[s:s + args.num_envs], device=dev, dtype=torch.float32)
        if n < args.num_envs:
            rel_b = torch.cat([rel_b, rel_b[-1:].repeat(args.num_envs - n, 1)], dim=0)
        wxy = rel_b + base_xy

        place(wxy)
        tr.snap_home(unwrapped, args.settle_a, args.settle_b)

        c0 = carrot_actor.pose.p.to(torch.float32).clone()
        t0 = plate_actor.pose.p.to(torch.float32).clone()
        if args.push_dir == "center":
            tgt_xy = torch.tensor([[args.center_x, args.center_y]], device=dev, dtype=torch.float32)
        else:
            tgt_xy = base_xy
        d = (tgt_xy - c0[:, :2])
        theta = torch.atan2(d[:, 1], d[:, 0])
        L = torch.full_like(theta, float(args.L))
        L_cl = tr.clamp_push_len(c0[:, :2], base_xy, theta, L, args)

        if args.push_rot == "free":
            u3 = torch.stack([torch.cos(theta), torch.sin(theta), torch.zeros_like(theta)], dim=1)
            P_w = torch.cat([c0[:, :2] - args.push_clearance * u3[:, :2],
                             (c0[:, 2] + args.push_z_offset).unsqueeze(1)], dim=1)
            Pb = (ik["to_base"] * Pose.create_from_pq(p=P_w)).p.to(torch.float32)
            qstar_w, q_resid = plan_qstar(ik, Pb, args)
            info = execute_push_free(unwrapped, c0, theta, L_cl, qstar_w, ik, args)
        else:
            q_resid = torch.zeros_like(theta)
            info = tr.execute_push(unwrapped, c0, theta, L_cl, args)
        tr.snap_home(unwrapped, args.settle_a, args.settle_b)

        c1 = carrot_actor.pose.p.to(torch.float32)
        t1 = plate_actor.pose.p.to(torch.float32)
        dv = (c1[:, :2] - c0[:, :2])
        disp = dv.norm(dim=1)
        u = torch.stack([torch.cos(theta), torch.sin(theta)], dim=1)
        cosang = (dv * u).sum(dim=1) / disp.clamp(min=1e-6)
        dir_err = torch.rad2deg(torch.arccos(cosang.clamp(-1.0, 1.0)))
        rl = (c1[:, :2] - base_xy)
        off = (rl[:, 0] < args.x_min - 1e-3) | (rl[:, 0] > args.x_max + 1e-3) | \
              (rl[:, 1] < args.y_min - 1e-3)
        fell = (c1[:, 2] - c0[:, 2]) < -0.03

        k = n
        for name, v in [("rel_x", rel[s:s + k, 0]), ("rel_y", rel[s:s + k, 1]),
                        ("x0", c0[:k, 0]), ("y0", c0[:k, 1]), ("z0", c0[:k, 2]),
                        ("x1", c1[:k, 0]), ("y1", c1[:k, 1]), ("z1", c1[:k, 2]),
                        ("theta_deg", torch.rad2deg(theta[:k])), ("L_cmd", L_cl[:k]),
                        ("disp", disp[:k]), ("dir_err", dir_err[:k]),
                        ("ratio", disp[:k] / L_cl[:k].clamp(min=1e-6)),
                        ("pre_err", info["pre_err"][:k]), ("tip_err", info["tip_err"][:k]),
                        ("fell", fell[:k]), ("off_table", off[:k]),
                        ("plate_disp", (t1[:k, :2] - t0[:k, :2]).norm(dim=1)),
                        ("q_plan_resid", q_resid[:k])]:
            out[name].append(tonp(v))
        print(f"  batch {s//args.num_envs:2d}: {s+1}..{s+n} 完成", flush=True)

    for k in out:
        out[k] = np.concatenate(out[k], axis=0)
    out["grid_nx"] = np.array([args.nx])
    out["grid_ny"] = np.array([args.ny])
    out["L_arg"] = np.array([args.L])

    def show(mat, fmt, title):
        print(f"\n{title}（行 = y 从 {args.y_max:+.3f} 到 {args.y_min:+.3f}，列 = x 从 "
              f"{args.x_min:+.3f} 到 {args.x_max:+.3f}）", flush=True)
        print("        " + "".join(f"{v:+7.3f}" for v in xs), flush=True)
        for iy in range(args.ny - 1, -1, -1):
            row = "".join(fmt(mat[iy, ix]) for ix in range(args.nx))
            print(f"{ys[iy]:+.3f} |{row}|", flush=True)

    disp_m = out["disp"][:N_grid].reshape(args.ny, args.nx)
    dir_m = out["dir_err"][:N_grid].reshape(args.ny, args.nx)
    pre_m = out["pre_err"][:N_grid].reshape(args.ny, args.nx)
    fell_m = out["fell"][:N_grid].reshape(args.ny, args.nx)
    off_m = out["off_table"][:N_grid].reshape(args.ny, args.nx)
    rat_m = out["ratio"][:N_grid].reshape(args.ny, args.nx)

    show(disp_m * 100, lambda v: f"{min(v,999.9):6.1f} ", "【实测位移 |Δxy| (cm)】")
    show(rat_m, lambda v: f"{min(v,9.99):6.2f} ", "【长度比 = 位移/命令L（理想 ≈0.3~0.7，≥9.99 即被弹飞/命令≈0）】")

    def sym(iy, ix):
        if z0_m[iy, ix] < ref_z - 0.03:
            return "  F "
        if fell_m[iy, ix]:
            return "  X "
        if disp_m[iy, ix] < 0.02:
            return "  o "
        if pre_m[iy, ix] > 0.03:
            return "  p "
        if dir_m[iy, ix] > 30.0:
            return "  d "
        if off_m[iy, ix]:
            return "  w "
        return "  . "

    def show_sym(title):
        print(f"\n{title}（行 = y 从 {args.y_max:+.3f} 到 {args.y_min:+.3f}，列 = x 从 "
              f"{args.x_min:+.3f} 到 {args.x_max:+.3f}）", flush=True)
        print("        " + "".join(f"{v:+7.3f}" for v in xs), flush=True)
        for iy in range(args.ny - 1, -1, -1):
            print(f"{ys[iy]:+.3f} |" + "".join(sym(iy, ix) for ix in range(args.nx)) + "|", flush=True)

    z0_m = out["z0"][:N_grid].reshape(args.ny, args.nx)
    show(z0_m, lambda v: f"{v:6.3f} ", "【推之前物体中心 z (m)；≈ref_z 才说明落桌成功】")
    show(pre_m, lambda v: f"{v:6.3f} ", "【EE 到位误差：预接触点 (m)，>0.03 ⇒ 没走到位】")
    show(dir_m, lambda v: f"{v:6.1f} ", "【方向差 (°)：实测位移 vs 命令方向】")
    show_sym("【符号】F 未落桌 | X 被推下桌 | o 没推动 | p 没到预接触点 | d 方向差>30° | "
             "w 推出有效区 | . 正常")

    ok = (~out["fell"]) & (out["disp"] >= 0.02) & (out["dir_err"] <= 30) \
        & (~out["off_table"]) & (out["pre_err"] <= 0.03) & (out["z0"] >= ref_z - 0.03)
    ok_g = ok[:N_grid]
    print(f"\n[汇总·扫描网格] 网格点数={N_grid}  可推(正常)={int(ok_g.sum())} ({ok_g.mean()*100:.1f}%)", flush=True)
    print(f"  没推动(|Δ|<2cm)={int((out['disp'][:N_grid]<0.02).sum())}  被推下桌={int(out['fell'][:N_grid].sum())}  "
          f"推出有效区={int(out['off_table'][:N_grid].sum())}  没到预接触点(>3cm)={int((out['pre_err'][:N_grid]>0.03).sum())}  "
          f"方向差>30°={int((out['dir_err'][:N_grid]>30).sum())}", flush=True)
    print(f"  位移 m: p10={np.percentile(out['disp'][:N_grid],10):.3f} med={np.median(out['disp'][:N_grid]):.3f} "
          f"p90={np.percentile(out['disp'][:N_grid],90):.3f} | 方向差°: med={np.median(out['dir_err'][:N_grid]):.1f} "
          f"p90={np.percentile(out['dir_err'][:N_grid],90):.1f} | EE 预接触误差 m: med={np.median(out['pre_err'][:N_grid]):.3f} "
          f"p90={np.percentile(out['pre_err'][:N_grid],90):.3f}", flush=True)

    def report_set(name, i0, i1):
        okk = ok[i0:i1]
        c2b = np.linalg.norm(extra_rel[i0 - N_grid:i1 - N_grid], axis=1)
        print(f"\n[{name}] 点数={i1-i0}  **可推(正常)={int(okk.sum())}/{i1-i0} ({okk.mean()*100:.1f}%)**", flush=True)
        print(f"  c2b m: min={c2b.min():.3f} p25={np.percentile(c2b,25):.3f} med={np.median(c2b):.3f} "
              f"p75={np.percentile(c2b,75):.3f} max={c2b.max():.3f}", flush=True)
        o = ~okk
        if o.any():
            reasons = {
                "没落桌": (out["z0"][i0:i1] < ref_z - 0.03),
                "被推下桌": out["fell"][i0:i1],
                "没推动": (out["disp"][i0:i1] < 0.02),
                "没到预接触点": (out["pre_err"][i0:i1] > 0.03),
                "方向差>30°": (out["dir_err"][i0:i1] > 30),
                "推出有效区": out["off_table"][i0:i1],
            }
            parts = "  ".join(f"{k}={int(v[o].sum())}" for k, v in reasons.items())
            print(f"  失败项分解（{int(o.sum())} 条）：{parts}", flush=True)
            print(f"  不可推点 c2b: med={np.median(c2b[o]):.3f} p90={np.percentile(c2b[o],90):.3f} max={c2b[o].max():.3f}", flush=True)
        return okk

    report_set("物理推·OOD 8×8 外圈", N_grid, N_grid + n_ring)
    report_set("物理推·标称 6×6 网格", N_grid + n_ring, N_grid + n_ring + n_nom)
    if n_extra:
        report_set(f"物理推·自定义点集 {Path(args.extra_npz).name}",
                   N_grid + n_ring + n_nom, N)

    try:
        scorer = tr.CapabilityScorer(str(Path(args.record_dir) / "capability" / cid / "capability.pt")
                                     if not args.cap_ckpt else args.cap_ckpt, dev)
        pool, _ = tr.load_pool(args.record_dir, args.carrot_idx, scorer, args.tau, True, dev)
        pc = pool["coord"][:, :2].detach().cpu().numpy() - base_xy[0].cpu().numpy()
        ix = np.clip(np.round((pc[:, 0] - xs[0]) / (xs[1] - xs[0])).astype(int), 0, args.nx - 1)
        iy = np.clip(np.round((pc[:, 1] - ys[0]) / (ys[1] - ys[0])).astype(int), 0, args.ny - 1)
        bad = ~ok[:N_grid].reshape(args.ny, args.nx)[iy, ix]
        print(f"\n[池交叉] 池={pool['n_pool']} 条  其物体中心落在不可推格的比例="
              f"{bad.mean()*100:.1f}%  （{int(bad.sum())} 条）", flush=True)
        inside = (pc[:, 0] >= args.x_min) & (pc[:, 0] <= args.x_max) & \
                 (pc[:, 1] >= args.y_min) & (pc[:, 1] <= args.y_max)
        print(f"  池物体中心落在扫描矩形内={inside.mean()*100:.1f}%", flush=True)
        np.savez(args.out + "_pool.npz", pool_coord=pc, bad=bad, inside=inside)
    except Exception as e:
        print(f"[池交叉] 跳过（{type(e).__name__}: {e}）", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out + ".npz", **out, xs=xs, ys=ys)
    print(f"\n[保存] {args.out}.npz", flush=True)


def run_reach(args: Args, unwrapped, dev, base_xy: torch.Tensor, ref_z: float):
    from mani_skill.utils.structs.pose import Pose

    arm_kin = unwrapped.agent.controller.controllers["arm"].kinematics
    init_qpos = torch.as_tensor(np.asarray(unwrapped.initial_qpos), device=dev, dtype=torch.float32)
    dof = int(init_qpos.shape[-1])
    to_base = unwrapped.agent.robot.pose.inv()
    bx, by = float(base_xy[0, 0]), float(base_xy[0, 1])
    base_w = np.array([bx, by], dtype=np.float64)
    if args.push_dir == "center":
        center = np.array([args.center_x, args.center_y], dtype=np.float64)
    else:
        center = base_w.copy()
    n = args.num_envs
    print(f"[reach] 推向=朝 {args.push_dir}  目标(world)=({center[0]:+.3f},{center[1]:+.3f})  push_clearance={args.push_clearance}  "
          f"reach_thresh={args.reach_thresh}  ik_seeds={args.ik_seeds}  ik_orient_samples={args.ik_orient_samples}",
          flush=True)

    xs = np.linspace(args.x_min, args.x_max, args.nx)
    ys = np.linspace(args.y_min, args.y_max, args.ny)
    YY, XX = np.meshgrid(ys, xs, indexing="ij")
    grid_w = np.stack([XX.ravel() + bx, YY.ravel() + by], axis=1)          # [N,2] world
    ood_off = (np.arange(args.n_ood) * 0.4 - 1.4) * args.ood_half          # {-1.4,−1.0,...,1.4}·0.075
    ring = [(i, j) for i in range(args.n_ood) for j in range(args.n_ood)
            if i in (0, args.n_ood - 1) or j in (0, args.n_ood - 1)]
    ood_w = np.array([[args.center_x + ood_off[i], args.center_y + ood_off[j]] for (i, j) in ring])

    def solve(pts_w: np.ndarray):
        M = pts_w.shape[0]
        bf = np.full(M, np.inf, dtype=np.float64)
        br = np.full(M, np.inf, dtype=np.float64)
        for s in range(0, M, n):
            chunk = pts_w[s:s + n]
            m = chunk.shape[0]
            pad = np.concatenate([chunk, np.repeat(chunk[-1:], n - m, axis=0)], 0) if m < n else chunk
            d = center[None, :] - pad
            nn = np.linalg.norm(d, axis=1, keepdims=True)
            u = d / np.where(nn < 1e-9, 1.0, nn)
            Pxy = pad - args.push_clearance * u
            Pw = np.concatenate([Pxy, np.full((n, 1), ref_z)], axis=1)       # [n,3] world
            Pw_t = torch.tensor(Pw, device=dev, dtype=torch.float32)
            Pb = (to_base * Pose.create_from_pq(p=Pw_t)).p.to(torch.float32)
            qd = (to_base * unwrapped.agent.tcp.pose).q.to(torch.float32)

            base_q0 = init_qpos.reshape(1, -1).repeat(n, 1)
            q0_list = [base_q0]
            gq = torch.Generator(device=dev)
            gq.manual_seed(int(args.seed) + 13)
            for _ in range(max(0, args.ik_seeds - 1)):
                jit = (torch.rand((n, dof), generator=gq, device=dev) - 0.5) * (2 * args.ik_jitter)
                q0_list.append(base_q0 + jit)

            oris = [qd]
            go = torch.Generator(device=dev)
            go.manual_seed(int(args.seed) + 7)
            for _ in range(max(0, args.ik_orient_samples - 1)):
                qq = torch.randn((n, 4), generator=go, device=dev)
                oris.append(qq / qq.norm(dim=1, keepdim=True))

            bfx = torch.full((n,), float("inf"), device=dev, dtype=torch.float32)
            bfr = torch.full((n,), float("inf"), device=dev, dtype=torch.float32)
            for oi, q_tgt in enumerate(oris):
                tgt = Pose.create_from_pq(p=Pb, q=q_tgt)
                for q0 in q0_list:
                    sol = arm_kin.compute_ik(tgt, q0, pos_only=False)
                    resid = (arm_kin.compute_fk(sol).p - Pb).norm(dim=1).to(torch.float32)
                    bfr = torch.minimum(bfr, resid)
                    if oi == 0:
                        bfx = torch.minimum(bfx, resid)
            bf[s:s + m] = bfx[:m].detach().cpu().numpy()
            br[s:s + m] = bfr[:m].detach().cpu().numpy()
        return bf, br

    bf_g, br_g = solve(grid_w)
    bf_o, br_o = solve(ood_w)
    rf_g = (br_g <= args.reach_thresh)
    ff_g = (bf_g <= args.reach_thresh)
    rf_o = (br_o <= args.reach_thresh)
    ff_o = (bf_o <= args.reach_thresh)
    c2b_g = np.linalg.norm(grid_w - base_w, axis=1)
    c2b_o = np.linalg.norm(ood_w - base_w, axis=1)

    rr = rf_g.reshape(args.ny, args.nx)
    fr = ff_g.reshape(args.ny, args.nx)
    print(f"\n【可达热力图】行 = y 从 {args.y_max:+.3f} 到 {args.y_min:+.3f}，列 = x 从 "
          f"{args.x_min:+.3f} 到 {args.x_max:+.3f}", flush=True)
    print("        " + "".join(f"{v:+7.3f}" for v in xs), flush=True)
    for iy in range(args.ny - 1, -1, -1):
        row = "".join("  . " if rr[iy, ix] else ("  f " if fr[iy, ix] else "  x ")
                      for ix in range(args.nx))
        print(f"{ys[iy]:+.3f} |{row}|", flush=True)
    print("  说明：'.'=自由朝向可达（不固定旋转）| 'f'=仅固定朝向可达 | 'x'=两口径都不可达", flush=True)

    free_reach = grid_w[rf_g]
    fix_reach = grid_w[ff_g]
    if free_reach.shape[0] > 0:
        mrf = c2b_g[rf_g].max()
        arg = int(np.argmax(c2b_g[rf_g]))
        print(f"\n[reach·采样网格] 自由朝向可达={int(rf_g.sum())}/{len(grid_w)} ({rf_g.mean()*100:.1f}%)  "
              f"固定朝向可达={int(ff_g.sum())}/{len(grid_w)} ({ff_g.mean()*100:.1f}%)", flush=True)
        print(f"  最大可推 c2b（自由朝向）={mrf:.4f} m @ world({free_reach[arg,0]:+.3f},{free_reach[arg,1]:+.3f})  "
              f"| 最大可推 c2b（固定朝向）={c2b_g[ff_g].max() if len(fix_reach) else float('nan'):.4f} m", flush=True)
        print(f"  可达 footprint（自由朝向，world x0,x1,y0,y1）="
              f"[{free_reach[:,0].min():+.3f},{free_reach[:,0].max():+.3f},"
              f"{free_reach[:,1].min():+.3f},{free_reach[:,1].max():+.3f}]", flush=True)
    else:
        print("\n[reach·采样网格] 自由朝向下无任何点可达（异常）", flush=True)

    print(f"\n[reach·OOD 外圈] 共 {len(ood_w)} 点（8×8 边界，world x,y ∈ "
          f"[{args.center_x-args.ood_half:.3f},{args.center_x+args.ood_half:.3f}] × "
          f"[{args.center_y-args.ood_half:.3f},{args.center_y+args.ood_half:.3f}]）", flush=True)
    print(f"  自由朝向可达={int(rf_o.sum())}/{len(ood_w)} ({rf_o.mean()*100:.1f}%)  "
          f"固定朝向可达={int(ff_o.sum())}/{len(ood_w)} ({ff_o.mean()*100:.1f}%)", flush=True)
    print(f"  OOD 外圈 c2b ∈ [{c2b_o.min():.4f},{c2b_o.max():.4f}] m", flush=True)
    print(f"  逐点（world_x, world_y, c2b, resid_fixed, resid_free, r_fixed, r_free）：", flush=True)
    order = np.argsort(c2b_o)[::-1]
    for i in order:
        print(f"    ({ood_w[i,0]:+.3f},{ood_w[i,1]:+.3f})  c2b={c2b_o[i]:.4f}  "
              f"resid_fix={bf_o[i]:.4f}  resid_free={br_o[i]:.4f}  "
              f"fix={int(ff_o[i])}  free={int(rf_o[i])}", flush=True)
    miss = ood_w[~rf_o]
    if len(miss):
        print(f"  [结论] 自由朝向下**未覆盖**的 OOD 外圈点 {len(miss)} 个 → NOT FULLY COVERED", flush=True)
    else:
        print(f"  [结论] 自由朝向下 OOD 外圈**完全覆盖** → FULLY COVERED", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out + ".npz",
             grid_w=grid_w, grid_resid_fixed=bf_g, grid_resid_free=br_g,
             grid_reach_fixed=ff_g, grid_reach_free=rf_g, grid_c2b=c2b_g,
             ood_w=ood_w, ood_resid_fixed=bf_o, ood_resid_free=br_o,
             ood_reach_fixed=ff_o, ood_reach_free=rf_o, ood_c2b=c2b_o,
             xs=xs, ys=ys, center=np.array([args.center_x, args.center_y]),
             base_w=base_w, ref_z=np.array([ref_z]))
    print(f"\n[保存] {args.out}.npz", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
