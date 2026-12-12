from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro


@dataclass
class Args:
    env_id: str = "PutOnPlateInScene25Main-v3"
    obj_set: str = "train"
    carrot_idx: int = 0
    record_dir: str = "dcap"
    episode_id: int = -1
    num_envs: int = 50
    seed: int = 0
    device: str = "cuda"
    episode_len: int = 100000

    x_min: float = -0.4427
    x_max: float = -0.181
    y_min: float = -0.3235
    y_max: float = 0.1735
    nx: int = 15
    ny: int = 26
    z_drop: float = 0.95
    settle_a: float = 0.5
    settle_b: float = 0.5
    settle_chunk: float = 0.5
    settle_max_iter: int = 20
    settle_lin_eps: float = 1e-3
    settle_ang_eps: float = 1e-2
    quat_sample: bool = True

    ee_step: float = 0.05
    rot_step: float = 0.25
    hover_height: float = 0.06
    hover_steps: int = 12
    descend_steps: int = 10
    close_steps: int = 10
    lift_steps: int = 8
    lift_height: float = 0.06
    grasp_z_offset: float = 0.0
    grasp_lift_eps: float = 0.02

    grasp_yaws_deg: str = "0,45,90,135,22.5,67.5,112.5,157.5"
    grasp_approach_pitch_deg: str = "0,20,-20"

    grasp_near_c2b: float = 0.30
    grasp_far_c2b: float = 0.40
    grasp_max_attempts_near: int = 0
    grasp_max_attempts_mid: int = 0
    grasp_max_attempts_far: int = 0

    out: str = "dcap/grasp_scan"
    verbose: bool = False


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


def drive_pose(unwrapped, target_w, q_tgt_base, n_steps, args, gripper_open, tol=2e-3):
    from mani_skill.utils.geometry.rotation_conversions import (
        quaternion_multiply, quaternion_invert, quaternion_to_matrix, matrix_to_euler_angles)

    import train_recover as tr

    B = target_w.shape[0]
    act_grip = torch.full((B, 1), 1.0 if gripper_open else -1.0,
                          device=target_w.device, dtype=torch.float32)
    q_tgt_base = q_tgt_base.to(torch.float32)
    for _ in range(int(n_steps)):
        p_w = unwrapped.agent.tcp.pose.p.to(torch.float32)
        err = tr.world_to_base(unwrapped, target_w) - tr.world_to_base(unwrapped, p_w)
        if float(err.norm(dim=1).max()) < tol:
            break
        d = torch.clamp(err, -args.ee_step, args.ee_step)
        q_cur = (unwrapped.agent.robot.pose.inv() * unwrapped.agent.tcp.pose).q.to(torch.float32)
        dq = quaternion_multiply(q_tgt_base, quaternion_invert(q_cur))
        euler = matrix_to_euler_angles(quaternion_to_matrix(dq), "XYZ")
        act_rot = torch.clamp(euler, -args.rot_step, args.rot_step)
        unwrapped.step(torch.cat([d, act_rot, act_grip], dim=1))


def gpu_sync_settle(unwrapped, carrot_actor, args):
    for _ in range(int(args.settle_max_iter)):
        unwrapped._settle(args.settle_chunk)
        v = carrot_actor.linear_velocity.to(torch.float32).norm(dim=1).max().item()
        w = carrot_actor.angular_velocity.to(torch.float32).norm(dim=1).max().item()
        if v < args.settle_lin_eps and w < args.settle_ang_eps:
            break


def grasp_attempt(unwrapped, carrot_actor, base_xy, q_home_w, yaw_rel_deg, pitch_deg,
                  args, dev):
    from mani_skill.utils.geometry.rotation_conversions import quaternion_multiply

    B = carrot_actor.pose.p.shape[0]
    c0 = carrot_actor.pose.p.to(torch.float32).clone()          # [B,3]
    rel = c0[:, :2] - base_xy
    rad_az = torch.atan2(rel[:, 1], rel[:, 0])
    heading = rad_az + float(np.deg2rad(yaw_rel_deg))
    pitch = float(np.deg2rad(pitch_deg))

    ap = torch.stack([
        float(np.sin(pitch)) * torch.cos(heading),
        float(np.sin(pitch)) * torch.sin(heading),
        torch.full_like(heading, -float(np.cos(pitch))),
    ], dim=1)                                                   # [B,3]

    perp_axis = torch.stack([-torch.sin(heading), torch.cos(heading),
                             torch.zeros_like(heading)], dim=1)
    q_home_w = q_home_w.to(torch.float32).reshape(1, 4).repeat(B, 1)
    half = 0.5 * heading
    qz = torch.stack([torch.cos(half), torch.zeros_like(half), torch.zeros_like(half),
                      torch.sin(half)], dim=1)
    q_tgt_world = quaternion_multiply(qz, q_home_w)
    if abs(pitch) > 1e-9:
        halfp = 0.5 * pitch
        qp = torch.cat([torch.full_like(perp_axis[:, :1], float(np.cos(halfp))),
                        perp_axis * float(np.sin(halfp))], dim=1)
        q_tgt_world = quaternion_multiply(qp, q_tgt_world)
    q_robot_inv = unwrapped.agent.robot.pose.inv().q.to(torch.float32)
    q_tgt_base = quaternion_multiply(q_robot_inv, q_tgt_world)

    z_obj = (c0[:, 2] + args.grasp_z_offset)
    gp = torch.cat([c0[:, :2], z_obj.unsqueeze(1)], dim=1)
    hover = gp - ap * args.hover_height

    drive_pose(unwrapped, hover, q_tgt_base, args.hover_steps, args, True)
    tcp_hover = unwrapped.agent.tcp.pose.p.to(torch.float32).clone()
    drive_pose(unwrapped, gp, q_tgt_base, args.descend_steps, args, True)
    tcp_grasp = unwrapped.agent.tcp.pose.p.to(torch.float32).clone()
    for _ in range(int(args.close_steps)):
        drive_pose(unwrapped, gp, q_tgt_base, 1, args, False)
    lift = gp - ap * args.lift_height
    drive_pose(unwrapped, lift, q_tgt_base, args.lift_steps, args, False)
    c1 = carrot_actor.pose.p.to(torch.float32)
    dz = (c1[:, 2] - c0[:, 2])
    return {
        "dz": dz,
        "ok": (dz > args.grasp_lift_eps),
        "hover_err": (tcp_hover - hover).norm(dim=1),
        "grasp_err": (tcp_grasp - gp).norm(dim=1),
    }


def main():
    args = tyro.cli(Args)
    import random

    import torch

    import simpler_env
    from simpler_env.env.simpler_wrapper import SimlerWrapper
    import train_recover as tr

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    xs = np.linspace(args.x_min, args.x_max, args.nx)
    ys = np.linspace(args.y_min, args.y_max, args.ny)
    YY, XX = np.meshgrid(ys, xs, indexing="ij")
    grid_rel = np.stack([XX.ravel(), YY.ravel()], axis=1)
    N = grid_rel.shape[0]
    c2b_grid = np.linalg.norm(grid_rel, axis=1)

    yaws = _parse_floats(args.grasp_yaws_deg)
    pitches = _parse_floats(args.grasp_approach_pitch_deg)
    angles = [(y, p) for p in pitches for y in yaws]
    n_ang = len(angles)
    print(f"[grasp] grid {args.nx}x{args.ny}={N} 点  c2b∈[{c2b_grid.min():.3f},{c2b_grid.max():.3f}]  "
          f"angles={n_ang} (yaws={yaws} × pitch={pitches})", flush=True)

    _raw_att = np.where(
        c2b_grid < args.grasp_near_c2b, args.grasp_max_attempts_near,
        np.where(c2b_grid > args.grasp_far_c2b, args.grasp_max_attempts_far,
                 args.grasp_max_attempts_mid)).astype(int)
    _raw_att = np.where(_raw_att <= 0, n_ang, _raw_att)
    n_attempts = np.clip(_raw_att, 1, n_ang)

    args.num_envs = int(min(args.num_envs, N))
    wrapper = SimlerWrapper(args, unnorm_state=None)
    env = wrapper.env
    unwrapped = env.unwrapped
    try:
        unwrapped.agent.controller.controllers["arm"].config.use_target = False
    except Exception:
        pass

    cid = f"carrot_{args.carrot_idx:02d}"
    eid = args.episode_id if args.episode_id >= 0 else _read_episode_id(
        Path(args.record_dir) / "step1" / cid / "stats.yaml", fallback=args.carrot_idx)

    n = args.num_envs
    unwrapped.reset(options={"obj_set": args.obj_set,
                             "episode_id": torch.full((n,), int(eid), dtype=torch.long, device=dev)})
    unwrapped._settle(1.0)
    carrot_actor = unwrapped.objs_carrot[unwrapped.source_obj_name]
    plate_actor = unwrapped.objs_plate[unwrapped.target_obj_name]
    base_xy = torch.tensor([[unwrapped.agent.robot.pose.p[0, 0].item(),
                             unwrapped.agent.robot.pose.p[0, 1].item()]], device=dev, dtype=torch.float32)
    tr.snap_home(unwrapped, args.settle_a, args.settle_b)
    ref_z = float(carrot_actor.pose.p[0, 2].item())
    q_home_w = unwrapped.agent.tcp.pose.q.to(torch.float32)[0].clone()
    print(f"[env] carrot={unwrapped.source_obj_name} plate={unwrapped.target_obj_name} "
          f"episode_id={eid} base_xy={base_xy[0].tolist()} ref_z(carrot)={ref_z:.4f} "
          f"q_home_w={[round(float(v),3) for v in q_home_w]}", flush=True)

    qc = np.asarray(unwrapped.quat_configs)
    if qc.ndim == 3:
        train_quats = qc[:, 0, :].astype(np.float32)               # [l2,4]
    elif qc.ndim == 2 and qc.shape[1] == 4:
        train_quats = qc.astype(np.float32)
    else:
        raise RuntimeError(f"unexpected quat_configs shape {qc.shape}")
    l2 = train_quats.shape[0]
    print(f"[env] train 朝向档数 l2={l2}  quats={np.round(train_quats,3).tolist()}", flush=True)

    qid = np.zeros(N, dtype=np.int64)
    if args.quat_sample:
        rq = np.random.RandomState(int(args.seed * 100003 + 7919))
        qid = rq.randint(0, l2, size=N)

    def place_carrot(wxy: torch.Tensor, qid_b: torch.Tensor):
        from mani_skill.utils.structs.pose import Pose
        p = carrot_actor.pose.p.clone().to(torch.float32)
        p[:, 0] = wxy[:, 0]
        p[:, 1] = wxy[:, 1]
        p[:, 2] = args.z_drop
        q = torch.tensor(train_quats, device=dev, dtype=torch.float32)[qid_b]
        carrot_actor.set_pose(Pose.create_from_pq(p=p, q=q))

    succeeded = np.zeros(N, dtype=bool)
    attempt_used = np.zeros(N, dtype=int)
    first_ok_angle = np.full(N, -1, dtype=int)
    off_table = np.zeros(N, dtype=bool)
    dz_log = np.full((N, n_ang), np.nan, dtype=np.float64)
    act_rel = np.full((N, 2), np.nan, dtype=np.float64)
    act_z = np.full(N, np.nan, dtype=np.float64)
    act_rel_att = np.full((N, n_ang, 2), np.nan, dtype=np.float64)
    base_np = base_xy[0].detach().cpu().numpy().astype(np.float64)

    def run_round(a: int):
        todo = np.where((~succeeded) & (~off_table) & (n_attempts > a))[0]
        if todo.size == 0:
            return
        for s in range(0, todo.size, n):
            idx = todo[s:s + n]
            m = idx.size
            idx_pad = np.concatenate([idx, np.repeat(idx[-1:], n - m)]) if m < n else idx
            rel_tgt = np.where(np.isnan(act_rel[idx_pad, 0])[:, None],
                               grid_rel[idx_pad], act_rel[idx_pad])
            rel_b = torch.tensor(rel_tgt, device=dev, dtype=torch.float32)
            wxy = rel_b + base_xy
            qid_b = torch.tensor(qid[idx_pad], device=dev, dtype=torch.long)
            place_carrot(wxy, qid_b)
            tr.snap_home(unwrapped, args.settle_a, args.settle_b)
            gpu_sync_settle(unwrapped, carrot_actor, args)
            p_set = carrot_actor.pose.p.to(torch.float32)
            z0 = p_set[:, 2]
            xy_set = (p_set[:, :2] - base_xy).detach().cpu().numpy().astype(np.float64)
            on_table = (z0 > ref_z - 0.03)
            yaw, pitch = angles[int(a)]
            info = grasp_attempt(unwrapped, carrot_actor, base_xy, q_home_w, yaw, pitch, args, dev)
            dz = info["dz"].detach().cpu().numpy()
            ok = info["ok"].detach().cpu().numpy().astype(bool)
            he = info["hover_err"].detach().cpu().numpy()
            ge = info["grasp_err"].detach().cpu().numpy()
            ot = on_table.detach().cpu().numpy().astype(bool)
            for j in range(m):
                i = idx[j]
                act_rel_att[i, a, :] = xy_set[j]
                if np.isnan(act_rel[i, 0]):
                    act_rel[i] = xy_set[j]
                    act_z[i] = float(z0[j].item())
                if not ot[j]:
                    off_table[i] = True
                    continue
                dz_log[i, a] = dz[j]
                attempt_used[i] += 1
                if ok[j] and not succeeded[i]:
                    succeeded[i] = True
                    first_ok_angle[i] = a
                if args.verbose:
                    print(f"    pt{i:3d} rel=({grid_rel[i,0]:+.3f},{grid_rel[i,1]:+.3f}) "
                          f"c2b={c2b_grid[i]:.3f} qid={qid[i]} yaw={yaw:+.0f} "
                          f"dz={dz[j]:+.4f} hover_err={he[j]:.3f} grasp_err={ge[j]:.3f} "
                          f"ok={int(ok[j])}", flush=True)
        print(f"[grasp] round a={a} angle(yaw={angles[a][0]},pitch={angles[a][1]})  "
              f"tested {todo.size} 点  累计可抓={int(succeeded.sum())}/{N}  "
              f"无效(落桌失败)={int(off_table.sum())}", flush=True)

    for a in range(n_ang):
        run_round(a)
    tr.snap_home(unwrapped, args.settle_a, args.settle_b)

    # ==================================================================================
    # ==================================================================================
    act_c2b = np.linalg.norm(act_rel, axis=1)
    drift = act_rel - grid_rel
    drift_n = np.linalg.norm(drift, axis=1)
    fin = np.isfinite(drift_n)

    ix = np.abs(xs[None, :] - act_rel[:, 0:1]).argmin(axis=1)
    iy = np.abs(ys[None, :] - act_rel[:, 1:2]).argmin(axis=1)
    has = np.zeros((args.ny, args.nx), dtype=bool)
    ysuc = np.zeros((args.ny, args.nx), dtype=bool)
    yoob = np.zeros((args.ny, args.nx), dtype=bool)
    for i in range(N):
        if not np.isfinite(act_rel[i, 0]):
            continue
        c, r = int(ix[i]), int(iy[i])
        has[r, c] = True
        ysuc[r, c] |= bool(succeeded[i])
        yoob[r, c] |= bool(off_table[i])
    print(f"\n【可抓热力图（按落桌实测 xy 归格）】行 = y 从 {args.y_max:+.3f} 到 "
          f"{args.y_min:+.3f}，列 = x 从 {args.x_min:+.3f} 到 {args.x_max:+.3f}", flush=True)
    print("        " + "".join(f"{v:+7.3f}" for v in xs), flush=True)
    for r in range(args.ny - 1, -1, -1):
        row = "".join(("  Y " if ysuc[r, c] else ("  x " if yoob[r, c]
                       else ("  . " if has[r, c] else "    ")))
                      for c in range(args.nx))
        print(f"{ys[r]:+.3f} |{row}|", flush=True)
    print("  Y=可抓 | .=不可抓 | x=落桌无效(滑出桌沿) | 空白=该格无样本", flush=True)

    gcell = act_rel[succeeded & np.isfinite(act_rel[:, 0])]
    footprint = ([round(float(gcell[:, 0].min()), 4), round(float(gcell[:, 0].max()), 4),
                  round(float(gcell[:, 1].min()), 4), round(float(gcell[:, 1].max()), 4)]
                 if gcell.shape[0] else None)
    valid = ~off_table

    def bandrate(lo, hi):
        m = (act_c2b >= lo) & (act_c2b < hi) & valid
        n_invalid = int(((act_c2b >= lo) & (act_c2b < hi) & off_table).sum())
        return (float(succeeded[m].mean()) if m.any() else float("nan"), int(m.sum()),
                int(succeeded[m].sum()), n_invalid)
    br = {f"[{lo},{hi})": bandrate(lo, hi)
          for lo, hi in [(0.0, args.grasp_near_c2b), (args.grasp_near_c2b, args.grasp_far_c2b),
                         (args.grasp_far_c2b, 9.9)]}
    print(f"\n[汇总] 可抓 {int(succeeded.sum())}/{N} ({succeeded.mean()*100:.1f}%)  "
          f"落桌无效={int(off_table.sum())}  footprint(实测, base 相对 x0,x1,y0,y1)={footprint}", flush=True)
    print(f"  [漂移] 落定后相对名义网格点：mean={drift_n[fin].mean()*1000:.1f}mm  "
          f"p95={np.percentile(drift_n[fin], 95)*1000:.1f}mm  max={drift_n[fin].max()*1000:.1f}mm", flush=True)
    for k, (rate, cnt, succ, nbad) in br.items():
        print(f"  c2b {k}: 可抓率={rate*100:.1f}%  ({succ}/{cnt} 有效; 另 {nbad} 落桌无效)", flush=True)
    ok_angles = first_ok_angle[first_ok_angle >= 0]
    if ok_angles.size:
        uniq, cnts = np.unique(ok_angles, return_counts=True)
        print("  首次命中的角度(下标:yaw,pitch)→点数: " +
              "  ".join(f"{int(u)}:({angles[int(u)][0]},{angles[int(u)][1]})={int(c)}"
                        for u, c in zip(uniq, cnts)), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out) + ".npz",
             px=grid_rel[:, 0] + float(base_xy[0, 0]),
             py=grid_rel[:, 1] + float(base_xy[0, 1]),
             rel_x=grid_rel[:, 0], rel_y=grid_rel[:, 1],
             c2b=c2b_grid,
             act_rel_x=act_rel[:, 0], act_rel_y=act_rel[:, 1],
             act_c2b=act_c2b, act_z=act_z,
             drift_x=drift[:, 0], drift_y=drift[:, 1], drift_n=drift_n,
             act_rel_att=act_rel_att,
             quat_id=qid, succeeded=succeeded, off_table=off_table,
             attempt_used=attempt_used, first_ok_angle=first_ok_angle,
             dz=dz_log, n_attempts=n_attempts,
             xs=xs, ys=ys, base_w=base_xy[0].cpu().numpy(), ref_z=np.array([ref_z]),
             angles=np.array(angles, dtype=np.float64))
    import yaml
    stats = {
        "mode": "grasp_scan",
        "coord_frame": "analysis 用 act_*（落桌实测 xy）；rel_* 为摆放前名义网格点",
        "env_id": args.env_id, "obj_set": args.obj_set, "episode_id": int(eid),
        "grid": dict(nx=args.nx, ny=args.ny, x_min=args.x_min, x_max=args.x_max,
                     y_min=args.y_min, y_max=args.y_max),
        "grasp_yaws_deg": yaws, "grasp_approach_pitch_deg": pitches,
        "grasp_lift_eps": args.grasp_lift_eps,
        "settle": dict(z_drop=args.z_drop, settle_a=args.settle_a, settle_b=args.settle_b,
                       settle_chunk=args.settle_chunk, settle_max_iter=args.settle_max_iter,
                       settle_lin_eps=args.settle_lin_eps, settle_ang_eps=args.settle_ang_eps),
        "bands": dict(near_c2b=args.grasp_near_c2b, far_c2b=args.grasp_far_c2b,
                      max_attempts_near=int(n_attempts[c2b_grid < args.grasp_near_c2b].max())
                      if (c2b_grid < args.grasp_near_c2b).any() else n_ang,
                      max_attempts_mid=int(n_attempts[(c2b_grid >= args.grasp_near_c2b)
                                                      & (c2b_grid <= args.grasp_far_c2b)].max())
                      if ((c2b_grid >= args.grasp_near_c2b)
                          & (c2b_grid <= args.grasp_far_c2b)).any() else n_ang,
                      max_attempts_far=int(n_attempts[c2b_grid > args.grasp_far_c2b].max())
                      if (c2b_grid > args.grasp_far_c2b).any() else n_ang),
        "n_graspable": int(succeeded.sum()), "n_total": int(N),
        "n_off_table_invalid": int(off_table.sum()),
        "drift_mm": dict(mean=float(drift_n[fin].mean() * 1000),
                         p95=float(np.percentile(drift_n[fin], 95) * 1000),
                         max=float(drift_n[fin].max() * 1000)),
        "footprint_graspable_base_rel": footprint,
        "band_grasp_rate": {k: dict(rate=v[0], n=v[1], succ=v[2], n_off_table=v[3])
                            for k, v in br.items()},
    }
    with open(str(out) + ".yaml", "w") as f:
        yaml.dump(stats, f, default_flow_style=False, sort_keys=False)
    print(f"\n[保存] {out}.npz  {out}.yaml", flush=True)


if __name__ == "__main__":
    main()
