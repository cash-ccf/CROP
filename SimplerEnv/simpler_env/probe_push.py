import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import tyro

import train_recover as tr


@dataclass
class Args:
    env_id: str = "PutOnPlateInScene25Main-v3"
    carrot_idx: int = 0
    record_dir: str = "dcap"
    tau: float = 0.7
    cap_ckpt: str = ""
    filter_valid: bool = True
    episode_id: int = -1

    pool_index: int = 0
    num_envs: int = 1
    axis_test: bool = True
    axis_steps: int = 6
    axis_step: float = 0.05
    use_target: bool = False

    theta_deg: Optional[float] = None
    L: Optional[float] = None

    L_min: float = 0.09
    L_max: float = 0.30
    ee_step: float = 0.05
    approach_steps: int = 12
    push_steps: int = 12
    lift_steps: int = 4
    lift_height: float = 0.06
    push_clearance: float = 0.10
    push_approach_height: float = 0.06
    push_z_offset: float = 0.0
    gripper_open_push: bool = False
    descend_steps: int = 8
    mode: str = "push"                    # push | grasp
    pool_indices: str = "0"
    grasp_z_offsets: str = "0.0"
    grasp_clearance_z: float = 0.06
    close_steps: int = 10
    move_steps: int = 10
    settle_a: float = 0.5
    settle_b: float = 0.5

    x_min: float = -0.4427
    x_max: float = -0.181
    y_min: float = -0.3235
    y_max: float = 0.1735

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
    obj_set: str = "train"
    infer_batch: int = 4
    episode_len: int = 100000

    device: str = "cuda"
    seed: int = 0


def fmt(t) -> str:
    if torch.is_tensor(t):
        t = t.detach().float().cpu()
    return "(" + ", ".join(f"{v:+.3f}" for v in np.asarray(t).ravel()) + ")"


def drive_step(unwrapped, target: torch.Tensor, max_step: float, gripper_open: bool = True):
    B = target.shape[0]
    p = unwrapped.agent.tcp.pose.p.to(torch.float32)
    d = torch.clamp(tr.world_to_base(unwrapped, target) - tr.world_to_base(unwrapped, p),
                    -max_step, max_step)
    act = torch.cat([
        d,
        torch.zeros(B, 3, device=d.device),
        torch.full((B, 1), 1.0 if gripper_open else -1.0, device=d.device),
    ], dim=1)
    unwrapped.step(act)
    return unwrapped.agent.tcp.pose.p.to(torch.float32)


@torch.no_grad()
def c_at_live(unwrapped, scorer, policy, base_vla, instruction, text_vec, carrot_actor, plate_actor):
    rgb = tr.render_rgb(unwrapped)
    img = tr.resize224(rgb)
    emb = tr.encode_image(policy, base_vla, img, instruction, infer_batch=img.shape[0])
    coord = torch.stack([carrot_actor.pose.p[:, 0], carrot_actor.pose.p[:, 1],
                         plate_actor.pose.p[:, 0], plate_actor.pose.p[:, 1]], dim=1).float()
    txt = text_vec.expand(coord.shape[0], -1) if text_vec is not None else None
    return scorer(txt, emb), coord, emb


def _reset_to_state(unwrapped, state, idx):
    unwrapped.set_state(state, env_idx=idx)
    ctrl = unwrapped.agent.controller
    ctrl.reset()
    for c in ctrl.controllers.values():
        c.set_drive_targets(c.qpos)
    tr.gpu_sync(unwrapped)


def _horiz_angle(a, b) -> float:
    a = a.clone().reshape(-1)[:2].float(); b = b.clone().reshape(-1)[:2].float()
    na, nb = float(a.norm()), float(b.norm())
    if na < 1e-6 or nb < 1e-6:
        return float("nan")
    cos = float((a / na) @ (b / nb))
    return float(np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0))))


def run_grasp(unwrapped, args, scorer, policy, base_vla, instruction, text_vec,
              carrot_actor, plate_actor, pool, idx, dev):
    zoffs = [float(s) for s in args.grasp_z_offsets.split(",") if s.strip()]
    ps = [int(s) for s in args.pool_indices.split(",") if s.strip()]
    for pi_raw in ps:
        pi = int(np.clip(pi_raw, 0, pool["n_pool"] - 1))
        for zoff in zoffs:
            _reset_to_state(unwrapped, pool["states"][pi:pi + 1], idx)
            carrot0 = carrot_actor.pose.p.to(torch.float32).clone()
            plate0 = plate_actor.pose.p.to(torch.float32).clone()
            tcp0 = unwrapped.agent.tcp.pose.p.to(torch.float32).clone()
            f1 = unwrapped.agent.finger1_link.pose.p.to(torch.float32)[0]
            f2 = unwrapped.agent.finger2_link.pose.p.to(torch.float32)[0]
            Mc = carrot_actor.pose.to_transformation_matrix()[0]
            Mf = unwrapped.agent.finger1_link.pose.to_transformation_matrix()[0]
            ang = _horiz_angle(Mc[:3, 0].to(torch.float32), Mf[:3, 1].to(torch.float32))
            c0, _, _ = c_at_live(unwrapped, scorer, policy, base_vla, instruction,
                                 text_vec, carrot_actor, plate_actor)
            print(f"\n========== pool#{pi}  zoff={zoff:+.3f} ==========", flush=True)
            print(f"  home: tcp={fmt(tcp0[0])} f1z-tcpz={float(f1[2]-tcp0[0,2]):+.3f} "
                  f"f2z-tcpz={float(f2[2]-tcp0[0,2]):+.3f}", flush=True)
            print(f"  carrot={fmt(carrot0[0])} plate={fmt(plate0[0])} "
                  f"闭合轴·长轴夹角={ang:.1f}°（90° 最佳）", flush=True)

            z_top = float(carrot0[0, 2]) + args.grasp_clearance_z
            gz = float(carrot0[0, 2]) + zoff
            hi = torch.tensor([[float(carrot0[0, 0]), float(carrot0[0, 1]), z_top]], device=dev)
            gp = torch.tensor([[float(carrot0[0, 0]), float(carrot0[0, 1]), gz]], device=dev)

            print("  -- A 到物体正上方 --", flush=True)
            for _ in range(args.approach_steps):
                tcp = drive_step(unwrapped, hi, args.ee_step, True)
            print(f"     |tcp-hi|={float((tcp-hi).norm()):.3f}", flush=True)

            print("  -- B 垂直下降到抓取高度 --", flush=True)
            for _ in range(args.descend_steps):
                tcp = drive_step(unwrapped, gp, args.ee_step, True)
            f1 = unwrapped.agent.finger1_link.pose.p.to(torch.float32)[0]
            cp = carrot_actor.pose.p.to(torch.float32)
            print(f"     |tcp-gp|={float((tcp-gp).norm()):.3f} tcp={fmt(tcp[0])} "
                  f"f1z={float(f1[2]):.3f} carrot={fmt(cp[0])} "
                  f"disp_xy={float((cp[0,:2]-carrot0[0,:2]).norm()):.3f}", flush=True)

            print("  -- C 闭爪（保持位置）--", flush=True)
            for _ in range(args.close_steps):
                drive_step(unwrapped, gp, args.ee_step, False)
            cp = carrot_actor.pose.p.to(torch.float32)
            gq = unwrapped.agent.controller.controllers["gripper"].qpos
            print(f"     gripper_qpos={fmt(gq[0] if gq.dim() > 1 else gq)} "
                  f"carrot={fmt(cp[0])} Δz={float(cp[0,2]-carrot0[0,2]):+.3f}", flush=True)

            print("  -- D 抬起（关键判据：物体 z 是否跟随）--", flush=True)
            lift = gp.clone(); lift[0, 2] += args.lift_height
            for _ in range(args.lift_steps):
                drive_step(unwrapped, lift, args.ee_step, False)
            cp_lift = carrot_actor.pose.p.to(torch.float32)
            dz = float(cp_lift[0, 2] - carrot0[0, 2])
            print(f"     carrot={fmt(cp_lift[0])} Δz={dz:+.3f} "
                  f"Δxy={float((cp_lift[0,:2]-carrot0[0,:2]).norm()):.3f} ⇒ "
                  f"{'抓住(lifted)' if dz > 0.01 else '未抓住'}", flush=True)

            print("  -- E 平移到盘子上方 --", flush=True)
            tgt = torch.tensor([[float(plate0[0, 0]), float(plate0[0, 1]), float(lift[0, 2])]],
                               device=dev)
            for _ in range(args.move_steps):
                drive_step(unwrapped, tgt, args.ee_step, False)
            cp_mv = carrot_actor.pose.p.to(torch.float32)
            print(f"     carrot={fmt(cp_mv[0])} 跟手位移="
                  f"{float((cp_mv[0,:2]-cp_lift[0,:2]).norm()):.3f}", flush=True)

            print("  -- F 放下（下降 + 松爪 + 撤）--", flush=True)
            down = tgt.clone(); down[0, 2] = gz
            for _ in range(args.descend_steps):
                drive_step(unwrapped, down, args.ee_step, False)
            for _ in range(args.close_steps):
                drive_step(unwrapped, down, args.ee_step, True)
            up = down.clone(); up[0, 2] += args.lift_height
            for _ in range(args.lift_steps):
                drive_step(unwrapped, up, args.ee_step, True)

            tr.snap_home(unwrapped, args.settle_a, args.settle_b)
            carrot1 = carrot_actor.pose.p.to(torch.float32)
            plate1 = plate_actor.pose.p.to(torch.float32)
            c1, _, _ = c_at_live(unwrapped, scorer, policy, base_vla, instruction,
                                 text_vec, carrot_actor, plate_actor)
            print(f"  [result] carrot {fmt(carrot0[0])} → {fmt(carrot1[0])}  "
                  f"总位移={float((carrot1[0,:2]-carrot0[0,:2]).norm()):.3f}  "
                  f"plate位移={float((plate1[0,:2]-plate0[0,:2]).norm()):.3f}", flush=True)
            print(f"           C {c0.item():.4f} → {c1.item():.4f}  "
                  f"ΔC={c1.item()-c0.item():+.4f}", flush=True)


def main(args: Args):
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cid = f"carrot_{args.carrot_idx:02d}"

    cap_ckpt = args.cap_ckpt or str(Path(args.record_dir) / "capability" / cid / "capability.pt")
    scorer = tr.CapabilityScorer(cap_ckpt, dev)
    pool, _ = tr.load_pool(args.record_dir, args.carrot_idx, scorer, args.tau,
                           args.filter_valid, dev)
    pi = int(np.clip(args.pool_index, 0, pool["n_pool"] - 1))

    env, policy, base_vla = tr.build_env(args, device_ordinal=0)
    unwrapped = env.unwrapped
    for p in base_vla.parameters():
        p.requires_grad_(False)

    arm_ctrl = unwrapped.agent.controller.controllers["arm"]
    arm_ctrl.config.use_target = bool(args.use_target)
    print(f"[ctrl] arm use_target={arm_ctrl.config.use_target} frame={arm_ctrl.config.frame} "
          f"use_delta={arm_ctrl.config.use_delta} normalize_action={arm_ctrl.config.normalize_action} "
          f"interpolate={arm_ctrl.config.interpolate}", flush=True)

    eid = args.episode_id if args.episode_id >= 0 else tr.read_episode_id(
        Path(args.record_dir) / "step1" / cid / "stats.yaml", fallback=args.carrot_idx)
    unwrapped.reset(options={"obj_set": args.obj_set,
                             "episode_id": torch.full((args.num_envs,), int(eid),
                                                      dtype=torch.long, device=dev)})
    unwrapped._settle(1.0)
    instruction = unwrapped.get_language_instruction()[0]
    base_xy = torch.tensor([[unwrapped.agent.robot.pose.p[0, 0].item(),
                             unwrapped.agent.robot.pose.p[0, 1].item()]], device=dev)
    carrot_actor = unwrapped.objs_carrot[unwrapped.source_obj_name]
    plate_actor = unwrapped.objs_plate[unwrapped.target_obj_name]
    ref_z = torch.tensor([[carrot_actor.pose.p[0, 2].item(), plate_actor.pose.p[0, 2].item()]],
                         device=dev)
    text_vec = tr.encode_text(policy, base_vla, instruction, dev)
    print(f"[env] instruction='{instruction}' base_xy={base_xy.tolist()} "
          f"ref_z={ref_z.tolist()}", flush=True)
    print(f"      robot base p={fmt(unwrapped.agent.robot.pose.p[0])} "
          f"q={fmt(unwrapped.agent.robot.pose.q[0])}", flush=True)

    idx = torch.zeros(1, dtype=torch.long, device=dev)
    unwrapped.set_state(pool["states"][pi:pi + 1], env_idx=idx)
    tr.gpu_sync(unwrapped)
    print(f"[dbg] qpos after reset      ={fmt(unwrapped.agent.controller.controllers['arm'].articulation.get_qpos().to(torch.float32)[0])}", flush=True)
    tcp0 = unwrapped.agent.tcp.pose.p.to(torch.float32)
    carrot0 = carrot_actor.pose.p.to(torch.float32)
    plate0 = plate_actor.pose.p.to(torch.float32)
    c0_live, coord0, _ = c_at_live(unwrapped, scorer, policy, base_vla, instruction,
                                   text_vec, carrot_actor, plate_actor)
    c_pool = float(pool["p"][pi])
    print(f"[state] pool#{pi}  pool_C={c_pool:.4f}  live_C={c0_live.item():.4f}  "
          f"(应基本一致)", flush=True)
    print(f"        pool_coord={fmt(pool['coord'][pi])}", flush=True)
    print(f"        live_coord={fmt(coord0[0])}", flush=True)
    print(f"        carrot_p={fmt(carrot0[0])} plate_p={fmt(plate0[0])} "
          f"tcp(home)={fmt(tcp0[0])}", flush=True)

    if args.axis_test and args.mode == "push":
        n, mag = args.axis_steps, args.axis_step
        print(f"-- 动作坐标系自检（连续 {n} 步 恒定 cmd Δ={mag} 单轴 → 净 Δtcp；use_target="
              f"{arm_ctrl.config.use_target}）--", flush=True)
        M = np.zeros((3, 3))
        for a in range(3):
            tr.snap_home(unwrapped, args.settle_a, args.settle_b)
            p0 = unwrapped.agent.tcp.pose.p.to(torch.float32).clone()
            d = torch.zeros(1, 3, device=dev); d[0, a] = mag
            act = torch.cat([d, torch.zeros(1, 3, device=dev), torch.ones(1, 1, device=dev)], dim=1)
            for _ in range(n):
                unwrapped.step(act)
            dp = (unwrapped.agent.tcp.pose.p.to(torch.float32) - p0)[0]
            M[a] = dp.detach().cpu().numpy()
            print(f"  cmd {'xyz'[a]}=+{mag}×{n} → 净 Δtcp={fmt(dp)}", flush=True)
        print(f"  归一化（每 1.0 命令 → 世界位移；理想 = 单位阵）：", flush=True)
        for a in range(3):
            row = M[a] / (mag * n)
            print(f"    cmd {'xyz'[a]}: wx={row[0]:+.2f} wy={row[1]:+.2f} wz={row[2]:+.2f}", flush=True)
        unwrapped.set_state(pool["states"][pi:pi + 1], env_idx=idx)
        tr.gpu_sync(unwrapped)
        tcp0 = unwrapped.agent.tcp.pose.p.to(torch.float32).clone()
        carrot0 = carrot_actor.pose.p.to(torch.float32).clone()
        plate0 = plate_actor.pose.p.to(torch.float32).clone()

    if args.mode == "grasp":
        run_grasp(unwrapped, args, scorer, policy, base_vla, instruction, text_vec,
                  carrot_actor, plate_actor, pool, idx, dev)
        return

    if args.theta_deg is None:
        theta = torch.atan2(plate0[0, 1] - carrot0[0, 1], plate0[0, 0] - carrot0[0, 0]).view(1)
    else:
        theta = torch.full((1,), float(np.deg2rad(args.theta_deg)), device=dev)
    L = torch.full((1,), args.L if args.L is not None else args.L_max, device=dev)
    body_p = carrot0.clone()
    L_cl = tr.clamp_push_len(body_p[:, :2], base_xy, theta, L, args)

    u3 = torch.stack([torch.cos(theta), torch.sin(theta), torch.zeros_like(theta)], dim=1)
    z_obj = (body_p[:, 2] + args.push_z_offset).unsqueeze(1)
    pre_xy = body_p[:, :2] - args.push_clearance * u3[:, :2]
    pre = torch.cat([pre_xy, z_obj], dim=1)
    tip = torch.cat([pre_xy + L_cl.unsqueeze(1) * u3[:, :2], z_obj], dim=1)
    gopen = args.gripper_open_push

    print(f"[push] θ={np.rad2deg(theta.item()):+.1f}°  L={L.item():.3f} → 钳制后 L={L_cl.item():.3f} m"
          f"  夹爪={'张开' if gopen else '闭拢'}", flush=True)
    print(f"       z: 物体中心={body_p[0,2]:.3f}  推点z(push_z_offset={args.push_z_offset:+.3f})={z_obj[0,0]:.3f}  "
          f"home TCP z={tcp0[0,2]:.3f}", flush=True)
    print(f"       pre={fmt(pre[0])}  tip={fmt(tip[0])}", flush=True)
    print(f"       三维距离: home→pre={float((pre-tcp0).norm()):.3f} m "
          f"(budget={args.approach_steps*args.ee_step:.3f} m)  "
          f"pre→tip={float((tip-pre).norm()):.3f} m (budget={args.push_steps*args.ee_step:.3f} m)",
          flush=True)

    z_high = torch.maximum(tcp0[:, 2], pre[:, 2] + args.push_approach_height)
    pre_high = torch.cat([pre_xy, z_high.unsqueeze(1)], dim=1)
    print(f"-- ① 高处水平接近（z=max(当前, 物体上方+{args.push_approach_height:.3f})={z_high[0]:.3f}）--",
          flush=True)
    for i in range(args.approach_steps):
        tcp = drive_step(unwrapped, pre_high, args.ee_step, gopen)
        cp = carrot_actor.pose.p.to(torch.float32)
        print(f"  ①{i:2d}: |tcp-高|={float((tcp-pre_high).norm()):.3f} tcp={fmt(tcp[0])} "
              f"carrot={fmt(cp[0])} disp={float((cp[0,:2]-carrot0[0,:2]).norm()):.3f}", flush=True)

    print("-- ② 竖直下压到物体中心高度 --", flush=True)
    for i in range(args.descend_steps):
        tcp = drive_step(unwrapped, pre, args.ee_step, gopen)
        cp = carrot_actor.pose.p.to(torch.float32)
        f1z = float(unwrapped.agent.finger1_link.pose.p[0, 2])
        print(f"  ②{i:2d}: |tcp-pre|={float((tcp-pre).norm()):.3f} tcp={fmt(tcp[0])} "
              f"f1z={f1z:.3f}(f1-tcp={f1z-float(tcp[0,2]):+.3f}) carrot={fmt(cp[0])} "
              f"disp={float((cp[0,:2]-carrot0[0,:2]).norm()):.3f}", flush=True)

    print("-- ③ 沿 θ 水平前推 --", flush=True)
    for i in range(args.push_steps):
        tcp = drive_step(unwrapped, tip, args.ee_step, gopen)
        cp = carrot_actor.pose.p.to(torch.float32)
        f1z = float(unwrapped.agent.finger1_link.pose.p[0, 2])
        print(f"  ③{i:2d}: |tcp-tip|={float((tcp-tip).norm()):.3f} tcp={fmt(tcp[0])} "
              f"f1z={f1z:.3f} carrot={fmt(cp[0])} disp={float((cp[0,:2]-carrot0[0,:2]).norm()):.3f}", flush=True)

    now = unwrapped.agent.tcp.pose.p.to(torch.float32)
    lift = now.clone(); lift[:, 2] = lift[:, 2] + args.lift_height
    drive_step(unwrapped, lift, args.ee_step, gopen)
    tr.snap_home(unwrapped, args.settle_a, args.settle_b)

    carrot1 = carrot_actor.pose.p.to(torch.float32)
    plate1 = plate_actor.pose.p.to(torch.float32)
    c1_live, _, _ = c_at_live(unwrapped, scorer, policy, base_vla, instruction,
                              text_vec, carrot_actor, plate_actor)
    print("[result]", flush=True)
    dp = carrot1[0, :2] - carrot0[0, :2]
    cmd = L_cl[0] * u3[0, :2]
    ang_err = _horiz_angle(dp, cmd)
    ratio = float(dp.norm()) / max(float(L_cl[0].item()), 1e-6)
    print(f"  carrot: {fmt(carrot0[0])} → {fmt(carrot1[0])}  "
          f"位移={float(dp.norm()):.3f} m", flush=True)
    print(f"  方向差(vs 命令 θ)={ang_err:.1f}°（越小越好，理想 0）  "
          f"长度比=实测位移/命令L={ratio:.2f}（理想 ≈(L−clearance+半宽)/L<1）", flush=True)
    print(f"  plate : {fmt(plate0[0])} → {fmt(plate1[0])}  "
          f"位移={float((plate1[0,:2]-plate0[0,:2]).norm()):.3f} m", flush=True)
    print(f"  C: {c0_live.item():.4f} → {c1_live.item():.4f}  ΔC={c1_live.item()-c0_live.item():+.4f}",
          flush=True)
    print(f"  物体 z: {carrot0[0,2]:.3f} → {carrot1[0,2]:.3f}  "
          f"{'⚠️ 被撞下桌' if abs(float(carrot1[0,2]-carrot0[0,2])) > 0.05 else '仍在桌面'}", flush=True)
    print("判读：|tcp-pre| 一直不降 ⇒ 够不到(IK/步数)；位移≫L ⇒ 接触弹射；"
          "live_C≠pool_C ⇒ 坐标/渲染口径不一致。", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
