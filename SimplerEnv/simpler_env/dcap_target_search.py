from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro


@dataclass
class Args:
    env_id: str = "PutOnPlateInScene25Main-v3"
    obj_set: str = "train"
    seed: int = 0
    device: str = "cuda"
    episode_len: int = 100000
    num_envs: int = 16

    record_dir: str = "dcap"
    carrot_idx: int = 0
    bc_dir: str = ""
    cap_ckpt: str = ""

    x_min: float = -0.4127
    x_max: float = -0.211
    y_min: float = -0.2935
    y_max: float = 0.14
    xy_step: float = 0.02

    yaw_step: float = 15.0
    n_plates: int = 8
    n_plates_refine: int = 12
    top_k: int = 12
    settle_iter: int = 3
    settle_chunk: float = 0.25
    max_drift: float = 0.02
    min_obj_plate_dist: float = 0.09
    max_overlap: float = 0.25
    infer_batch: int = 8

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

    out_npz: str = ""


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def yaw_deg_of(q):
    w, x, y, z = [float(v) for v in q]
    return float(np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))))


def fps(points, k, rng):
    n = len(points)
    if k >= n:
        return np.arange(n)
    sel = [int(rng.integers(n))]
    d = np.linalg.norm(points - points[sel[0]], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        if d[i] <= 0:
            break
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(points - points[i], axis=1))
    return np.asarray(sel)


def main():
    args = tyro.cli(Args)
    import os
    import sys

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, "simpler_env")

    import cv2
    import torch
    from mani_skill.utils.structs.pose import Pose

    import simpler_env  # noqa: F401
    from dcap_step1 import _compute_image_features, _compute_text_features, _resolve_base_vla
    from simpler_env.env.simpler_wrapper import SimlerWrapper
    from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy
    from train_recover import CapabilityScorer

    bc = Path(args.bc_dir) if args.bc_dir else Path(
        args.record_dir) / "bc_v2" / f"carrot_{int(args.carrot_idx):02d}"
    files = sorted(bc.glob("demos/demo_*.npz"))
    assert files, f"找不到演示：{bc}"
    ckpt = args.cap_ckpt or str(Path(args.record_dir) / "capability"
                                / f"carrot_{int(args.carrot_idx):02d}" / "capability.pt")
    assert Path(ckpt).exists(), f"找不到 C 权重：{ckpt}"

    ca, st, p_rel, base, yaw_after, sp, eid0 = [], [], [], [], [], [], 0
    for i, f in enumerate(files):
        z = np.load(f, allow_pickle=True)
        if i == 0:
            eid0 = int(np.asarray(z["episode_id"]).reshape(-1)[0])
        ca.append(float(z["c_after"]))
        st.append(np.asarray(z["snapshot_state"], np.float32))
        p_rel.append(np.asarray(z["plate_xy_rel"], float))
        base.append(np.asarray(z["base_xy"], float))
        yaw_after.append(yaw_deg_of(z["final_carrot_q"]))
        sp.append(np.asarray(z["snap_carrot_p"], float))
    ca = np.array(ca); st = np.array(st); base = np.array(base)
    sp = np.array(sp)
    plate_w = base + np.array(p_rel)
    z_rest = float(np.median(sp[:, 2]))

    ref = int(np.argmax(ca))
    print(f"[search] 参考快照 {ref}：c_after={ca[ref]:.3f} 物体 z_rest={z_rest:.4f}", flush=True)

    rng = np.random.default_rng(args.seed)
    p1 = fps(plate_w, int(args.n_plates), rng)
    p2 = fps(plate_w, int(args.n_plates_refine), rng)
    print(f"[search] stage1 容器 {len(p1)} 个；stage2 容器 {len(p2)} 个；"
          f"容器覆盖 x[{plate_w[:,0].min():.3f},{plate_w[:,0].max():.3f}] "
          f"y[{plate_w[:,1].min():.3f},{plate_w[:,1].max():.3f}]", flush=True)

    class A:
        pass
    for k, v in vars(args).items():
        setattr(A, k, v)
    A.save_video = False
    policy = OpenVLAPolicy(A, device_id=0)
    policy.prep_rollout()
    base_vla = _resolve_base_vla(policy.vla)
    wrapper = SimlerWrapper(A, unnorm_state=None)
    env = wrapper.env
    unwrapped = env.unwrapped
    dev = unwrapped.device
    eid_t = torch.full((A.num_envs,), int(eid0), dtype=torch.long, device=dev)
    env.reset(seed=args.seed, options={"obj_set": args.obj_set, "episode_id": eid_t})
    carrot = unwrapped.objs_carrot[unwrapped.source_obj_name]
    plate = unwrapped.objs_plate[unwrapped.target_obj_name]
    from train_recover import gpu_sync

    unwrapped.set_state(torch.as_tensor(np.repeat(st[ref][None], A.num_envs, 0),
                                       dtype=torch.float32, device=dev))
    gpu_sync(unwrapped)
    PZ = float(plate.pose.p[0, 2])
    PQ = plate.pose.q[0:1].clone().to(torch.float32)
    st_ref = torch.as_tensor(np.repeat(st[ref][None], A.num_envs, 0), dtype=torch.float32, device=dev)

    text_emb, _, _ = _compute_text_features(
        policy, base_vla, [unwrapped.get_language_instruction()[0]], dev, np.float32)
    scorer = CapabilityScorer(ckpt, dev)

    def score_tensor(imgs, text_vec1):
        arr = torch.as_tensor(imgs)
        outs = []
        with torch.no_grad():
            for s in range(0, arr.shape[0], int(args.infer_batch)):
                ch = arr[s:s + int(args.infer_batch)].to(dev)
                emb, _ = _compute_image_features(policy, base_vla, ch,
                                                 ["x"] * ch.shape[0], np.float32,
                                                 need_patch=False)
                outs.append(emb)
        emb = np.concatenate(outs, 0)
        t = torch.as_tensor(np.repeat(text_vec1, len(emb), 0), dtype=torch.float32, device=dev)
        with torch.no_grad():
            return scorer(t, torch.as_tensor(emb, dtype=torch.float32, device=dev)).float().cpu().numpy()

    def eval_candidates(xy_rel, yaw_deg, plate_idx):
        n = len(xy_rel)
        yaw = np.deg2rad(np.asarray(yaw_deg, float))
        q_all = np.stack([np.cos(yaw * 0.5), np.zeros(n), np.zeros(n), np.sin(yaw * 0.5)], 1)
        out = np.full((n, len(plate_idx)), np.nan)
        for pi, pj in enumerate(plate_idx):
            pw = plate_w[pj]
            for s0 in range(0, n, A.num_envs):
                m = min(A.num_envs, n - s0)
                unwrapped.set_state(st_ref)
                pp = torch.tensor([[pw[0], pw[1], PZ]] * A.num_envs, device=dev, dtype=torch.float32)
                plate.set_pose(Pose.create_from_pq(p=pp, q=PQ.repeat(A.num_envs, 1).contiguous()))
                px = torch.tensor([[xy_rel[s0 + j, 0] + base[ref, 0],
                                   xy_rel[s0 + j, 1] + base[ref, 1], z_rest]
                                  for j in range(min(m, A.num_envs))] + [
                                      [xy_rel[s0 + m - 1, 0] + base[ref, 0],
                                       xy_rel[s0 + m - 1, 1] + base[ref, 1], z_rest]
                                      for _ in range(A.num_envs - m)],
                                  device=dev, dtype=torch.float32)
                qq = torch.tensor(q_all[s0:s0 + m].tolist() + [q_all[s0 + m - 1].tolist()] * (A.num_envs - m),
                                  device=dev, dtype=torch.float32)
                carrot.set_pose(Pose.create_from_pq(p=px, q=qq))
                gpu_sync(unwrapped)
                for _ in range(int(args.settle_iter)):
                    unwrapped._settle(float(args.settle_chunk))
                    v = carrot.linear_velocity.to(torch.float32).norm(dim=1).max().item()
                    w = carrot.angular_velocity.to(torch.float32).norm(dim=1).max().item()
                    if v < 2e-3 and w < 2e-2:
                        break
                p_now = carrot.pose.p.to(torch.float32)[:m].detach().cpu().numpy()
                drift = np.linalg.norm(p_now[:, :2] - px[:m].detach().cpu().numpy()[:, :2], axis=1)
                cam = unwrapped.get_obs()["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
                imgs = np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA)
                                 for x in cam.detach().cpu().numpy()[:m]])
                c = score_tensor(imgs, text_emb)
                c[drift > args.max_drift] = np.nan
                out[s0:s0 + m, pi] = c
        obj_w = np.asarray(xy_rel, float) + base[ref][None, :]
        ov = np.zeros((n, len(plate_idx)), dtype=bool)
        for pi, pj in enumerate(plate_idx):
            d = np.linalg.norm(obj_w - plate_w[pj][None, :], axis=1)
            ov[:, pi] = d < float(args.min_obj_plate_dist)
            out[ov[:, pi], pi] = np.nan
        return out, ov

    def summarise(C, OV):
        return (np.nanmedian(C, axis=1), np.nanmean(C, axis=1),
                np.nanpercentile(C, 10, axis=1), OV.mean(axis=1))

    def rank(med, ov):
        key = np.where((ov <= float(args.max_overlap)) & np.isfinite(med), med, -1.0)
        if np.all(key == -1.0):
            key = np.where(np.isfinite(med), med, -1.0)
        return np.argsort(-key)

    yaw_prior = float(np.mean([yaw_after[i] for i in np.argsort(ca)[-8:]]))
    yaw_prior = wrap180(yaw_prior)
    xs = np.arange(args.x_min, args.x_max + 1e-9, args.xy_step)
    ys = np.arange(args.y_min, args.y_max + 1e-9, args.xy_step)
    XY = np.array([[x, y] for x in xs for y in ys])
    print(f"[search] stage1: {len(XY)} 个 (x,y) × {len(p1)} 容器，yaw_prior={yaw_prior:+.1f}°", flush=True)
    C1, OV1 = eval_candidates(XY, np.full(len(XY), yaw_prior), p1)
    med1, mean1, p10_1, ov1 = summarise(C1, OV1)
    order = rank(med1, ov1)
    print("[search] stage1 top 10（按容器中位 C；ov=容器占住终点的比例）:", flush=True)
    for r in order[:10]:
        print(f"    x={XY[r,0]:+.3f} y={XY[r,1]:+.3f}  med={med1[r]:.3f} mean={mean1[r]:.3f} "
              f"p10={p10_1[r]:.3f} ov={ov1[r]:.2f}", flush=True)

    top = order[:int(args.top_k)]
    YAW = np.arange(-180.0, 180.0 - 1e-9, args.yaw_step)
    XY2 = np.repeat(XY[top], len(YAW), axis=0)
    YAW2 = np.tile(YAW, len(top))
    print(f"[search] stage2: {len(XY2)} 个 (x,y,yaw) × {len(p2)} 容器", flush=True)
    C2, OV2 = eval_candidates(XY2, YAW2, p2)
    med2, mean2, p10_2, ov2 = summarise(C2, OV2)
    order2 = rank(med2, ov2)
    print("[search] stage2 top 12（按容器中位 C）:", flush=True)
    for r in order2[:12]:
        print(f"    x={XY2[r,0]:+.3f} y={XY2[r,1]:+.3f} yaw={YAW2[r]:+.1f}°  med={med2[r]:.3f} "
              f"mean={mean2[r]:.3f} p10={p10_2[r]:.3f} ov={ov2[r]:.2f}", flush=True)

    b = int(order2[0])
    print("\n[search] 建议全局终点：")
    print(f"    --global_target {XY2[b,0]:.4f},{XY2[b,1]:.4f},{YAW2[b]:.2f}")
    print(f"    容器中位 C={med2[b]:.3f} mean={mean2[b]:.3f} p10={p10_2[b]:.3f} "
          f"ov={ov2[b]:.2f}", flush=True)

    out = Path(args.out_npz) if args.out_npz else (
        Path(args.record_dir) / "bc_v2" / f"target_search_carrot_{int(args.carrot_idx):02d}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, xy1=XY, c1=C1, ov1=OV1, yaw_prior=yaw_prior,
                        xy2=XY2, yaw2=YAW2, c2=C2, ov2=OV2, plate_idx=p2)
    print(f"[search] saved {out}", flush=True)


if __name__ == "__main__":
    main()
