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
    num_envs: int = 40

    record_dir: str = "dcap"
    carrot_idx: int = 0
    episode_id: int = -1
    cap_ckpt: str = ""

    num_samples: int = 120
    n_random: int = 3
    n_permute: int = 1
    settle_steps: float = 0.0
    yaw_seed: int = 12345
    infer_batch: int = 8

    tau: float = 0.7
    noise_tol: float = 0.02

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


def _select_indices(c_stored: np.ndarray, num_samples: int, rng: np.random.Generator):
    order = np.argsort(c_stored)
    thirds = np.array_split(order, 3)
    want = [num_samples // 3 + (1 if i < num_samples % 3 else 0) for i in range(3)]
    sel, strata = [], []
    for k, (grp, w) in enumerate(zip(thirds, want)):
        w = min(w, grp.size)
        pick = rng.choice(grp, size=w, replace=False)
        sel.append(pick)
        strata.append(np.full(pick.size, k, dtype=np.int64))
    sel = np.concatenate(sel)
    strata = np.concatenate(strata)
    o = rng.permutation(sel.size)
    return sel[o].astype(np.int64), strata[o].astype(np.int64)


def _score_features(scorer, text_emb: np.ndarray, img_emb: np.ndarray, device, batch=512):
    import torch

    t = torch.as_tensor(np.asarray(text_emb, dtype=np.float32), device=device)
    i = torch.as_tensor(np.asarray(img_emb, dtype=np.float32), device=device)
    out = torch.empty(t.shape[0], device=device)
    with torch.no_grad():
        for s in range(0, t.shape[0], batch):
            out[s:s + batch] = scorer(t[s:s + batch], i[s:s + batch])
    return out.float().cpu().numpy()


def _synchronize_gpu(unwrapped):
    if unwrapped.gpu_sim_enabled:
        unwrapped.scene._gpu_apply_all()
        unwrapped.scene.px.gpu_update_articulation_kinematics()
        unwrapped.scene._gpu_fetch_all()


def main():
    args = tyro.cli(Args)

    import os

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from mani_skill.utils.structs.pose import Pose

    from dcap_step1 import _compute_image_features, _compute_text_features, _resolve_base_vla
    from simpler_env.env.simpler_wrapper import SimlerWrapper
    from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy
    from train_recover import CapabilityScorer

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    rel_carrot = int(args.carrot_idx)
    step1_dir = Path(args.record_dir) / "step1" / f"carrot_{rel_carrot:02d}"
    snap_path = step1_dir / "snapshots.npz"
    assert snap_path.exists(), f"找不到 step1 快照：{snap_path}"
    ckpt = args.cap_ckpt or str(
        Path(args.record_dir) / "capability" / f"carrot_{rel_carrot:02d}" / "capability.pt"
    )
    assert Path(ckpt).exists(), f"找不到 C 权重：{ckpt}（先跑 train_capability.py）"

    z = np.load(snap_path, allow_pickle=True)
    states = z["states"].astype(np.float32)  # [S, D]
    in_frame = z["in_frame"].astype(bool) if "in_frame" in z.files else np.ones(len(states), bool)
    on_table = z["on_table"].astype(bool) if "on_table" in z.files else np.ones(len(states), bool)
    yaw0 = z["yaw_deg"].astype(np.float32) if "yaw_deg" in z.files else np.zeros(len(states), np.float32)
    carrot_p_snap = z["carrot_p"].astype(np.float32)
    text_emb = z["text_emb"]
    img_emb = z["image_emb"]
    S = states.shape[0]

    graspable = np.ones(S, dtype=bool)
    gf_path = step1_dir / "grasp_filter.npz"
    if gf_path.exists():
        graspable = np.load(gf_path, allow_pickle=True)["graspable"].astype(bool)
        print(f"[C-yaw] 读取可抓过滤：可抓 {int(graspable.sum())}/{S}", flush=True)
    else:
        print("[C-yaw] 未找到 grasp_filter.npz，跳过可抓过滤（仅按 in_frame∧on_table）", flush=True)

    valid_idx = np.nonzero(graspable & in_frame & on_table)[0]
    assert valid_idx.size >= 10, f"有效快照太少：{valid_idx.size}"

    scorer = CapabilityScorer(ckpt, dev)
    c_stored_all = _score_features(
        scorer, np.asarray(text_emb[valid_idx]), np.asarray(img_emb[valid_idx]), dev
    )
    print(
        f"[C-yaw] C_stored（{valid_idx.size} 条有效快照）："
        f"mean={c_stored_all.mean():.3f} p10={np.percentile(c_stored_all, 10):.3f} "
        f"p50={np.percentile(c_stored_all, 50):.3f} p90={np.percentile(c_stored_all, 90):.3f} "
        f"frac<τ={np.mean(c_stored_all < args.tau):.3f}",
        flush=True,
    )

    rng = np.random.default_rng(args.yaw_seed)
    local_sel, strata = _select_indices(c_stored_all, int(args.num_samples), rng)
    sel = valid_idx[local_sel]
    M = sel.size
    c_stored = c_stored_all[local_sel]
    yaw_sel = yaw0[sel]

    variants = [("ctrl", yaw_sel.copy(), "ctrl"), ("ctrl_b", yaw_sel.copy(), "ctrl")]
    for k in range(int(args.n_random)):
        variants.append((f"random{k}", rng.uniform(0.0, 360.0, size=M).astype(np.float32), "random"))
    for k in range(int(args.n_permute)):
        variants.append((f"permute{k}", yaw_sel[rng.permutation(M)].copy(), "permute"))
    print(
        f"[C-yaw] 选中 {M} 条（分层低/中/高 = {[int((strata == k).sum()) for k in range(3)]}）；"
        f"扰动组 = {[v[0] for v in variants]}",
        flush=True,
    )

    policy = OpenVLAPolicy(args, device_id=0)
    policy.prep_rollout()
    unnorm_state = policy.vla.get_action_stats(args.vla_unnorm_key)
    base_vla = _resolve_base_vla(policy.vla)
    wrapper = SimlerWrapper(args, unnorm_state)
    env = wrapper.env
    unwrapped = env.unwrapped
    dev = unwrapped.device

    eid = args.episode_id
    if eid < 0:
        eid = _read_episode_id(step1_dir / "stats.yaml", fallback=rel_carrot)
    n = int(args.num_envs)
    eid_t = torch.full((n,), int(eid), dtype=torch.long, device=dev)
    env.reset(seed=args.seed, options={"obj_set": args.obj_set, "episode_id": eid_t})
    carrot_actor = unwrapped.objs_carrot[unwrapped.source_obj_name]

    imgs = {name: [] for name, _, _ in variants}
    drift = {name: [] for name, _, _ in variants}

    n_batches = -(-M // n)
    for bi, start in enumerate(range(0, M, n)):
        idx_local = np.arange(start, min(start + n, M))
        m = idx_local.size
        pad = np.concatenate([idx_local, np.repeat(idx_local[-1:], n - m)]) if m < n else idx_local
        states_pad = torch.as_tensor(states[sel[pad]], dtype=torch.float32, device=dev)
        p_ref = torch.as_tensor(carrot_p_snap[sel[pad]], dtype=torch.float32, device=dev)

        env.reset(seed=args.seed, options={"obj_set": args.obj_set, "episode_id": eid_t})
        instruction = unwrapped.get_language_instruction()
        assert all(ins == instruction[0] for ins in instruction), f"指令不一致：{instruction[:3]}"

        for name, yaws, kind in variants:
            unwrapped.set_state(states_pad)
            if kind != "ctrl":
                p = carrot_actor.pose.p.to(torch.float32).clone()
                half = torch.as_tensor(yaws[pad], dtype=torch.float32, device=dev) * (np.pi / 360.0)
                q = torch.stack(
                    [torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)], dim=1
                )
                carrot_actor.set_pose(Pose.create_from_pq(p=p, q=q))
                if args.settle_steps > 0:
                    unwrapped._settle(float(args.settle_steps))
            _synchronize_gpu(unwrapped)

            obs_r = unwrapped.get_obs()
            cam = obs_r["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
            imgs[name].append(cam[:m].cpu())
            p_now = carrot_actor.pose.p.to(torch.float32)
            drift[name].append(torch.linalg.norm(p_now[:m] - p_ref[:m], dim=1).cpu().numpy())

        print(f"[C-yaw] 渲染 batch {bi + 1}/{n_batches}：{m} 条 × {len(variants)} 组", flush=True)
        if bi == 0:
            dmax = float(np.concatenate(drift["ctrl"]).max())
            assert dmax < 0.01, (
                f"set_state 后物体位置与快照不符（drift={dmax:.3f} m）：carrot_actor 可能取错物体"
            )
            print(f"[C-yaw] set_state 一致性检查：max drift={dmax * 1000:.3f} mm", flush=True)

    text_emb_live, _, _ = _compute_text_features(policy, base_vla, [instruction[0]], dev, np.float32)
    text_vec_np = np.repeat(text_emb_live, M, axis=0)

    c_scores = {}
    for name, _, _ in variants:
        arr = torch.cat(imgs[name], dim=0)
        feats = []
        with torch.no_grad():
            for s in range(0, arr.shape[0], int(args.infer_batch)):
                chunk = arr[s:s + int(args.infer_batch)].to(dev)
                b = chunk.shape[0]
                emb, _ = _compute_image_features(policy, base_vla, chunk, [instruction[0]] * b, np.float32)
                feats.append(emb)
        emb_all = np.concatenate(feats, axis=0)
        c_scores[name] = _score_features(scorer, text_vec_np, emb_all, dev)

    c_base = c_scores["ctrl"].astype(np.float64)
    noise = np.abs(c_scores["ctrl_b"] - c_scores["ctrl"]).astype(np.float64)
    shuf_names = [name for name, _, kind in variants if kind != "ctrl"]
    shuf_kinds = np.array([kind for name, _, kind in variants if kind != "ctrl"])
    c_shuf = np.stack([c_scores[name] for name in shuf_names], axis=0).astype(np.float64)  # [K, M]
    yaw_shuf = np.stack(
        [yaws for name, yaws, kind in variants if kind != "ctrl"], axis=0
    )
    pix_diff = {}
    base_imgs = torch.cat(imgs["ctrl"], dim=0).float()
    for name in shuf_names:
        a = torch.cat(imgs[name], dim=0).float()
        pix_diff[name] = (a - base_imgs).abs().mean(dim=(1, 2, 3)).numpy()

    d = c_shuf - c_base[None, :]
    absd = np.abs(d)

    print("\n[C-yaw] ================ 结果 ================", flush=True)
    print(
        f"[C-yaw] 校准检查（落盘特征 vs 重渲染）：corr={np.corrcoef(c_stored, c_base)[0, 1]:.4f} "
        f"mean|ΔC|={np.abs(c_stored - c_base).mean():.4f} "
        f"frac|ΔC|>0.05={np.mean(np.abs(c_stored - c_base) > 0.05):.3f}",
        flush=True,
    )
    print(
        f"[C-yaw] 噪声地板（同一状态重复渲染两次）：mean|ΔC|={noise.mean():.4f} "
        f"max={noise.max():.4f}",
        flush=True,
    )
    print(
        f"[C-yaw] C_base：mean={c_base.mean():.3f} frac<τ={np.mean(c_base < args.tau):.3f}；"
        f"分层 mean C_base = {[round(float(c_base[strata == k].mean()), 3) for k in range(3)]}",
        flush=True,
    )
    n_low = int((c_base < args.tau).sum())
    print(f"[C-yaw] base<τ 共 {n_low} 条，base≥τ 共 {M - n_low} 条", flush=True)

    for kind in ("random", "permute"):
        mask = shuf_kinds == kind
        if not mask.any():
            continue
        dk, ak = d[mask], absd[mask]
        per_sample_mean = c_shuf[mask].mean(axis=0)
        per_sample_std = c_shuf[mask].std(axis=0)
        cross_down = np.mean((c_base >= args.tau)[None, :] & (c_shuf[mask] < args.tau))
        cross_up = np.mean((c_base < args.tau)[None, :] & (c_shuf[mask] >= args.tau))
        print(f"\n[C-yaw] ---- 扰动组 '{kind}'（{dk.shape[0]} 次）----")
        print(
            f"[C-yaw] mean|ΔC|={ak.mean():.4f} p50={np.percentile(ak, 50):.4f} "
            f"p90={np.percentile(ak, 90):.4f} max={ak.max():.4f}；"
            f"mean ΔC={dk.mean():+.4f}（负=扰动后 C 降）",
            flush=True,
        )
        print(
            f"[C-yaw] 逐样本跨次数 std：mean={per_sample_std.mean():.4f} "
            f"p90={np.percentile(per_sample_std, 90):.4f} max={per_sample_std.max():.4f}",
            flush=True,
        )
        print(
            f"[C-yaw] frac|ΔC|>{args.noise_tol:.2f}={np.mean(ak > args.noise_tol):.3f} "
            f"frac|ΔC|>0.05={np.mean(ak > 0.05):.3f} frac|ΔC|>0.10={np.mean(ak > 0.10):.3f} "
            f"frac|ΔC|>0.20={np.mean(ak > 0.20):.3f}",
            flush=True,
        )
        print(
            f"[C-yaw] τ={args.tau} 穿越：可恢复→不可恢复={cross_down:.3f} "
            f"不可恢复→可恢复={cross_up:.3f}",
            flush=True,
        )
        print(
            f"[C-yaw] corr(C_base, 扰动均值 C)={np.corrcoef(c_base, per_sample_mean)[0, 1]:.4f}；"
            f"各层 mean|ΔC|={[round(float(ak[:, strata == k].mean()), 4) for k in range(3)]}",
            flush=True,
        )
        if kind == "random":
            pd_ = [pix_diff[name].mean() for name in shuf_names if name.startswith("random")]
            print(f"[C-yaw] 渲染像素平均绝对差（0-255）= {np.mean(pd_):.2f}", flush=True)
        if kind == "permute":
            dyaw = np.abs(((yaw_shuf[mask] - yaw_sel[None, :]) + 180) % 360 - 180)
            print(f"[C-yaw] 置换后 |yaw 差| 中位数 = {np.median(dyaw):.1f}°", flush=True)

    print(
        "\n[C-yaw] 朝向覆写后物体位置相对快照的最大漂移（m）= "
        f"{ {k: round(float(np.concatenate(v).max()), 5) for k, v in drift.items()} }",
        flush=True,
    )

    overall = float(absd.mean())
    noise_floor = float(noise.mean())
    tol = max(args.noise_tol, 3.0 * noise_floor)
    verdict = (
        f"朝向对 C 无实质影响（mean|ΔC|={overall:.4f} ≈ 噪声地板 {noise_floor:.4f}）"
        "⇒ 选目标点只需约束 xy"
        if overall <= tol
        else f"朝向对 C 有实质影响（mean|ΔC|={overall:.4f} > {tol:.4f}）"
        "⇒ 选目标点必须同时约束 target yaw，演示需按朝向可抓角度采"
    )
    print(f"[C-yaw] 判读：{verdict}", flush=True)

    out = Path(args.out_npz) if args.out_npz else (
        Path(args.record_dir) / "probe_yaw" / f"carrot_{rel_carrot:02d}.npz"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        snapshot_index=sel,
        strata=strata,
        c_stored=c_stored,
        c_base=c_base,
        c_ctrl_b=c_scores["ctrl_b"],
        c_shuf=c_shuf,
        shuf_names=np.array(shuf_names),
        shuf_kinds=shuf_kinds,
        yaw_base=yaw_sel,
        yaw_shuf=yaw_shuf,
        pix_diff=np.stack([pix_diff[name] for name in shuf_names], axis=0),
        tau=args.tau,
        carrot_idx=rel_carrot,
        episode_id=eid,
        ckpt=str(ckpt),
    )
    print(f"[C-yaw] 已保存 {out}", flush=True)


if __name__ == "__main__":
    main()
