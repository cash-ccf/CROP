import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import tyro


@dataclass
class Args:
    env_id: str = "PutOnPlateInScene25Main-v3"
    num_envs: int = 30
    episode_len: int = 80
    seed: int = 0

    obj_set: str = "train"
    overlay_id: int = 0

    record_dir: str = "dcap"
    carrot_idx: Tuple[int, ...] = (0,)
    snapshot_stride: int = 1
    grasp_filter: bool = True

    sigmas: Tuple[float, ...] = (0.0, 0.001)
    n_rollouts: int = 10
    sigma_rot_scale: float = 1.0
    early_stop_check: int = 5
    freeze_on_success: bool = True

    resume_ckpt: str = ""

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

    out_tag: str = ""
    save_video: bool = True
    video_fps: int = 10


def _ts(t=None) -> str:
    return time.strftime("%H:%M:%S", time.localtime(time.time() if t is None else t))


def _branch_seed(base: int, s_idx: int, sigma_idx: int, rep: int) -> int:
    return (base * 1000003 + s_idx * 10007 + sigma_idx * 1013 + rep * 97) % 2147483647


def _wilson_ci(k, n, z=1.96):
    k = k.astype("float64")
    n = n.astype("float64")
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    z2 = z * z
    safe_n = np.where(n > 0, n, 1.0)
    denom = 1.0 + z2 / safe_n
    center = (p + z2 / (2.0 * safe_n)) / denom
    half = (z * np.sqrt(p * (1.0 - p) / safe_n + z2 / (4.0 * safe_n * safe_n))) / denom
    return p, center, half


def main():
    args = tyro.cli(Args)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import random

    import torch
    import yaml

    from simpler_env.env.simpler_wrapper import SimlerWrapper
    from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    assert len(args.carrot_idx) >= 1, "--carrot_idx 至少给一个 train carrot 序号"
    sigmas = list(args.sigmas)
    assert len(sigmas) >= 1

    policy = OpenVLAPolicy(args, device_id=0)
    policy.prep_rollout()
    unnorm_state = policy.vla.get_action_stats(args.vla_unnorm_key)

    wrapper = SimlerWrapper(args, unnorm_state)
    env = wrapper.env
    unwrapped = env.unwrapped
    dev = unwrapped.device
    n = args.num_envs
    if n % args.infer_batch != 0:
        print(
            f"[dcap2] 提示：--num_envs({n}) 不是 --infer_batch({args.infer_batch}) 的整数倍 —— "
            f"每批 VLA 前向的最后一块不满（仍按 {args.infer_batch} 行算一次、只取前几行，白算）。"
            f"建议把 num_envs 设成 infer_batch 的整数倍。"
        )
    blocks = (n + args.infer_batch - 1) // args.infer_batch
    print(
        f"[dcap2] 启动 {_ts()}：num_envs={n} infer_batch={args.infer_batch} "
        f"episode_len={args.episode_len} ⇒ 每步 VLA 分块 {blocks} 次（=1 步的推理调用数）"
    )

    @torch.no_grad()
    def get_raw_action(obs_image, task_description):
        outs = []
        for i in range(0, obs_image.shape[0], args.infer_batch):
            sl = slice(i, min(i + args.infer_batch, obs_image.shape[0]))
            o = dict(image=obs_image[sl], task_description=list(task_description[sl]))
            _, action, _ = policy.get_action(o, deterministic=True, action_only=True)
            outs.append(action)
        return torch.cat(outs, dim=0)

    def rollout_batch(batch_states_np, batch_sigma_t, batch_tasks, sigma_idx, eid, obj_set,
                      save_frames=False):
        env.reset(seed=args.seed, options={"obj_set": obj_set, "episode_id": eid})
        instruction = unwrapped.get_language_instruction()

        state_t = torch.as_tensor(batch_states_np, dtype=torch.float32, device=dev)
        unwrapped.set_state(state_t)

        obs_r = unwrapped.get_obs()
        cur_img = obs_r["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
        frames = [[cur_img[i].cpu().numpy()] for i in range(n)] if save_frames else None

        sig_t = batch_sigma_t  # [n,1]
        sig_r = batch_sigma_t * args.sigma_rot_scale
        use_noise = bool((sig_t > 0).any().item())
        noise_t = torch.zeros(n, args.episode_len, 3, device=dev)
        noise_r = torch.zeros(n, args.episode_len, 3, device=dev)
        if use_noise:
            for slot, (s_idx, rep) in enumerate(batch_tasks):
                rs = np.random.RandomState(_branch_seed(args.seed, s_idx, sigma_idx, rep))
                nt = torch.from_numpy(rs.randn(args.episode_len, 3)).to(dev)
                nr = torch.from_numpy(rs.randn(args.episode_len, 3)).to(dev)
                noise_t[slot] = nt * float(sig_t[slot, 0].item())
                noise_r[slot] = nr * float(sig_r[slot, 0].item())

        ever_success = torch.zeros(n, dtype=torch.bool, device=dev)
        final_success = torch.zeros(n, dtype=torch.bool, device=dev)
        freeze = bool(args.freeze_on_success) and not save_frames
        active = torch.ones(n, dtype=torch.bool, device=dev)
        chunk_calls = 0
        row_calls = 0
        for step in range(args.episode_len):
            sub = active.nonzero(as_tuple=False).flatten() if freeze else None
            if sub is not None and sub.numel() == 0:
                break
            if sub is None:
                raw = get_raw_action(cur_img, instruction)  # [n, 7] tokens
            else:
                instr_sub = [instruction[int(i)] for i in sub.tolist()]
                raw = get_raw_action(cur_img[sub], instr_sub)
            chunk_calls += (raw.shape[0] + args.infer_batch - 1) // args.infer_batch
            row_calls += int(raw.shape[0])
            action = wrapper._process_action(raw)
            if use_noise:
                action = action.clone()
                if sub is None:
                    action[:, :3] += noise_t[:, step, :]
                    action[:, 3:6] += noise_r[:, step, :]
                else:
                    action[:, :3] += noise_t[sub, step, :]
                    action[:, 3:6] += noise_r[sub, step, :]
            if sub is None:
                step_action = action
            else:
                step_action = torch.zeros(n, action.shape[1], dtype=action.dtype, device=dev)
                step_action[sub] = action
            obs, _reward, _terminated, _truncated, info = wrapper.env.step(step_action)
            cur_img = obs["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
            if save_frames:
                for i in range(n):
                    frames[i].append(cur_img[i].cpu().numpy())
            succ = info["success"].reshape(-1).to(torch.bool)
            ever_success = ever_success | succ
            final_success = succ
            if freeze:
                active = active & ~succ
        if freeze:
            base_calls = args.episode_len * ((n + args.infer_batch - 1) // args.infer_batch)
            print(
                f"[dcap2] 成功冻结：本批推理分块 {chunk_calls} vs 不冻结 {base_calls}"
                f"（省 {100.0 * (1.0 - chunk_calls / max(1, base_calls)):.0f}%）"
            )
        return (
            ever_success.cpu().numpy().astype(np.int64),
            final_success.cpu().numpy().astype(np.int64),
            frames,
            chunk_calls,
            row_calls,
        )

    from mani_skill.utils.visualization.misc import images_to_video

    for rel_carrot in args.carrot_idx:
        rel_carrot = int(rel_carrot)
        step1_dir = Path(args.record_dir) / "step1" / f"carrot_{rel_carrot:02d}"
        snap_path = step1_dir / "snapshots.npz"
        assert snap_path.exists(), f"找不到 step1 快照：{snap_path}（请先跑 dcap_step1.py）"

        z = np.load(snap_path, allow_pickle=True)
        states = z["states"].astype(np.float32)  # [S, D]
        snap_offset = z["target_offset"].astype(np.float64)  # [S]
        snap_c2b = z["carrot_to_base_dist"].astype(np.float64)  # [S]
        snap_in_frame = z["in_frame"].astype(np.int64)  # [S]
        snap_ids = z["snapshot_id"].astype(str) if "snapshot_id" in z.files else None
        S, D = states.shape
        snap_index = np.arange(S, dtype=np.int64)

        n_filtered = 0
        if args.grasp_filter:
            gf_path = step1_dir / "grasp_filter.npz"
            assert gf_path.exists(), (
                f"[dcap2] 找不到可抓过滤结果：{gf_path}\n"
                f"  请先跑：python simpler_env/dcap_step1_grasp_filter.py "
                f"--carrot_idx {rel_carrot}\n"
                f"  或显式关闭过滤（--no-grasp_filter）以使用全部快照。"
            )
            gmask = np.load(gf_path)["graspable"].astype(bool)
            assert gmask.shape[0] == S, (
                f"[dcap2] grasp_filter 长度 {gmask.shape[0]} != 快照数 {S}（需重跑过滤脚本）"
            )
            n_filtered = int((~gmask).sum())
            states = states[gmask]
            snap_offset = snap_offset[gmask]
            snap_c2b = snap_c2b[gmask]
            snap_in_frame = snap_in_frame[gmask]
            snap_ids = snap_ids[gmask] if snap_ids is not None else None
            snap_index = snap_index[gmask]
            S, D = states.shape
            print(
                f"[dcap2] grasp_filter: 保留 {S}/{gmask.shape[0]}（过滤不可抓 {n_filtered} 条）"
            )
        else:
            print("[dcap2] grasp_filter 已关闭（--no-grasp_filter）：使用全部快照")

        if args.snapshot_stride > 1:
            keep = np.arange(0, S, args.snapshot_stride)
            states = states[keep]
            snap_offset = snap_offset[keep]
            snap_c2b = snap_c2b[keep]
            snap_in_frame = snap_in_frame[keep]
            snap_ids = snap_ids[keep] if snap_ids is not None else None
            snap_index = snap_index[keep]
            S, D = states.shape
            print(
                f"[dcap2] carrot_idx={rel_carrot} snapshot_stride={args.snapshot_stride}: "
                f"subsampled to {S} snapshots (orig idx {keep[0]}..{keep[-1]})"
            )

        stats_path = step1_dir / "stats.yaml"
        assert stats_path.exists(), f"找不到 step1 元信息：{stats_path}"
        with open(stats_path) as f:
            st1 = yaml.safe_load(f)
        episode_id = int(st1["episode_id"])
        obj_set = st1.get("obj_set", args.obj_set)
        overlay_id = st1.get("overlay_id", args.overlay_id)
        assert st1.get("env_id", args.env_id) == args.env_id, (
            f"step1/step2 的 env_id 不一致：{st1.get('env_id')} vs {args.env_id}"
        )
        print(
            f"\n[dcap2] ===== carrot_idx={rel_carrot} source={st1.get('source_name')} "
            f"instruction='{st1.get('instruction')}' =====\n"
            f"[dcap2] loaded {S} snapshots (D={D}) from {snap_path}; "
            f"episode_id={episode_id} obj_set={obj_set} overlay_id={overlay_id}"
        )

        resume = None
        if args.resume_ckpt:
            rz = np.load(args.resume_ckpt, allow_pickle=True)
            r_sig = rz["sigmas"].astype(np.float32)
            assert r_sig.shape == (len(sigmas),) and np.allclose(
                r_sig, np.asarray(sigmas, dtype=np.float32)
            ), f"resume: sigmas 不一致：checkpoint={r_sig.tolist()} vs 当前={list(sigmas)}"
            assert snap_ids is not None and "snapshot_id" in rz.files, (
                "resume: 缺 snapshot_id，无法与旧 checkpoint 对齐"
            )
            r_ids = rz["snapshot_id"].astype(str)
            assert r_ids.shape[0] == S and np.array_equal(r_ids, snap_ids.astype(str)), (
                f"resume: snapshot_id 与旧 checkpoint 不一致（{r_ids.shape[0]} vs {S}）——"
                f"检查 --carrot_idx/--snapshot_stride/--grasp_filter 是否与上次一致"
            )
            r_st = Path(args.resume_ckpt).with_name("stats.yaml")
            if r_st.exists():
                with open(r_st) as f:
                    old = yaml.safe_load(f)
                for key, cur in (
                    ("seed", args.seed),
                    ("episode_len", args.episode_len),
                    ("snapshot_stride", args.snapshot_stride),
                    ("grasp_filter", args.grasp_filter),
                    ("sigma_rot_scale", args.sigma_rot_scale),
                ):
                    assert old.get(key) == cur, (
                        f"resume: {r_st} 的 {key}={old.get(key)} 与当前 {cur} 不一致"
                    )
                old_chk = int(old.get("early_stop_check") or old["n_rollouts"])
                assert old_chk == int(args.early_stop_check), (
                    f"resume: 旧 early_stop_check={old_chk}，当前={args.early_stop_check}；"
                    f"必须保持一致，否则旧的判正/判负口径对不上"
                )
                assert args.n_rollouts > old_chk, (
                    f"resume: 新 n_rollouts={args.n_rollouts} 需大于旧 early_stop_check={old_chk}，"
                    f"否则没有可补的 rep"
                )
            resume = rz
            print(
                f"[dcap2] resume <- {args.resume_ckpt}：复用旧标签，仅对混合快照补跑 rep 至 "
                f"n_rollouts={args.n_rollouts}（σ≠0 档；旧 early_stop_check={args.early_stop_check}）"
            )

        eid = torch.full((n,), int(episode_id), dtype=torch.long, device=dev)

        k_ever = np.zeros((len(sigmas), S), dtype=np.int64)
        reps_used = np.zeros(len(sigmas), dtype=np.int64)
        early_flag = np.zeros((len(sigmas), S), dtype=np.int64)
        reps_done = np.zeros((len(sigmas), S), dtype=np.int64)
        resolved = np.zeros((len(sigmas), S), dtype=bool)
        out_dir = Path(args.record_dir) / "step2" / f"carrot_{rel_carrot:02d}{args.out_tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        video_dir = out_dir / "videos"
        if args.save_video:
            video_dir.mkdir(parents=True, exist_ok=True)

        ckpt_paths = {}

        def ckpt(sigma_idx, sigma, note):
            path = ckpt_paths.get(sigma_idx)
            if path is None:
                path = out_dir / f"checkpoint_sigma{sigma:.4f}.npz"
                ckpt_paths[sigma_idx] = path
            np.savez(
                path,
                sigmas=np.asarray(sigmas, dtype=np.float32),
                k_ever=k_ever.astype(np.int64),
                reps_done=reps_done.astype(np.int64),
                early_flag=early_flag.astype(np.int64),
                resolved=resolved.astype(np.int64),
                reps_used=reps_used.astype(np.int64),
                snapshot_id=(snap_ids if snap_ids is not None else np.asarray([""] * S)),
                snapshot_index=snap_index.astype(np.int64),
                snapshot_offset=snap_offset.astype(np.float32),
                snapshot_c2b=snap_c2b.astype(np.float32),
                snapshot_in_frame=snap_in_frame.astype(np.int64),
                note=np.asarray([note]),
            )
            return path

        def run_tasks(tasks, sigma, sigma_idx, save_frames=False, on_batch=None):
            ever = np.zeros(len(tasks), dtype=np.int64)
            final = np.zeros(len(tasks), dtype=np.int64)
            frames_map = {} if save_frames else None
            num_batches = (len(tasks) + n - 1) // n
            if len(tasks) % n != 0:
                print(
                    f"[dcap2]   注意：本档 {len(tasks)} 条任务不是 num_envs({n}) 的整数倍，"
                    f"末批需补 {n - len(tasks) % n} 个重复槽（该槽仍会空跑一次仿真，结果丢弃）"
                )
            t0 = time.time()
            t_prev = t0
            for bi, start in enumerate(range(0, len(tasks), n)):
                chunk = tasks[start:start + n]
                clen = len(chunk)
                pad = chunk + [chunk[-1]] * (n - clen)
                states_np = states[[t[0] for t in pad]]  # [n, D]
                sigma_t = torch.full((n, 1), float(sigma), dtype=torch.float32, device=dev)
                ev, fin, frames, calls, rows = rollout_batch(
                    states_np, sigma_t, pad, sigma_idx, eid, obj_set, save_frames=save_frames
                )
                ever[start:start + clen] = ev[:clen]
                final[start:start + clen] = fin[:clen]
                if save_frames:
                    for j in range(clen):
                        frames_map[chunk[j]] = (frames[j], int(ev[j]), int(fin[j]))
                if on_batch is not None:
                    on_batch(bi, chunk, ev[:clen], fin[:clen])
                done = start + clen
                t_now = time.time()
                batch_dt = t_now - t_prev
                t_prev = t_now
                elapsed = t_now - t0
                eta = elapsed / done * (len(tasks) - done)
                print(
                    f"[dcap2]   sigma={sigma:.4f} batch {bi + 1}/{num_batches} 完成 {_ts(t_now)} "
                    f"done {done}/{len(tasks)} batch_dt={batch_dt:.1f}s "
                    f"({clen / max(batch_dt, 1e-9):.2f} rollout/s, "
                    f"{batch_dt / max(1, calls):.3f} s/块, {batch_dt / max(1, rows):.3f} s/行) "
                    f"elapsed={elapsed:.0f}s eta={eta:.0f}s"
                )
            total_dt = time.time() - t0
            print(
                f"[dcap2]   sigma={sigma:.4f} 本档完成 {_ts()}：{len(tasks)} 条 / {total_dt:.0f}s "
                f"= {total_dt / max(1, len(tasks)):.2f} s/rollout"
                f"（num_envs={n} infer_batch={args.infer_batch}，每步最多 {blocks} 块）"
            )
            return ever, final, frames_map

        for sigma_idx, sigma in enumerate(sigmas):
            if float(sigma) == 0.0:
                if resume is not None:
                    print("[dcap2] resume: 跳过 sigma=0（旧 run 已定案，且标签不使用该档）")
                    continue
                reps_used[sigma_idx] = 1
                tasks = [(s_idx, 0) for s_idx in range(S)]
                print(
                    f"\n[dcap2] ===== sigma=0.0000 (baseline): {len(tasks)} rollouts (1 per snapshot) "
                    f"| 开始推理 {_ts()} | num_envs={n} infer_batch={args.infer_batch} "
                    f"(最多 {blocks} 块/步，成功即冻结={'开' if not args.save_video else '关（要存完整视频）'}) ====="
                )
                ever, final, frames_map = run_tasks(tasks, sigma, sigma_idx, save_frames=args.save_video)
                for t, v in zip(tasks, ever):
                    k_ever[sigma_idx, t[0]] += int(v)
                    reps_done[sigma_idx, t[0]] = 1
                resolved[sigma_idx, :] = True
                s0_path = out_dir / "results_sigma0.npz"
                np.savez(
                    s0_path,
                    snapshot_id=(snap_ids if snap_ids is not None else np.asarray([""] * S)),
                    ever_success=k_ever[sigma_idx].astype(np.int64),
                    final_success=final.astype(np.int64),
                    snapshot_offset=snap_offset.astype(np.float32),
                    snapshot_c2b=snap_c2b.astype(np.float32),
                    snapshot_in_frame=snap_in_frame.astype(np.int64),
                )
                ckpt(sigma_idx, sigma, "sigma=0 baseline done")
                print(
                    f"[dcap2]   saved sigma=0 per-snapshot success/fail -> {s0_path} （σ=0 已定案，可安全 Ctrl-C）"
                )
                if args.save_video:
                    for (s_idx, _rep), (fr, ev, fi) in frames_map.items():
                        name = (
                            f"video_s{s_idx:03d}_dy{snap_offset[s_idx]:+.3f}"
                            f"_c2b{snap_c2b[s_idx]:.3f}_ev{ev}_fi{fi}"
                        )
                        images_to_video(fr, str(video_dir), name, fps=args.video_fps, verbose=False)
                    print(f"[dcap2]   saved {len(frames_map)} sigma=0 rollout videos -> {video_dir}")
                continue

            reps_used[sigma_idx] = args.n_rollouts
            chk = int(args.early_stop_check) if args.early_stop_check > 0 else args.n_rollouts
            chk = min(chk, args.n_rollouts)
            print(
                f"\n[dcap2] ===== sigma={sigma:.4f} (rot_scale={args.sigma_rot_scale}) : "
                f"early-stop check first {chk}, else full {args.n_rollouts} | 开始推理 {_ts()} "
                f"| num_envs={n} infer_batch={args.infer_batch} ====="
            )
            k_pre = np.zeros(S, dtype=np.int64)
            k_post = np.zeros(S, dtype=np.int64)

            if resume is not None:
                k_ever[sigma_idx] = resume["k_ever"][sigma_idx].astype(np.int64)
                reps_done[sigma_idx] = resume["reps_done"][sigma_idx].astype(np.int64)
                early_flag[sigma_idx] = resume["early_flag"][sigma_idx].astype(np.int64)
                resolved[sigma_idx] = resume["resolved"][sigma_idx].astype(bool)
                k_ever[sigma_idx, early_flag[sigma_idx] == 1] = args.n_rollouts
                mix = early_flag[sigma_idx] == 0
                resolved[sigma_idx, mix] = False
                assert np.all(reps_done[sigma_idx, mix] == chk), (
                    f"resume: 混合快照已跑次数与 early_stop_check={chk} 不一致"
                )
                k_pre[:] = k_ever[sigma_idx]
                need = np.where(mix)[0].tolist()
                n_pos = int((early_flag[sigma_idx] == 1).sum())
                n_neg = int((early_flag[sigma_idx] == 2).sum())
                print(
                    f"[dcap2] sigma={sigma:.4f} resume: pos(旧前{chk}全成)={n_pos} "
                    f"neg(旧前{chk}全败)={n_neg} 待补跑={len(need)}"
                    f"（每条补 {args.n_rollouts - chk} 次）"
                )
            else:
                tasks_a = [(s_idx, rep) for s_idx in range(S) for rep in range(chk)]
                num_batches_a = (len(tasks_a) + n - 1) // n

                def on_batch_a(bi, chunk, ev, _fin):
                    for (s, _rep), v in zip(chunk, ev):
                        k_pre[s] += int(v)
                        reps_done[sigma_idx, s] += 1
                    full = reps_done[sigma_idx] >= chk
                    pos = full & (k_pre >= chk)
                    neg = full & (k_pre == 0)
                    k_ever[sigma_idx, pos] = args.n_rollouts
                    early_flag[sigma_idx, pos] = 1
                    k_ever[sigma_idx, neg] = 0
                    early_flag[sigma_idx, neg] = 2
                    resolved[sigma_idx, pos | neg] = True
                    ckpt(sigma_idx, sigma, f"phaseA batch {bi + 1}/{num_batches_a}")

                run_tasks(tasks_a, sigma, sigma_idx, on_batch=on_batch_a)

                need = np.where(~resolved[sigma_idx] & (reps_done[sigma_idx] >= chk))[0].tolist()
                n_pos = int((early_flag[sigma_idx] == 1).sum())
                n_neg = int((early_flag[sigma_idx] == 2).sum())
                print(
                    f"[dcap2] sigma={sigma:.4f} 阶段A完成 {_ts()}: pos(前{chk}全成)={n_pos} "
                    f"neg(前{chk}全败)={n_neg} 待补跑={len(need)}"
                )

            if need and args.n_rollouts > chk:
                tasks_b = [
                    (s, rep)
                    for s in need
                    for rep in range(int(reps_done[sigma_idx, s]), args.n_rollouts)
                ]
                num_batches_b = (len(tasks_b) + n - 1) // n

                def on_batch_b(bi, chunk, ev, _fin):
                    for (s, _rep), v in zip(chunk, ev):
                        k_post[s] += int(v)
                        reps_done[sigma_idx, s] += 1
                    full = reps_done[sigma_idx] >= args.n_rollouts
                    k_ever[sigma_idx, full] = k_pre[full] + k_post[full]
                    early_flag[sigma_idx, full] = 0
                    resolved[sigma_idx, full] = True
                    ckpt(sigma_idx, sigma, f"phaseB batch {bi + 1}/{num_batches_b}")

                run_tasks(tasks_b, sigma, sigma_idx, on_batch=on_batch_b)
            else:
                rest = np.where(~resolved[sigma_idx] & (reps_done[sigma_idx] >= chk))[0]
                k_ever[sigma_idx, rest] = k_pre[rest]
                early_flag[sigma_idx, rest] = 0
                resolved[sigma_idx, rest] = True
                if len(rest):
                    ckpt(sigma_idx, sigma, "phaseB skipped (no补跑)")

            print(
                f"[dcap2] sigma={sigma:.4f} early-stop: pos(前{chk}全成)={n_pos} "
                f"neg(前{chk}全败)={n_neg} full(补跑满{args.n_rollouts})={int((early_flag[sigma_idx] == 0).sum())}; "
                f"mean_p_hat={float(k_ever[sigma_idx].mean() / args.n_rollouts):.3f}"
            )

        nonzero = [i for i, s in enumerate(sigmas) if float(s) != 0.0]
        label_idx = nonzero[-1] if nonzero else 0
        label_sigma = float(sigmas[label_idx])
        p_hat, ci_center, ci_half = _wilson_ci(k_ever[label_idx], reps_used[label_idx])

        print(f"\n[dcap2] ===== carrot_idx={rel_carrot} per-snapshot (one column per sigma) =====")
        cols = []
        for si, sigma in enumerate(sigmas):
            if si == 0 and float(sigma) == 0.0:
                cols.append((si, "sigma=0", None))
            else:
                cols.append((si, f"sigma={sigma:.3f}(k/{int(reps_used[si])})", int(reps_used[si])))
        print(f"{'idx':>4}  " + "  ".join(f"{name:>18}" for _, name, _ in cols))
        tick, cross = "\u2713", "\u2717"
        for s_idx in range(S):
            cells = []
            for si, _, R in cols:
                if R is None:
                    cells.append(f"{(tick if k_ever[si, s_idx] > 0 else cross):>18}")
                else:
                    cells.append(f"{k_ever[si, s_idx] / R:>18.2f}")
            print(f"{s_idx:>4}  " + "  ".join(cells))

        stats = {
            "env_id": args.env_id,
            "carrot_idx": rel_carrot,
            "source_name": st1.get("source_name"),
            "target_name": st1.get("target_name"),
            "instruction": st1.get("instruction"),
            "snapshots": str(snap_path),
            "num_snapshots": int(S),
            "snapshot_stride": int(args.snapshot_stride),
            "grasp_filter": bool(args.grasp_filter),
            "grasp_filter_file": str(step1_dir / "grasp_filter.npz") if args.grasp_filter else None,
            "num_filtered_ungraspable": int(n_filtered),
            "episode_id": int(episode_id),
            "episode_len": args.episode_len,
            "seed": args.seed,
            "n_rollouts": args.n_rollouts,
            "early_stop_check": int(args.early_stop_check),
            "early_stopped_pos": int((early_flag[label_idx] == 1).sum()),
            "early_stopped_neg": int((early_flag[label_idx] == 2).sum()),
            "full_budget": int((early_flag[label_idx] == 0).sum()),
            "sigmas": [float(s) for s in sigmas],
            "sigma_rot_scale": args.sigma_rot_scale,
            "reps_used": [int(r) for r in reps_used],
            "resume_ckpt": str(args.resume_ckpt) if args.resume_ckpt else None,
            "sigma0_results": (
                str(out_dir / "results_sigma0.npz") if resume is None else None
            ),
            "checkpoint_files": [str(ckpt_paths[i]) for i in sorted(ckpt_paths)],
            "num_resolved": int(resolved[label_idx].sum()),
            "label_sigma": label_sigma,
            "num_solved": int((k_ever[label_idx] > 0).sum()),
            "num_hard_neg": int((k_ever[label_idx] == 0).sum()),
            "mean_p_hat": float(p_hat.mean()) if S > 0 else None,
            "noise_api": "action[:3]+=N(0,sig); action[3:6]+=N(0,sig*rot_scale); gripper untouched",
            "save_video": bool(args.save_video),
            "video_fps": int(args.video_fps),
        }
        with open(out_dir / "stats.yaml", "w") as f:
            yaml.dump(stats, f, default_flow_style=False, sort_keys=False)

        np.savez(
            out_dir / "results.npz",
            sigmas=np.asarray(sigmas, dtype=np.float32),
            reps_used=reps_used.astype(np.int64),
            k_ever=k_ever,
            early_flag=early_flag,
            reps_done=reps_done.astype(np.int64),
            resolved=resolved.astype(np.int64),
            label_sigma=np.asarray(label_sigma, dtype=np.float32),
            p_success_hat=p_hat.astype(np.float32),
            ci_center=ci_center.astype(np.float32),
            ci_halfwidth=ci_half.astype(np.float32),
            snapshot_id=snap_ids if snap_ids is not None else np.asarray([""] * S),
            snapshot_index=snap_index.astype(np.int64),
            snapshot_offset=snap_offset.astype(np.float32),
            snapshot_c2b=snap_c2b.astype(np.float32),
            snapshot_in_frame=snap_in_frame.astype(np.int64),
        )
        print(f"[dcap2] carrot_idx={rel_carrot}: saved -> {out_dir / 'stats.yaml'}, {out_dir / 'results.npz'}")

    print("\n[dcap2] done.")
    return None


if __name__ == "__main__":
    main()
