import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "simpler_env"))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@dataclass
class EnvArgs:
    env_id: str = "PutOnPlateInScene25Main-v3"
    num_envs: int = 16
    episode_len: int = 40
    seed: int = 0
    obj_set: str = "train"
    overlay_id: int = 0
    infer_batch: int = 16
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
    alg_ppo_epoch: int = 1
    alg_entropy_coef: float = 0.0
    alg_gradient_accum: int = 1
    save_video: bool = False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--carrot_idx", type=int, default=4)
    p.add_argument("--posts_subdir", type=str, default="posts")
    p.add_argument("--n_rep", type=int, default=10, help="每条快照续跑次数")
    p.add_argument("--sigma", type=float, default=0.001, help="动作噪声标准差")
    p.add_argument("--episode_len", type=int, default=40)
    p.add_argument("--num_envs", type=int, default=16, help="并行 rollout 数（显存受限）")
    p.add_argument("--infer_batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--select", type=str, default="all", choices=["all", "low", "high"])
    p.add_argument("--n_select", type=int, default=0, help=">0 时只取最低/最高 C_after 的前 N 条")
    p.add_argument("--vla_path", type=str, default="../openvla-7b-rlvla-rl")
    p.add_argument("--vla_unnorm_key", type=str, default="bridge_orig")
    p.add_argument("--record_dir", type=str, default="dcap")
    p.add_argument("--test_dir", type=str, default="dcap_test",
                   help="独立测试集根目录（用于取 step2 标签、重算 C、拼决策表）")
    p.add_argument("--step1_dir", type=str, default="",
                   help="step1 根目录（含 carrot_XX/stats.yaml，提供 episode_id/obj_set/"
                        "instruction）；空 ⇒ record_dir/step1，缺失时自动退回 test_dir/step1")
    p.add_argument("--tau", type=float, default=0.7, help="C 阈值（与建 R 数据一致）")
    p.add_argument("--no_filter_valid", action="store_true",
                   help="不过滤 on_table & in_frame（默认过滤）")
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--no_c", action="store_true", help="不算 C（只统计成功率）")
    p.add_argument("--out_json", type=str, default="")
    return p.parse_args()


def load_posts(posts_dir) -> List[dict]:
    p = Path(posts_dir)
    merged = p / "snapshots.npz"
    items = []
    if merged.exists():
        z = np.load(merged, allow_pickle=True)
        assert "states" in z.files, f"{merged} 缺少 states"
        st = np.asarray(z["states"], np.float32)
        if st.ndim == 1:
            st = st[None]
        n = len(st)
        idx = (np.asarray(z["index"], np.int64) if "index" in z.files
               else np.arange(n, dtype=np.int64))
        ca = (np.asarray(z["c_after"], np.float32) if "c_after" in z.files
              else np.full(n, np.nan, np.float32))
        for i in range(n):
            items.append({"states": st[i], "index": int(idx[i]),
                          "c_after": float(ca[i])})
        print(f"[post-resume] 载入 {merged}（{n} 条）", flush=True)
    else:
        files = sorted(p.glob("post_*.npz"))
        assert files, f"{p} 下没有 snapshots.npz 或 post_*.npz"
        for f in files:
            z = np.load(f, allow_pickle=True)
            st = np.asarray(z["states"], np.float32)
            st = st.reshape(-1, st.shape[-1])[0] if st.ndim == 2 else st.reshape(-1)
            idx = int(np.asarray(z["index"]).reshape(-1)[0]) if "index" in z.files else -1
            ca = float(np.asarray(z["c_after"]).reshape(-1)[0]) if "c_after" in z.files else np.nan
            items.append({"states": st, "index": idx, "c_after": ca})
        print(f"[post-resume] 合并 {len(files)} 个 post_*.npz", flush=True)
    items.sort(key=lambda d: d["index"])
    return items


def decision_counts(sid, p, c_pre, rmap, tau):
    vla_succ = comb_succ = 0
    miss = det = fa = keep_hi = 0
    rec_d = rec_n = fail_d = fail_n = 0
    n_lt = 0
    missed_r = 0
    rows = []
    for s, pi, cc in zip(np.asarray(sid).tolist(), np.asarray(p).tolist(),
                         np.asarray(c_pre).tolist()):
        lab_i = 1 if pi >= 0.5 else 0
        lt = bool(cc < tau)
        r = int(rmap.get(int(s), -1))
        n_lt += int(lt)
        if lt and r < 0:
            missed_r += 1
        if lab_i == 0:
            det += int(lt)
            miss += int(not lt)
        else:
            fa += int(lt)
            keep_hi += int(not lt)
        vla_succ += lab_i
        comb_succ += (lab_i if not lt else (r if r >= 0 else 0))
        if lt and r >= 0:
            if lab_i == 0:
                rec_d += 1
                rec_n += r
            else:
                fail_d += 1
                fail_n += int(r == 0)
        rows.append({"index": int(s), "label": lab_i,
                     "c": round(float(cc), 4), "c_lt_tau": int(lt),
                     "r_success": r})
    n_filt = len(rows)
    an = {
        "n_filtered": int(n_filt),
        "n_c_lt_tau": int(n_lt),
        "n_c_ge_tau": int(n_filt - n_lt),
        "vla_succ_cnt": int(vla_succ),
        "combined_succ_cnt": int(comb_succ),
        "label0_cnt": int(det + miss),
        "label1_cnt": int(fa + keep_hi),
        "label0_c_lt_tau_cnt": int(det),
        "label0_c_ge_tau_cnt": int(miss),
        "label1_c_lt_tau_cnt": int(fa),
        "label1_c_ge_tau_cnt": int(keep_hi),
        "recover_denom": int(rec_d),
        "recover_num": int(rec_n),
        "fail_denom": int(fail_d),
        "fail_num": int(fail_n),
        "r_missing_cnt": int(missed_r),
    }
    return an, rows


def _branch_seed(base: int, s_idx: int, sigma_idx: int, rep: int) -> int:
    return (base * 1000003 + s_idx * 10007 + sigma_idx * 1013 + rep * 97) % 2147483647


def main():
    a = parse_args()
    a.filter_valid = not a.no_filter_valid
    import torch
    import yaml

    from simpler_env.env.simpler_wrapper import SimlerWrapper
    from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy
    from simpler_env.train_recover import (
        CapabilityScorer, encode_image, encode_text, render_rgb, resolve_cap_ckpt,
        to224,
    )
    import cv2

    np.random.seed(a.seed)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    root = Path(a.record_dir)
    ci = int(a.carrot_idx)
    posts_dir = root / "bc" / f"carrot_{ci:02d}" / a.posts_subdir
    items = load_posts(posts_dir)
    assert items, f"{posts_dir} 里没有可用快照"

    stats_dir = Path(a.step1_dir) if a.step1_dir else root / "step1"
    stats_path = stats_dir / f"carrot_{ci:02d}" / "stats.yaml"
    if not stats_path.exists():
        alt = Path(a.test_dir) / "step1" / f"carrot_{ci:02d}" / "stats.yaml"
        if alt.exists():
            stats_path = alt
    assert stats_path.exists(), (
        f"找不到 {stats_path}（也没有 {Path(a.test_dir) / 'step1' / f'carrot_{ci:02d}' / 'stats.yaml'}）")
    print(f"[post-resume] stats = {stats_path}", flush=True)
    with open(stats_path) as f:
        st1 = yaml.safe_load(f)
    episode_id = int(st1["episode_id"])
    obj_set = str(st1.get("obj_set", "train"))
    instruction = str(st1["instruction"])

    print(f"[post-resume] carrot={ci} posts={posts_dir} n={len(items)}", flush=True)
    print(f"[post-resume] episode_id={episode_id} obj_set={obj_set} "
          f"instruction={instruction}", flush=True)
    print(f"[post-resume] n_rep={a.n_rep} sigma={a.sigma} episode_len={a.episode_len} "
          f"num_envs={a.num_envs}", flush=True)

    ca = np.asarray([it["c_after"] for it in items], np.float32)
    keep = np.ones(len(items), bool)
    if a.select == "low":
        keep = np.isfinite(ca) & (ca < 0.5)
    elif a.select == "high":
        keep = np.isfinite(ca) & (ca >= 0.5)
    sel = np.where(keep)[0]
    if a.n_select > 0 and len(sel) > 0:
        order = sel[np.argsort(np.nan_to_num(ca[sel], nan=-1.0))]
        sel = order[-a.n_select:] if a.select == "high" else order[:a.n_select]
    items = [items[i] for i in sel]
    ca = ca[sel]
    order = np.argsort([it["index"] for it in items])
    items = [items[i] for i in order]
    ca = ca[order]
    assert items, f"--select {a.select} 之后没有快照（C_after 分布：{np.nanmin(ca) if len(ca) else '空'}..）"
    print(f"[post-resume] 选择 {a.select}：{len(items)} 条", flush=True)

    env_args = EnvArgs(num_envs=a.num_envs, episode_len=a.episode_len, seed=a.seed,
                       obj_set=obj_set, infer_batch=a.infer_batch,
                       vla_path=a.vla_path, vla_unnorm_key=a.vla_unnorm_key)
    policy = OpenVLAPolicy(env_args, 0)
    policy.prep_rollout()
    unnorm_state = policy.vla.get_action_stats(a.vla_unnorm_key)
    wrapper = SimlerWrapper(env_args, unnorm_state)
    env = wrapper.env
    unwrapped = env.unwrapped
    dev = unwrapped.device

    scorer = text_emb = base_vla = None
    if not a.no_c:
        from dcap_step1 import _resolve_base_vla
        ckpt = resolve_cap_ckpt(a.record_dir, ci, a.ckpt)
        if Path(ckpt).exists():
            scorer = CapabilityScorer(ckpt, dev)
            base_vla = _resolve_base_vla(policy.vla)
            text_emb = encode_text(policy, base_vla, instruction, dev)
            print(f"[post-resume] C 权重 = {ckpt}", flush=True)
        else:
            print(f"[post-resume] 未找到 C 权重（{ckpt}），跳过 C 计算", flush=True)

    n_slot = int(a.num_envs)

    @torch.no_grad()
    def get_raw_action(obs_image, task_description):
        outs = []
        for i in range(0, obs_image.shape[0], max(1, a.infer_batch)):
            sl = slice(i, min(i + a.infer_batch, obs_image.shape[0]))
            o = dict(image=obs_image[sl], task_description=list(task_description[sl]))
            _, action, _ = policy.get_action(o, deterministic=True)
            outs.append(action)
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def score_rgb(rgb):
        m = rgb.shape[0]
        if scorer is None:
            return np.full(m, np.nan, np.float32)
        img = to224(rgb, cv2).to(dev)
        feat = encode_image(policy, base_vla, img, instruction, a.infer_batch).to(dev)
        return scorer(text_emb.expand(m, -1), feat).cpu().numpy()

    S = len(items)
    k_ever = np.zeros(S, np.int64)
    c_init = np.full(S, np.nan, np.float32)
    c_end = np.full(S, np.nan, np.float32)
    succ_init = np.full(S, np.nan, np.float32)

    for rep in range(a.n_rep):
        t0 = time.time()
        for start in range(0, S, n_slot):
            chunk = list(range(start, min(start + n_slot, S)))
            clen = len(chunk)
            pad = chunk + [chunk[-1]] * (n_slot - clen)
            bidx = np.asarray(pad, np.int64)

            env.reset(seed=a.seed, options={
                "obj_set": obj_set,
                "episode_id": torch.full((n_slot,), episode_id, dtype=torch.long, device=dev),
            })
            unwrapped.set_state(torch.as_tensor(
                np.stack([items[i]["states"] for i in bidx]), dtype=torch.float32, device=dev))
            instruction_b = unwrapped.get_language_instruction()
            cur_img = render_rgb(unwrapped).to(torch.uint8)

            if rep == 0:
                if scorer is not None:
                    c_init[chunk] = score_rgb(cur_img)[:clen]
                try:
                    s0 = unwrapped.evaluate()["success"].reshape(-1)
                    succ_init[chunk] = s0[:clen].float().cpu().numpy()
                except Exception:
                    pass

            noise_t = torch.zeros(n_slot, a.episode_len, 3, device=dev)
            noise_r = torch.zeros(n_slot, a.episode_len, 3, device=dev)
            if a.sigma > 0:
                for slot, i in enumerate(bidx):
                    rs = np.random.RandomState(_branch_seed(a.seed, int(i), 0, rep))
                    nt = torch.from_numpy(rs.randn(a.episode_len, 3)).to(dev)
                    nr = torch.from_numpy(rs.randn(a.episode_len, 3)).to(dev)
                    noise_t[slot] = nt * a.sigma
                    noise_r[slot] = nr * a.sigma

            ever = torch.zeros(n_slot, dtype=torch.bool, device=dev)
            for step in range(a.episode_len):
                raw = get_raw_action(cur_img, instruction_b)
                action = wrapper._process_action(raw)
                if a.sigma > 0:
                    action = action.clone()
                    action[:, :3] += noise_t[:, step, :]
                    action[:, 3:6] += noise_r[:, step, :]
                obs, _rew, _term, _trunc, info = env.step(action)
                cur_img = obs["sensor_data"]["3rd_view_camera"]["rgb"].to(torch.uint8)
                succ = info["success"].reshape(-1).to(torch.bool)
                ever = ever | succ

            if rep == 0 and scorer is not None:
                c_end[chunk] = score_rgb(render_rgb(unwrapped).to(torch.uint8))[:clen]
            k_ever[chunk] += ever[:clen].cpu().numpy().astype(np.int64)
            n_bt = (S + n_slot - 1) // n_slot
            n_done = min(start + n_slot, S)
            print(f"[post-resume] rep {rep + 1}/{a.n_rep} batch {start // n_slot + 1}/{n_bt}"
                  f"（{n_done}/{S}）累计成功 {int(k_ever.sum())}/{n_done}，"
                  f"用时 {time.time() - t0:.0f}s", flush=True)

        done = S * (rep + 1)
        run = int(k_ever.sum())
        print(f"[post-resume] rep {rep + 1}/{a.n_rep} done，累计成功 {run}/{done}"
              f"（{run / done:.3f}），墙钟 {time.time() - t0:.0f}s", flush=True)

    print("\n===== 逐快照结果（C<τ，R 续跑）=====")
    print(f"{'idx':>6}  {'C_after':>8}  {'C_init':>8}  {'C_end':>8}  {'成功':>9}")
    for i, it in enumerate(items):
        k = int(k_ever[i])
        print(f"{it['index']:>6}  {ca[i]:>8.3f}  {c_init[i]:>8.3f}  {c_end[i]:>8.3f}"
              f"  {k:>4}/{a.n_rep}")

    an = None
    rows = []
    if scorer is None:
        print("[决策表] --no_c：无法统计 C 相关指标", flush=True)
    else:
        root_t = Path(a.test_dir)
        cid = f"carrot_{ci:02d}"
        snap_p = root_t / "step1" / cid / "snapshots.npz"
        lab_p = root_t / "step2" / cid / "results.npz"
        if not (snap_p.exists() and lab_p.exists()):
            print(f"[决策表] 未找到 {snap_p} 或 {lab_p}，跳过", flush=True)
        else:
            snap = np.load(snap_p, allow_pickle=True)
            lab = np.load(lab_p, allow_pickle=True)
            p = np.asarray(lab["p_success_hat"], np.float32).reshape(-1)
            sid = (np.asarray(lab["snapshot_index"], np.int64)
                   if "snapshot_index" in lab.files
                   else np.arange(len(p), dtype=np.int64))
            ok = np.ones(len(sid), bool)
            if a.filter_valid:
                ok &= (np.asarray(snap["on_table"]).astype(bool)[sid]
                       & np.asarray(snap["in_frame"]).astype(bool)[sid])
            sid, p = sid[ok], p[ok]
            with torch.no_grad():
                tt = torch.as_tensor(np.asarray(snap["text_emb"], np.float32)[sid], device=dev)
                ii = torch.as_tensor(np.asarray(snap["image_emb"], np.float32)[sid], device=dev)
                c_pre = torch.cat([scorer(tt[s:s + 512], ii[s:s + 512])
                                   for s in range(0, len(sid), 512)]).cpu().numpy()
            rmap = {int(it["index"]): (1 if int(k_ever[j]) > 0 else 0)
                    for j, it in enumerate(items)}
            an, rows = decision_counts(sid, p, c_pre, rmap, a.tau)
            _f = lambda x, y: f"{x}/{y} = {x / y:.3f}" if y else f"{x}/{y} = -"
            print("\n===== 决策/组合对比（计数，可跨物体相加）=====")
            print(f"可抓有效快照 {an['n_filtered']}；C<τ({a.tau}) {an['n_c_lt_tau']}；"
                  f"其中缺 R 结果 {an['r_missing_cnt']}")
            print(f"纯 VLA 成功                      {_f(an['vla_succ_cnt'], an['n_filtered'])}")
            print(f"C + (R 或 VLA) 成功              "
                  f"{_f(an['combined_succ_cnt'], an['n_filtered'])}")
            print(f"漏检（标签0 且 C≥τ，未触发 R）   "
                  f"{_f(an['label0_c_ge_tau_cnt'], an['label0_cnt'])}")
            print(f"误检（标签1 且 C<τ，白跑 R）     "
                  f"{_f(an['label1_c_lt_tau_cnt'], an['label1_cnt'])}")
            print(f"恢复率（标签0 且 C<τ 被救回）    "
                  f"{_f(an['recover_num'], an['recover_denom'])}")
            print(f"失败率（标签1 且 C<τ 搬运失败）  "
                  f"{_f(an['fail_num'], an['fail_denom'])}")

    total_k = int(k_ever.sum())
    total_n = len(items) * a.n_rep
    summary = {
        "carrot_idx": ci,
        "posts_dir": str(posts_dir),
        "test_dir": str(a.test_dir),
        "tau": float(a.tau),
        "n_r_tested": len(items),
        "n_rep": int(a.n_rep),
        "sigma": float(a.sigma),
        "episode_len": int(a.episode_len),
        "episode_id": episode_id,
        "obj_set": obj_set,
        "instruction": instruction,
        "r_rollout_cnt": int(total_n),
        "r_success_cnt": int(total_k),
        "r_snapshot_success_cnt": int((k_ever > 0).sum()),
        "mean_c_after": float(np.nanmean(ca)) if len(ca) else None,
        "mean_c_init": float(np.nanmean(c_init)) if scorer is not None else None,
        "mean_c_end": float(np.nanmean(c_end)) if scorer is not None else None,
    }
    if an is not None:
        summary.update(an)
    print("\n===== 汇总 =====")
    print(f"快照 {len(items)} 条 × {a.n_rep} 次 = {total_n} 次续跑；"
          f"成功 {total_k}/{total_n}，至少成功 1 次的快照 {(k_ever > 0).sum()}/{len(items)}")
    if scorer is not None:
        print(f"C_after={summary['mean_c_after']:.3f}  C_init={summary['mean_c_init']:.3f}  "
              f"C_end={summary['mean_c_end']:.3f}")
    if np.isfinite(succ_init).any():
        print(f"初始环境 success（t=0，未动作）：{np.nanmean(succ_init):.3f}")

    if not rows:
        for i, it in enumerate(items):
            rows.append({"index": int(it["index"]), "label": -1,
                         "c": round(float(ca[i]), 4), "c_lt_tau": 1,
                         "r_success": 1 if int(k_ever[i]) > 0 else 0})

    out = Path(a.out_json) if a.out_json else root / "bc" / f"carrot_{ci:02d}" / "resume_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"summary": summary, "snapshots": rows}, f, ensure_ascii=False, indent=2)
    print(f"结果已写入 {out}")


if __name__ == "__main__":
    main()
