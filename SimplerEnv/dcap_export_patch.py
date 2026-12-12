import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "simpler_env"))

from dcap_step1 import _compute_image_features, _resolve_base_vla  # noqa: E402
from simpler_env.dcap_step2 import Args  # noqa: E402
from simpler_env.policies.openvla.openvla_train import OpenVLAPolicy  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--carrot_idx", type=int, nargs="+", required=True)
    p.add_argument("--record_dir", type=str, default="dcap")
    p.add_argument("--step1_subdir", type=str, default="step1")
    p.add_argument("--out_name", type=str, default="patch_tokens.npy")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    p.add_argument("--limit", type=int, default=0, help=">0 时只处理前 N 张（冒烟测试用）")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no_check", action="store_true", help="跳过与 image_emb 的一致性核对")
    p.add_argument("--vla_path", type=str, default="../openvla-7b-rlvla-rl")
    p.add_argument("--vla_unnorm_key", type=str, default="bridge_orig")
    return p.parse_args()


def build_policy(a):
    args = Args(num_envs=1, episode_len=1, infer_batch=int(a.batch), seed=0,
                record_dir=a.record_dir, carrot_idx=tuple(a.carrot_idx),
                obj_set="train", overlay_id=0,
                vla_path=a.vla_path, vla_unnorm_key=a.vla_unnorm_key, save_video=False)
    policy = OpenVLAPolicy(args, device_id=0)
    policy.prep_rollout()
    base_vla = _resolve_base_vla(policy.vla)
    return policy, base_vla


def export_one(policy, base_vla, step1_dir: Path, a) -> Path:
    snap_path = step1_dir / "snapshots.npz"
    if not snap_path.exists():
        print(f"[patch] 跳过 {step1_dir}（无 snapshots.npz）", flush=True)
        return None
    z = np.load(snap_path, allow_pickle=True)
    images = np.asarray(z["images"])
    n_all = len(images)
    n = n_all if a.limit <= 0 else min(int(a.limit), n_all)

    with open(step1_dir / "stats.yaml") as f:
        instruction = str(yaml.safe_load(f)["instruction"])

    out_path = step1_dir / a.out_name
    if out_path.exists() and not a.overwrite:
        print(f"[patch] 已存在 {out_path}，加 --overwrite 才会覆盖", flush=True)
        return out_path

    dtype = np.float16 if a.dtype == "float16" else np.float32
    outs = None
    cos_all = []
    t0 = time.time()
    for s in range(0, n, int(a.batch)):
        ch = images[s:s + int(a.batch)]
        ch_t = torch.as_tensor(np.ascontiguousarray(ch), dtype=torch.uint8)
        pooled, patch = _compute_image_features(
            policy, base_vla, ch_t, [instruction] * len(ch), np.float32, need_patch=True)
        if outs is None:
            p_dim, v_dim = patch.shape[1], patch.shape[2]
            outs = np.lib.format.open_memmap(out_path, mode="w+", dtype=dtype,
                                             shape=(n, p_dim, v_dim))
            print(f"[patch] {step1_dir.name}: N={n}  patch=({p_dim},{v_dim})  "
                  f"dtype={a.dtype}  约 {n * p_dim * v_dim * np.dtype(dtype).itemsize / 2**30:.2f} GB",
                  flush=True)
        outs[s:s + len(ch)] = patch.astype(dtype)
        outs.flush()
        if not a.no_check and "image_emb" in z.files:
            ref = np.asarray(z["image_emb"][s:s + len(ch)], dtype=np.float32)
            got = pooled.reshape(len(ch), -1)
            if got.shape == ref.shape:
                c = (got * ref).sum(1) / (
                    np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1) + 1e-8)
                cos_all.extend(c.tolist())
        print(f"[patch]   {s + len(ch)}/{n}  累计 {time.time() - t0:.0f}s", flush=True)

    if outs is not None:
        outs.flush()
        del outs
    print(f"[patch] 写出 {out_path}（{n} 条，行序与 snapshots.npz 一致）", flush=True)
    if cos_all:
        c = np.asarray(cos_all)
        print(f"[patch] 一致性：mean(patch) vs 落盘 image_emb 余弦 "
              f"min={c.min():.4f} mean={c.mean():.4f}（应 ≥0.99；明显偏低说明预处理口径不一致）",
              flush=True)
    return out_path


def main():
    a = parse_args()
    torch.manual_seed(0)
    policy, base_vla = build_policy(a)
    root = Path(a.record_dir) / a.step1_subdir
    for ci in a.carrot_idx:
        export_one(policy, base_vla, root / f"carrot_{ci:02d}", a)


if __name__ == "__main__":
    main()
