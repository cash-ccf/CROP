# CROP: Capability-Gated Object Pose Restoration for Frozen VLA Policies

This repository contains only the **SimplerEnv-side code and dependencies**.

```
CROP/
├── README.md
├── .gitignore
├── patches/
│   └── openvla-action-only.patch
└── SimplerEnv/
    ├── dcap_post_resume.py        # resume the VLA from post-manipulation snapshots
    ├── dcap_export_patch.py       # (optional) recompute pre-pooling patch tokens
    ├── scripts/calc_statistics.py
    └── simpler_env/
        ├── probe_grasp_scan.py          # graspable-region scan
        ├── env_limits_scan.py           # camera field-of-view scan
        ├── dcap_step1.py                # snapshot sampling
        ├── dcap_step1_grasp_filter.py   # graspability filtering
        ├── dcap_step2.py                # snapshot labelling
        ├── dcap_bc_demo.py              # expert demonstrations for R
        ├── train_capability.py          # train C
        ├── train_recover.py             # train and evaluate R
        ├── dcap_container_probe.py, dcap_target_search.py, probe_*.py  # diagnostics
        └── env/, policies/, utils/      # env wrappers, VLA policies, replay buffer
```

## Directory layout

```
$ROOT/
├── CROP/                     # this repository (README + SimplerEnv code)
├── ManiSkill/                # from gen-robot/RL4VLA, provides PutOnPlateInScene25 and assets
├── openvla/                  # from gen-robot/RL4VLA, VLA inference and feature extraction
├── openvla-7b-rlvla-rl/      # HuggingFace weights (downloaded in step 2)
└── SimplerEnv/               # = CROP/SimplerEnv
```

All commands below are run inside **`$ROOT/SimplerEnv`**, except step 0, which sets up the layout.

---

## 1. Environment setup


```bash
# 0) Fetch the base repositories (ManiSkill and openvla; our SimplerEnv replaces the one of the same name)
export ROOT=$HOME/RL4VLA     # any writable directory works
git clone https://github.com/gen-robot/RL4VLA.git /tmp/RL4VLA-base
mkdir -p $ROOT
git clone <this repository URL> $ROOT/CROP
cp -r /tmp/RL4VLA-base/ManiSkill /tmp/RL4VLA-base/openvla $ROOT/
cp -r $ROOT/CROP/SimplerEnv $ROOT/SimplerEnv

# 1) conda environment
conda create -n CROP -y python=3.10
conda activate CROP

# 2) PyTorch (same requirement as openvla)
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
  --index-url https://download.pytorch.org/whl/cu121

# 3) Base packages
cd $ROOT/openvla && pip install -e . && cd ..
pip install -U tyro
pip install datasets==3.3.2

# 4) openvla patch: add an action_only branch to get_action (dcap_step2 uses it to save memory)
cd $ROOT/openvla && git apply $ROOT/CROP/patches/openvla-action-only.patch && cd ..

# 5) flash-attn (pick the wheel matching your CUDA and torch version)
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install flash_attn-2.7.4.post1+cu12torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
rm flash_attn-2.7.4.post1+cu12torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# 6) ManiSkill / SimplerEnv (editable install)
cd $ROOT/ManiSkill && pip install -e . && cd ..
cd $ROOT/SimplerEnv && pip install -e . && cd ..

# 7) Extra dependencies of this repository (plotting, video, grasp geometry)
pip install matplotlib opencv-python imageio scipy pyyaml scikit-learn

# Optional (if rendering fails on Ubuntu 22.04)
# sudo apt-get install libglvnd-dev
```

Verification:

```bash
cd $ROOT/SimplerEnv
python -c "import mani_skill, simpler_env, torch; print(torch.cuda.is_available())"
python -c "import gymnasium as gym, mani_skill; gym.make('PutOnPlateInScene25Main-v3', num_envs=1)"
```

## 2. Download pretrained models

The main policy is a 7B OpenVLA after RL post-training. The action unnormalization key is `bridge_orig`, and the weights and their statistics must come from the same checkpoint.

```bash
pip install "huggingface_hub[cli]"
huggingface-cli download gen-robot/openvla-7b-rlvla-rl \
  --local-dir $ROOT/openvla-7b-rlvla-rl
```

This is about 15 GB. Optional checkpoints, useful for sweeping the intervention-rate versus success-rate curve under different capability boundaries:

```bash
huggingface-cli download gen-robot/openvla-7b-rlvla-warmup  --local-dir $ROOT/openvla-7b-rlvla-warmup   # sft key: sft
huggingface-cli download gen-robot/openvla-7b-rlvla-sft_16k --local-dir $ROOT/openvla-7b-rlvla-sft_16k  # sft key: sft
```

> `--vla_unnorm_key` is `bridge_orig` for the rl and warmup checkpoints and `sft` for the sft checkpoints.

---

## 3. Training data construction

### 3.1 Determine the sampling region

A sampling point must be both visible to the camera and graspable by the scripted grasp primitive. Two probes mark out this region.

```bash
cd $ROOT/SimplerEnv

# (1) Graspable-region scan: drop the object at each grid point in the base frame and try the grasp primitive from multiple angles.
#     Produces dcap/grasp_scan.npz / .yaml (grasp heatmap, graspable footprint, grasp rate by c2b bin).
CUDA_VISIBLE_DEVICES=0 python simpler_env/probe_grasp_scan.py \
  --env_id PutOnPlateInScene25Main-v3 \
  --grasp_yaws_deg 0,45,90,135,22.5,67.5,112.5,157.5 \
  --grasp_approach_pitch_deg 0,20,-20 \
  --grasp_max_attempts_near 0 --grasp_max_attempts_mid 0 --grasp_max_attempts_far 0 \
  --num_envs 50 \
  --out dcap/grasp_scan

# (2) Camera coverage: evaluate in_frame AND on_table for 3rd_view_camera on a 2D grid in the base frame.
#     Produces env_limits/ (field-of-view boundary), used to clip the four edges of the sampling rectangle.
CUDA_VISIBLE_DEVICES=0 python simpler_env/env_limits_scan.py \
  --mode fov \
  --env_id PutOnPlateInScene25Main-v3 \
  --source_name hamburger --target_name plate \
  --num_envs 30 \
  --fov_x_min -0.77 --fov_x_max -0.05 \
  --fov_y_min -0.71 --fov_y_max 0.56 \
  --fov_nx 12 --fov_ny 24 \
  --record_dir env_limits
```

Measured ranges. The object sampling region is `x` in `[-0.4427, -0.181]` and `y` in `[-0.3235, 0.17]`. The nominal container region is `x` in `[-0.382, -0.232]` and `y` in `[-0.103, 0.047]`. These two rectangles are used directly in the commands of Section 3.2.

### 3.2 Sampling

```bash
CUDA_VISIBLE_DEVICES=0 python simpler_env/dcap_step1.py \
  --env_id PutOnPlateInScene25Main-v3 \
  --carrot_idx 0 2 4 6 8   \
  --target_name plate \
  --x_min -0.4427 --x_max -0.181 --y_min -0.3235 --y_max 0.17 \
  --plate_x_min -0.382 --plate_x_max -0.232 --plate_y_min -0.103 --plate_y_max 0.047 \
  --num_plates 36 --num_points 2000 --obj_candidates 2500 --jitter_cells 1.0 \
  --random-yaw \
  --min_carrot_plate_dist 0.02 \
  --num_envs 24 --infer_batch 24 \
  --no-save-token_features \
  --save-position-map \
  --vla_path ../openvla-7b-rlvla-rl --vla_unnorm_key bridge_orig \
  --seed 0 \
  --record_dir dcap
```

Outputs under `dcap/step1/carrot_XX/`:

| File | Contents |
| --- | --- |
| `snapshots.npz` | Per snapshot, `text_emb[4096]`, `image_emb[2176]`, the canonical 224x224 image, object and container pose and geometry, measured `carrot_x/y` after settling, `yaw_deg`, `on_table`, `in_frame`, and related fields |
| `stats.yaml` | `episode_id`, `obj_set`, `instruction`, sampling region and landing statistics |
| `position_map.pdf` | Third-person view with the projected sampling rectangle and measured landing points, for checking the sampling region |
| `raw_images/` | 640x480 raw image of the first snapshot, for checking the table, camera, and landing pose |

Notes. `--carrot_idx` takes one object per run, so rerun with a different index to collect more data. `--num_points` is the number of snapshots written to disk; if there are not enough candidates, the script asks you to raise `--obj_candidates`. Boolean switches take a flag only, without a value, as in `--random-yaw` and `--no-random_yaw`.

### 3.3 Graspability filtering


```bash
CUDA_VISIBLE_DEVICES=0 python -u simpler_env/dcap_step1_grasp_filter.py \
  --env_id PutOnPlateInScene25Main-v3 \
  --record_dir dcap \
  --carrot_idx 0 2 4 6 8 \
  --num_envs 64 \
  2>&1 | tee dcap_grasp_filter.log
```

Outputs `dcap/step1/carrot_XX/grasp_filter.npz` with `index`, `graspable`, `first_ok_angle`, `angles_yaw_rel`, and `angles_pitch`, plus `grasp_filter.yaml` (grasp rate and c2b bins) and `grasp_filter_map.pdf`. Downstream, `dcap_step2.py --grasp_filter` labels only snapshots with `graspable=True`, and `dcap_bc_demo.py` reuses the angles verified here.

### 3.4 Labelling

```bash
CUDA_VISIBLE_DEVICES=0 python -u simpler_env/dcap_step2.py \
  --env_id PutOnPlateInScene25Main-v3 \
  --carrot_idx 0 2 4 6 8 \
  --snapshot_stride 1 \
  --sigmas 0.0001 \
  --grasp_filter \
  --n_rollouts 10 \
  --early_stop_check 5 \
  --num_envs 64 --infer_batch 64 \
  --no_save_video \
  --vla_path ../openvla-7b-rlvla-rl --vla_unnorm_key bridge_orig \
  --episode_len 40 \
  --record_dir dcap_test \
  --seed 0 \
  2>&1 | tee dcap_step2.log
```

> For the test set, change `--record_dir` to `dcap_test`, keeping the same command and object index, which yields `dcap_test/step2/carrot_XX/results.npz`.
> Training and calibration use `dcap/step2/...`, while testing uses an independently collected `dcap_test/`. The two snapshot sets do not overlap.

Outputs `results.npz` with `p_success_hat` (a 0/1 soft label), `k_ever`, `reps_used`, and `snapshot_index`.

### 3.5 Demonstration generation



- **T1** is the high-C candidate closest to the base, and every snapshot gets one demonstration that moves it to T1.
- **T2** is the nearest high-C point at least `--search_pair_min_sep` away from T1, collected only when T1 lands close to the container.

```bash
CUDA_VISIBLE_DEVICES=0 python -u simpler_env/dcap_bc_demo.py \
  --carrot_idx 0 2 4 6 8 --out_subdir bc \
  --grid_step 0.02 \
  --search_pair_c 0.75 --search_pair_min_sep 0.14 \
  --batch_slots 128 \
  --transport_dq_max 0.18 --transport_dcart_max 0.06 \
  --num_envs 128 --infer_batch 128 \
  --no-save_step_images \
  --vla_path ../openvla-7b-rlvla-rl --vla_unnorm_key bridge_orig \
  --tau 2.0 \
  --record_dir dcap 2>&1 | tee -a dcap_bc_8.log
```

Outputs under `dcap/bc/carrot_XX/`. The `demos/t1|t2/demo_XXXXX.npz` files hold `actions[T,7]`, `phase[T]`, `image_emb[T,2176]`, and `c_before/c_target/c_after`. The `posts/t1|t2/snapshots.npz` files hold the post-manipulation snapshots. There are also `global_target.json` (T1/T2 cache), `infeasible.jsonl`, `status.jsonl`, and `stats.yaml`.
`--tau 2.0` disables filtering, so demonstrations are built for all graspable snapshots. Use `--tau 0.7` to build data only for snapshots that actually need recovery.

---

## 4. Training module C


```bash
cd $ROOT/SimplerEnv
python -u simpler_env/train_capability.py \
  --carrot_idx 0 2 4 6 8 --test_carrot_idx 0 2 4 6 8 \
  --record_dir dcap --out_subdir capability \
  --epochs 200 --cal_ratio 0.2 --test_ratio 0 \
  --test_dir dcap_test --tau 0.7 \
  2>&1 | tee train_c_tex-img.log
```

- Outputs `dcap/capability/carrot_multi/capability.pt` and `report.json`, which holds overall and per-object AUROC, AP, ECE, the three rates, a tau sweep, and split sizes. Single-object training writes `capability/carrot_XX/capability.pt`.

## 5. Training module R


```bash
CUDA_VISIBLE_DEVICES=0 python -u simpler_env/train_recover.py --stage bc \
  --carrot_idx 0 2 4 6 8 --record_dir dcap --out_subdir recover \
  --trunk_split 3 6 \
  --frame_stack 4 --temporal attn --t_layers 1 --t_heads 4 --prop_hist 1 \
  --act_mode delta --chunk 1 --phase_head --phase_adv \
  --phase_min_age 1 1 1 1 3 1 3 1 0 \
  --phase_gate_arrive 2 2 2 2 2 2 2 2 2 \
  --trunk_groups 3 --hidden 512 --n_hidden 3 \
  --phase_lock 111111 111111 000001 111111 111111 111111 111111 000000 000000 \
  --wp_from 5 \
  --bc_epochs 150 --bc_batch 4096 --bc_lr 1e-3 --bc_val_frac 0 \
  2>&1 | tee dcap_recover.log
```

- Outputs `dcap/recover/carrot_multi/bc.pt`.

## 6. Evaluation

### 6.1 Closed-loop evaluation of R


```bash
cd $ROOT/SimplerEnv
for c in 0 2 4 6 8; do
python -u simpler_env/train_recover.py --stage eval \
  --carrot_idx $c --record_dir dcap --out_subdir recover \
  --init_ckpt $ROOT/SimplerEnv/dcap/recover/carrot_multi/bc.pt \
  --test_dir dcap_test --tau 0.7 \
  --num_envs 32 --T_R 90 \
  --video_n 20 --video_fps 5 --video_slow 3 \
  --vla_path ../openvla-7b-rlvla-rl --vla_unnorm_key bridge_orig \
  2>&1 | tee dcap_eval_bc_v6_c$c.log
done
```

Outputs under `dcap/recover/carrot_XX/`. The `eval_<tag>.npz` file stores per-snapshot `C_before` and `C_after`, landing pose, orientation, and per-phase step counts. There are also `eval_<tag>_xyyaw.png` and videos, plus **`posts/snapshots.npz`**, which holds the post-manipulation state, `index`, `c_before`, `c_after`, `yaw_deg`, and `carrot_x/y`.

### 6.2 Handing control back to the VLA (`dcap_post_resume.py`)

```bash
cd $ROOT/SimplerEnv
python -u dcap_post_resume.py \
  --carrot_idx 0 \
  --posts_subdir $ROOT/SimplerEnv/dcap/recover/carrot_00/posts \
  --out_json dcap/recover/carrot_00/resume_result.json \
  --n_rep 1 --sigma 0.0001 \
  --episode_len 40 \
  --num_envs 64 --infer_batch 64 \
  --vla_path ../openvla-7b-rlvla-rl --vla_unnorm_key bridge_orig \
  --record_dir dcap 2>&1 | tee dcap_post_resume.log
```
