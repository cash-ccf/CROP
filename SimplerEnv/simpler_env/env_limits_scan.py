import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tyro


@dataclass
class Args:
    mode: Literal["reach", "fov"] = "reach"

    env_id: str = "PutOnPlateInScene25Main-v3"
    num_envs: int = 30
    episode_len: int = 80
    seed: int = 0

    source_name: str = "hamburger"
    target_name: str = "plate"

    obj_set: str = "train"  # train / test / all
    overlay_id: int = 0
    episode_id: int = -1
    pos_id: int = -1

    axis: Literal["x", "y"] = "y"
    sign: int = 1
    num_points: int = 60
    d_min: float = 0.07
    d_max: float = 0.70

    ik_seeds: int = 6
    ik_jitter: float = 1.2
    ik_orient_samples: int = 8
    reach_thresh: float = 0.01

    margin_px: int = 8
    fov_x_min: float = -0.77
    fov_x_max: float = -0.05
    fov_y_min: float = -0.71
    fov_y_max: float = 0.56
    fov_nx: int = 12
    fov_ny: int = 24

    record_dir: str = "env_limits"


def main():
    args = tyro.cli(Args)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import random

    import numpy as np
    import torch
    import yaml
    from mani_skill.utils.structs.pose import Pose

    from simpler_env.env.simpler_wrapper import SimlerWrapper

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.mode == "fov":
        gx = np.linspace(args.fov_x_min, args.fov_x_max, args.fov_nx, dtype=np.float64)
        gy = np.linspace(args.fov_y_min, args.fov_y_max, args.fov_ny, dtype=np.float64)
        points = [(float(gx[ix]), float(gy[iy]), int(ix), int(iy))
                  for iy in range(args.fov_ny) for ix in range(args.fov_nx)]
        place_mode = "base_xy"
    else:
        offs = np.linspace(args.d_min, args.d_max, args.num_points, dtype=np.float64)
        points = [(float(o), float(o), int(i), 0) for i, o in enumerate(offs)]
        place_mode = "plate_axis"
    total = len(points)
    n = min(args.num_envs, total)
    assert total >= 1
    num_batches = (total + n - 1) // n
    args.num_envs = n
    print(
        f"[limits] mode={args.mode} place_mode={place_mode} total points={total}, "
        f"parallel envs/batch={n}, batches={num_batches}"
    )

    wrapper = SimlerWrapper(args, unnorm_state=None)
    env = wrapper.env
    unwrapped = env.unwrapped
    dev = unwrapped.device

    mdb_c = unwrapped.model_db_carrot
    mdb_p = unwrapped.model_db_plate
    carrot_names = unwrapped.carrot_names
    plate_names = unwrapped.plate_names

    def _find_name_idx(names, mdb, target):
        hits = [i for i, k in enumerate(names) if mdb[k].get("name") == target]
        if len(hits) != 1:
            raise RuntimeError(f"asset name '{target}' -> indices {hits} (expected exactly 1)")
        return hits[0]

    carrot_idx = _find_name_idx(carrot_names, mdb_c, args.source_name)
    plate_idx = _find_name_idx(plate_names, mdb_p, args.target_name)
    print(
        f"[limits] carrot idx={carrot_idx} ({carrot_names[carrot_idx]}), "
        f"plate idx={plate_idx} ({plate_names[plate_idx]})"
    )

    if args.obj_set == "train":
        lc, lc_offset, lo, lo_offset = 16, 0, 16, 0
    elif args.obj_set == "test":
        lc, lc_offset, lo, lo_offset = 9, 16, 5, 16
    elif args.obj_set == "all":
        lc, lc_offset, lo, lo_offset = 25, 0, 21, 0
    else:
        raise ValueError(f"Unknown obj_set: {args.obj_set}")

    lp = len(plate_names)
    l1 = len(unwrapped.xyz_configs)
    l2 = len(unwrapped.quat_configs)

    if args.episode_id is not None and args.episode_id >= 0:
        episode_id = int(args.episode_id)
    else:
        rel_carrot = carrot_idx - lc_offset
        rel_overlay = args.overlay_id - lo_offset
        assert 0 <= rel_carrot < lc, f"carrot idx {carrot_idx} not in obj_set {args.obj_set}"
        assert 0 <= rel_overlay < lo, f"overlay {args.overlay_id} not in obj_set {args.obj_set}"
        episode_id = rel_carrot * (lp * lo * l1 * l2) + rel_overlay * (l1 * l2)
        if args.pos_id >= 0:
            assert 0 <= args.pos_id < l1, f"pos_id {args.pos_id} out of range [0,{l1 - 1}]"
            episode_id += int(args.pos_id) * l2
            print(
                f"[limits] pos_id={args.pos_id} override -> episode_id={episode_id} "
                f"(pos grid l1={l1}, quat l2={l2})"
            )
    print(f"[limits] fixed episode_id={episode_id} (identical for all {n} slots)")

    expected_instruction = f"put {args.source_name} on {args.target_name}"
    eid = torch.full((n,), int(episode_id), dtype=torch.long, device=dev)
    _p_base0 = unwrapped.agent.robot.pose.p.to(torch.float32)
    base_x_f, base_y_f = float(_p_base0[0, 0]), float(_p_base0[0, 1])

    arm_kin = unwrapped.agent.controller.controllers["arm"].kinematics
    init_qpos = torch.as_tensor(
        np.asarray(unwrapped.initial_qpos), device=dev, dtype=torch.float32
    )
    dof = int(init_qpos.shape[-1])

    entries = []
    src_key = tgt_key = None
    keys_printed = False
    keys_printed_geo = False

    for batch_i, start in enumerate(range(0, total, n)):
        chunk = points[start:start + n]
        clen = len(chunk)
        chunk_pad = chunk + [chunk[-1]] * (n - clen)
        if place_mode == "base_xy":
            tx = torch.tensor([c[0] for c in chunk_pad], device=dev, dtype=torch.float32)
            ty = torch.tensor([c[1] for c in chunk_pad], device=dev, dtype=torch.float32)
        else:
            d_offsets = torch.tensor([c[0] for c in chunk_pad], device=dev, dtype=torch.float32)

        if place_mode == "base_xy":
            _pt = (f"({chunk[0][0]:+.3f},{chunk[0][1]:+.3f}) -> "
                   f"({chunk[-1][0]:+.3f},{chunk[-1][1]:+.3f})")
        else:
            _pt = f"d {chunk[0][0]:.4f} -> {chunk[-1][0]:.4f}"
        print(
            f"\n[limits] ===== batch {batch_i + 1}/{num_batches} : points "
            f"{start}..{start + clen - 1} ({_pt}) ====="
        )

        obs, _info = env.reset(
            seed=args.seed,
            options={"obj_set": args.obj_set, "episode_id": eid},
        )

        sel_c = unwrapped.select_carrot_ids.reshape(-1)
        sel_p = unwrapped.select_plate_ids.reshape(-1)
        assert bool((sel_c == carrot_idx).all()), (
            f"selected carrot ids {sel_c.unique().tolist()} != {carrot_idx}"
        )
        assert bool((sel_p == plate_idx).all()), (
            f"selected plate ids {sel_p.unique().tolist()} != {plate_idx}"
        )

        unwrapped.source_obj_name = carrot_names[carrot_idx]
        unwrapped.target_obj_name = plate_names[plate_idx]
        instruction = unwrapped.get_language_instruction()
        assert all(ins == expected_instruction for ins in instruction), (
            f"instruction mismatch: {instruction[:3]} != '{expected_instruction}'"
        )

        src_key = unwrapped.source_obj_name
        tgt_key = unwrapped.target_obj_name
        carrot_actor = unwrapped.objs_carrot[src_key]
        plate_actor = unwrapped.objs_plate[tgt_key]

        p_plate = plate_actor.pose.p.clone().to(torch.float32)
        q_plate = plate_actor.pose.q.clone().to(torch.float32)
        p_carrot = carrot_actor.pose.p.clone().to(torch.float32)
        q_carrot = carrot_actor.pose.q.clone().to(torch.float32)

        p_new = p_carrot.clone()
        if place_mode == "base_xy":
            p_new[:, 0] = base_x_f + tx
            p_new[:, 1] = base_y_f + ty
        else:
            off = float(args.sign) * d_offsets
            if args.axis == "x":
                p_new[:, 0] = p_plate[:, 0] + off
                p_new[:, 1] = p_plate[:, 1]
            elif args.axis == "y":
                p_new[:, 0] = p_plate[:, 0]
                p_new[:, 1] = p_plate[:, 1] + off
            else:
                raise ValueError(f"Unknown axis: {args.axis}")
        p_new[:, 2] = p_carrot[:, 2]
        carrot_actor.set_pose(Pose.create_from_pq(p=p_new, q=q_carrot))
        plate_actor.set_pose(Pose.create_from_pq(p=p_plate, q=q_plate))

        unwrapped._settle(0.5)
        if place_mode == "base_xy":
            _c_lin = carrot_actor.linear_velocity.to(torch.float32)
            _c_ang = carrot_actor.angular_velocity.to(torch.float32)
            if float(torch.linalg.norm(_c_lin)) > 1e-3 or float(torch.linalg.norm(_c_ang)) > 1e-2:
                unwrapped._settle(6)
        unwrapped.agent.robot.set_pose(unwrapped.initial_robot_pos)
        unwrapped.agent.reset(init_qpos=unwrapped.initial_qpos)
        if unwrapped.gpu_sim_enabled:
            unwrapped.scene._gpu_apply_all()
            unwrapped.scene.px.gpu_update_articulation_kinematics()
            unwrapped.scene._gpu_fetch_all()

        dist = torch.linalg.norm(
            (carrot_actor.pose.p - plate_actor.pose.p)[:, :2], dim=1
        ).to(torch.float32)

        p_carrot_w = carrot_actor.pose.p.to(torch.float32)
        p_plate_w = plate_actor.pose.p.to(torch.float32)
        p_base_w = unwrapped.agent.robot.pose.p.to(torch.float32)
        c2b = torch.linalg.norm((p_carrot_w - p_base_w)[:, :2], dim=1).to(torch.float32)
        p2b = torch.linalg.norm((p_plate_w - p_base_w)[:, :2], dim=1).to(torch.float32)
        cwx = p_carrot_w[:, 0].cpu().numpy().tolist()
        cwy = p_carrot_w[:, 1].cpu().numpy().tolist()
        pwx = p_plate_w[0, 0].cpu().item()
        pwy = p_plate_w[0, 1].cpu().item()
        bx, by = p_base_w[0, 0].cpu().item(), p_base_w[0, 1].cpu().item()
        c2b_l = c2b.cpu().numpy().tolist()
        p2b_l = p2b.cpu().numpy().tolist()
        dz_w = (p_carrot_w - p_plate_w)[:, 2].to(torch.float32)
        dz_l = dz_w.cpu().numpy().tolist()
        ot_l = (dz_w.abs() < 0.05).cpu().numpy().astype(int).tolist()
        if not keys_printed_geo:
            print(
                f"[limits] world refs: robot_base=({bx:.4f},{by:.4f})  "
                f"plate=({pwx:.4f},{pwy:.4f})  plate_to_base_dist={p2b_l[0]:.4f}  "
                f"(scene grid center=(-0.16,0), half_edge=0.075)"
            )
            keys_printed_geo = True

        if not keys_printed:
            print("[limits] obs['sensor_data']['3rd_view_camera'].keys() =",
                  list(obs["sensor_data"]["3rd_view_camera"].keys()))
            seg_probe = obs["sensor_data"]["3rd_view_camera"].get("segmentation", None)
            if seg_probe is not None:
                print("[limits] segmentation shape/dtype =",
                      tuple(seg_probe.shape), seg_probe.dtype)
            rgb_probe = obs["sensor_data"]["3rd_view_camera"]["rgb"]
            print("[limits] rgb shape/dtype =", tuple(rgb_probe.shape), rgb_probe.dtype)
            print("[limits] carrot per_scene_id =", carrot_actor.per_scene_id.tolist())
            keys_printed = True

        if args.mode == "reach":
            to_base = unwrapped.agent.robot.pose.inv()
            obj_b = (
                to_base * Pose.create_from_pq(p=carrot_actor.pose.p.to(torch.float32))
            ).p.to(torch.float32)
            tcp_q_default = (to_base * unwrapped.agent.tcp.pose).q.to(torch.float32)  # [n,4]

            orient_quats = [tcp_q_default]
            n_extra = max(0, args.ik_orient_samples - 1)
            if n_extra > 0:
                gen = torch.Generator(device=dev)
                gen.manual_seed(int(args.seed) + 7)
                for _ in range(n_extra):
                    qq = torch.randn((n, 4), generator=gen, device=dev)
                    orient_quats.append(qq / qq.norm(dim=1, keepdim=True))

            base_q0 = init_qpos.reshape(1, -1).repeat(n, 1)
            q0_list = [base_q0]
            gq = torch.Generator(device=dev)
            gq.manual_seed(int(args.seed) + 13)
            for _ in range(max(0, args.ik_seeds - 1)):
                jit = (torch.rand((n, dof), generator=gq, device=dev) - 0.5) * (2 * args.ik_jitter)
                q0_list.append(base_q0 + jit)

            best_fixed = torch.full((n,), float("inf"), device=dev, dtype=torch.float32)
            best_free = torch.full((n,), float("inf"), device=dev, dtype=torch.float32)
            for oi, q_tgt in enumerate(orient_quats):
                tgt_pose = Pose.create_from_pq(p=obj_b, q=q_tgt)
                for q0 in q0_list:
                    sol = arm_kin.compute_ik(tgt_pose, q0, pos_only=False)
                    fk = arm_kin.compute_fk(sol)
                    resid = torch.linalg.norm(fk.p - obj_b, dim=1).to(torch.float32)
                    best_free = torch.minimum(best_free, resid)
                    if oi == 0:
                        best_fixed = torch.minimum(best_fixed, resid)

            reached_fixed = (best_fixed <= args.reach_thresh)
            reached_free = (best_free <= args.reach_thresh)
            bf = best_fixed.detach().cpu().numpy().tolist()
            br = best_free.detach().cpu().numpy().tolist()
            rf = reached_fixed.cpu().numpy().astype(int).tolist()
            rr = reached_free.cpu().numpy().astype(int).tolist()
            d_list = dist.detach().cpu().numpy().tolist()

            for i in range(clen):
                entries.append(
                    dict(
                        index=start + i,
                        target_d=round(float(chunk[i][0]), 6),
                        distance=round(float(d_list[i]), 6),
                        carrot_xy=[round(cwx[i], 6), round(cwy[i], 6)],
                        carrot_to_base_dist=round(float(c2b_l[i]), 6),
                        ik_resid_fixed=round(float(bf[i]), 6),
                        ik_resid_free=round(float(br[i]), 6),
                        reached_fixed=int(rf[i]),
                        reached_free=int(rr[i]),
                    )
                )

        else:
            obs_r = unwrapped.get_obs()
            cam = obs_r["sensor_data"]["3rd_view_camera"]
            rgb = cam["rgb"].to(torch.uint8)
            seg = cam["segmentation"]  # [n,H,W,1]
            H, W = int(rgb.shape[1]), int(rgb.shape[2])
            seg2 = seg[..., 0]  # [n,H,W]
            carrot_id = carrot_actor.per_scene_id.to(seg2.dtype)  # [n]
            d_list = dist.detach().cpu().numpy().tolist()

            n_pix_l, bbox_l, c_l, fif_l, cif_l = [], [], [], [], []
            for i in range(n):
                m = seg2[i] == carrot_id[i]  # [H,W] bool
                n_pix = int(m.sum().item())
                if n_pix > 0:
                    ys, xs = torch.nonzero(m, as_tuple=True)
                    x0, x1 = int(xs.min()), int(xs.max())
                    y0, y1 = int(ys.min()), int(ys.max())
                    cx, cy = float(xs.to(torch.float32).mean()), float(ys.to(torch.float32).mean())
                else:
                    x0 = y0 = x1 = y1 = -1
                    cx = cy = float("nan")
                fully_in = (n_pix > 0 and x0 >= args.margin_px and y0 >= args.margin_px
                            and x1 <= W - 1 - args.margin_px and y1 <= H - 1 - args.margin_px)
                center_in = (n_pix > 0 and 0 <= cx < W and 0 <= cy < H)
                n_pix_l.append(n_pix)
                bbox_l.append([x0, y0, x1, y1])
                c_l.append((cx, cy))
                fif_l.append(int(fully_in))
                cif_l.append(int(center_in))

            if batch_i == 0:
                print(f"[limits] image size (H,W)=({H},{W}); margin_px={args.margin_px}")
                print(f"[limits] carrot pixel counts (first {clen} slots) = {n_pix_l[:clen]}")

            for i in range(clen):
                e = dict(
                    index=start + i,
                    target_d=(round(float(chunk[i][0]), 6) if place_mode == "plate_axis"
                              else round(float(c2b_l[i]), 6)),
                    distance=round(float(d_list[i]), 6),
                    carrot_xy=[round(cwx[i], 6), round(cwy[i], 6)],
                    carrot_to_base_dist=round(float(c2b_l[i]), 6),
                    n_pixels=int(n_pix_l[i]),
                    bbox=[int(v) for v in bbox_l[i]],
                    cx=(None if np.isnan(c_l[i][0]) else round(float(c_l[i][0]), 3)),
                    cy=(None if np.isnan(c_l[i][1]) else round(float(c_l[i][1]), 3)),
                    fully_in_frame=int(fif_l[i]),
                    center_in_frame=int(cif_l[i]),
                    carrot_dz=round(float(dz_l[i]), 6),
                    on_table=int(ot_l[i]),
                )
                if place_mode == "base_xy":
                    e["x_offset"] = round(float(chunk[i][0]), 6)
                    e["y_offset"] = round(float(chunk[i][1]), 6)
                    e["grid_ix"] = int(chunk[i][2])
                    e["grid_iy"] = int(chunk[i][3])
                entries.append(e)

    entries.sort(key=lambda e: e["distance"])

    ref = {
        "robot_base_xy": [round(bx, 6), round(by, 6)],
        "plate_xy": [round(pwx, 6), round(pwy, 6)],
        "plate_to_base_dist": round(float(p2b_l[0]), 6),
        "grid_center_xy": [-0.16, 0.0],
        "grid_half_edge": 0.075,
    }
    if args.mode == "reach":
        fixed_d = [e for e in entries if e["reached_fixed"] == 1]
        free_d = [e for e in entries if e["reached_free"] == 1]
        max_reach_fixed = max((e["distance"] for e in fixed_d), default=None)
        max_reach_free = max((e["distance"] for e in free_d), default=None)
        c2b_at_free = max((e["carrot_to_base_dist"] for e in free_d), default=None)
        c2b_at_fixed = max((e["carrot_to_base_dist"] for e in fixed_d), default=None)
        summary = {
            "n_reached_fixed": sum(e["reached_fixed"] for e in entries),
            "n_reached_free": sum(e["reached_free"] for e in entries),
            "max_reach_distance": (max_reach_free if max_reach_free is not None else max_reach_fixed),
            "max_reach_distance_fixed_ori": max_reach_fixed,
            "max_reach_distance_free_ori": max_reach_free,
            "max_reach_carrot_to_base_dist_free_ori": c2b_at_free,
            "max_reach_carrot_to_base_dist_fixed_ori": c2b_at_fixed,
            "all_reached": bool(all(e["reached_free"] for e in entries)),
            "none_reached": bool(all(e["reached_free"] == 0 for e in entries)),
        }
    else:
        def _bbox2(cells):
            if not cells:
                return None
            return [round(min(c[0] for c in cells), 4), round(max(c[0] for c in cells), 4),
                    round(min(c[1] for c in cells), 4), round(max(c[1] for c in cells), 4)]

        nx, ny = args.fov_nx, args.fov_ny
        fov_map = [["."] * nx for _ in range(ny)]
        for e in entries:
            ix, iy = e["grid_ix"], e["grid_iy"]
            if e["fully_in_frame"] and e["on_table"]:
                fov_map[iy][ix] = "I"
            elif e["on_table"]:
                fov_map[iy][ix] = "T"
            elif e["fully_in_frame"]:
                fov_map[iy][ix] = "i"
        fif_cells = [(e["x_offset"], e["y_offset"]) for e in entries if e["fully_in_frame"] == 1]
        eff_cells = [(e["x_offset"], e["y_offset"]) for e in entries
                     if e["fully_in_frame"] == 1 and e["on_table"] == 1]
        fp_frame, fp_eff = _bbox2(fif_cells), _bbox2(eff_cells)
        summary = {
            "grid": dict(nx=nx, ny=ny, x_min=args.fov_x_min, x_max=args.fov_x_max,
                         y_min=args.fov_y_min, y_max=args.fov_y_max),
            "n_fully_in_frame": len(fif_cells),
            "n_center_in_frame": sum(e["center_in_frame"] for e in entries),
            "n_on_table": sum(e["on_table"] for e in entries),
            "n_effective": len(eff_cells),
            "footprint_frame": fp_frame,
            "footprint_effective": fp_eff,
            "effective_bounds": (dict(x_min=fp_eff[0], x_max=fp_eff[1],
                                      y_min=fp_eff[2], y_max=fp_eff[3]) if fp_eff else None),
            "fov_map": ["".join(row) for row in fov_map],
        }

    if args.mode == "reach":
        tag = f"{args.axis}{'+' if args.sign >= 0 else '-'}"
    else:
        tag = "2d"
    out_dir = Path(args.record_dir) / f"limits_{args.mode}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "mode": args.mode,
        "env_id": args.env_id,
        "num_points": total,
        "num_envs_per_batch": n,
        "num_batches": num_batches,
        "seed": args.seed,
        "obj_set": args.obj_set,
        "overlay_id": args.overlay_id,
        "episode_id": int(episode_id),
        "source_obj_name": src_key,
        "target_obj_name": tgt_key,
        "instruction": expected_instruction,
        "axis": args.axis,
        "sign": int(args.sign),
        "d_min": args.d_min,
        "d_max": args.d_max,
        "world_ref": ref,
    }
    if args.mode == "reach":
        stats.update(
            ik_seeds=args.ik_seeds,
            ik_jitter=args.ik_jitter,
            ik_orient_samples=args.ik_orient_samples,
            reach_thresh=args.reach_thresh,
        )
    else:
        stats.update(margin_px=args.margin_px,
                     fov_x_min=args.fov_x_min, fov_x_max=args.fov_x_max,
                     fov_y_min=args.fov_y_min, fov_y_max=args.fov_y_max,
                     fov_nx=args.fov_nx, fov_ny=args.fov_ny)
    stats["summary"] = summary
    stats["entries"] = entries
    with open(out_dir / "stats.yaml", "w") as f:
        yaml.dump(stats, f, default_flow_style=False, sort_keys=False)

    print(f"\n[limits] ===== summary (sorted by distance, near -> far) mode={args.mode} =====")
    if args.mode == "reach":
        print(f"{'idx':>4} {'d(m)':>8} {'c2b(m)':>8} {'resid_fix':>10} {'resid_free':>11} {'r_fix':>6} {'r_free':>7}")
        for e in entries:
            print(
                f"{e['index']:>4} {e['distance']:>8.4f} {e['carrot_to_base_dist']:>8.4f} "
                f"{e['ik_resid_fixed']:>10.5f} "
                f"{e['ik_resid_free']:>11.5f} {e['reached_fixed']:>6} {e['reached_free']:>7}"
            )
        print(
            f"[limits] reached_fixed = {summary['n_reached_fixed']}/{total}; "
            f"reached_free = {summary['n_reached_free']}/{total}"
        )
        print(
            f"[limits] max_reach_distance = {summary['max_reach_distance']} "
            f"(fixed_ori={summary['max_reach_distance_fixed_ori']}, "
            f"free_ori={summary['max_reach_distance_free_ori']}); "
            f"carrot_to_base at that point = "
            f"{summary['max_reach_carrot_to_base_dist_free_ori']}"
        )
    else:
        print("  fov map (I=in_frame&on_table | T=on_table-only | i=in_frame-only | .=neither)")
        print("  x ->  " + " ".join(f"{x:+.2f}" for x in gx))
        for iy in range(args.fov_ny - 1, -1, -1):
            print(f"  y={gy[iy]:+.2f}  " + "  ".join(summary["fov_map"][iy]))
        print(f"[limits] fully_in_frame = {summary['n_fully_in_frame']}/{total}; "
              f"on_table = {summary['n_on_table']}; "
              f"effective(in_frame & on_table) = {summary['n_effective']}")
        print(f"[limits] footprint_frame     (base-rel x0,x1,y0,y1) = {summary['footprint_frame']}")
        print(f"[limits] footprint_effective (base-rel x0,x1,y0,y1) = "
              f"{summary['footprint_effective']}  <- 可达可视范围")
    print(f"[limits] saved -> {out_dir / 'stats.yaml'}")

    return stats


if __name__ == "__main__":
    main()
