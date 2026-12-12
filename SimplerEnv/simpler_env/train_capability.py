from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro

try:
    from sklearn.metrics import roc_auc_score, average_precision_score

    _HAS_SK = True
except Exception:
    _HAS_SK = False


# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
class _Branch(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(d_in, d_out)
        self.ln = nn.LayerNorm(d_out)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.ln(self.fc(x))))


class CapabilityNet(nn.Module):
    def __init__(
        self,
        d_text: int = 0,
        d_img: int = 0,
        use_text: bool = True,
        use_image: bool = True,
        d_text_proj: int = 64,
        d_img_proj: int = 128,
        dropout_text: float = 0.3,
        dropout_img: float = 0.4,
        hidden: Tuple[int, ...] = (256, 128),
        dropout_head: float = 0.1,
    ):
        super().__init__()
        assert use_text or use_image, "C 至少要有一条输入通路"
        self.use_text = use_text
        self.use_image = use_image

        d_cat = 0
        if use_text:
            self.text = _Branch(d_text, d_text_proj, dropout_text)
            d_cat += d_text_proj
        if use_image:
            self.img = _Branch(d_img, d_img_proj, dropout_img)
            d_cat += d_img_proj

        layers = []
        prev = d_cat
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout_head)]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.head = nn.Sequential(*layers)

    def forward(self, text=None, img=None) -> torch.Tensor:
        xs = []
        if self.use_text:
            xs.append(self.text(text))
        if self.use_image:
            xs.append(self.img(img))
        return self.head(torch.cat(xs, dim=-1)).squeeze(-1)  # logit


def _fwd(model: CapabilityNet, text=None, img=None) -> torch.Tensor:
    return model(text if model.use_text else None,
                 img if model.use_image else None)


@torch.no_grad()
def _predict_idx(model: CapabilityNet, text: torch.Tensor, img: torch.Tensor,
                 idx: torch.Tensor, batch_size: int) -> torch.Tensor:
    outs = []
    for i in range(0, len(idx), batch_size):
        sl = slice(i, i + batch_size)
        outs.append(_fwd(model, text[sl], img[sl]))
    if not outs:
        return text.new_empty((0,))
    return torch.cat(outs, dim=0)


# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def _auroc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    if _HAS_SK:
        return float(roc_auc_score(y, p))
    pos, neg = p[y > 0.5], p[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def _ap(y: np.ndarray, p: np.ndarray) -> float:
    if int((y > 0.5).sum()) == 0:
        return float("nan")
    if _HAS_SK:
        return float(average_precision_score(y, p))
    order = np.argsort(-p)
    y = y[order]
    tp = np.cumsum(y > 0.5)
    precision = tp / (np.arange(len(y)) + 1)
    return float((precision * (y > 0.5)).sum() / max((y > 0.5).sum(), 1))


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p > bins[i]) & (p <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    if len(y) == 0:
        return {"n": 0, "pos_rate": float("nan"), "auroc": float("nan"),
                "ap": float("nan"), "ece": float("nan")}
    return {"n": int(len(y)), "pos_rate": float((y >= 0.5).mean()),
            "auroc": _auroc(y, p), "ap": _ap(y, p), "ece": _ece(y, p)}


# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
@dataclass
class Args:
    env_id: str = "PutOnPlateInScene25Main-v3"
    carrot_idx: Tuple[int, ...] = (0,)
    test_carrot_idx: Tuple[int, ...] = ()
    sigma_key: str = "0.0010"
    record_dir: str = "dcap"
    out_subdir: str = "capability"
    out_name: str = ""

    cal_ratio: float = 0.1
    test_ratio: float = 0.1
    test_dir: str = ""
    seed: int = 0
    filter_valid: bool = True

    tau: float = 0.5

    use_text: bool = True
    use_image: bool = True

    d_text_proj: int = 64
    d_img_proj: int = 128
    dropout_text: float = 0.3
    dropout_img: float = 0.4
    dropout_head: float = 0.1
    hidden: Tuple[int, ...] = (256, 128)

    epochs: int = 300
    eval_every: int = 1
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    text_weight_decay: float = 1e-2
    grad_clip: float = 5.0
    device: str = "cuda"

    truth_tau_follow: bool = True
    truth_tau: float = 0.5
    tau_min: float = 0.05
    tau_max: float = 0.95
    tau_step: float = 0.05


# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def load_data(args: Args, ci: int, root: Path | str | None = None) -> dict:
    root = Path(root) if root is not None else Path(args.record_dir)
    cid = f"carrot_{ci:02d}"
    snap_path = root / "step1" / cid / "snapshots.npz"
    assert snap_path.exists(), f"找不到 step1 快照：{snap_path}（先跑 dcap_step1.py）"
    snap = np.load(snap_path, allow_pickle=True)

    res_path = root / "step2" / cid / "results.npz"
    ckpt_path = root / "step2" / cid / f"checkpoint_sigma{args.sigma_key}.npz"
    assert res_path.exists() or ckpt_path.exists(), (
        f"找不到 {cid} 的 step2 标签：{res_path} / {ckpt_path}（先跑 dcap_step2.py）")
    lab = np.load(res_path, allow_pickle=True) if res_path.exists() else np.load(ckpt_path, allow_pickle=True)

    p_hat = np.asarray(lab["p_success_hat"], dtype=np.float32)
    k = np.asarray(lab["k_ever"]).reshape(-1).astype(np.float32)
    reps = np.asarray(lab["reps_used"]).reshape(-1).astype(np.float32)
    if p_hat.size == 0:
        p_hat = k / np.maximum(reps, 1)

    n_snap = len(np.asarray(snap["carrot_x"]))
    if "snapshot_index" in lab.files:
        sel = np.asarray(lab["snapshot_index"]).astype(np.int64)
    elif len(p_hat) == n_snap:
        sel = np.arange(n_snap, dtype=np.int64)
    else:
        sid_all = np.asarray(snap["snapshot_id"]).astype(str)
        sid_lab = np.asarray(lab["snapshot_id"]).astype(str)
        sel = np.array([int(np.where(sid_all == s)[0][0]) for s in sid_lab], dtype=np.int64)

    text = np.asarray(snap["text_emb"], dtype=np.float32)[sel]
    image = np.asarray(snap["image_emb"], dtype=np.float32)[sel]
    on_table = np.asarray(snap["on_table"]).astype(bool)[sel]
    in_frame = np.asarray(snap["in_frame"]).astype(bool)[sel]
    sid = np.asarray(snap["snapshot_id"])[sel]

    assert len(p_hat) == len(text), f"标签数 {len(p_hat)} != 快照数 {len(text)}"

    valid = np.ones(len(text), dtype=bool)
    if args.filter_valid:
        valid = on_table & in_frame

    return dict(text=text, image=image, p_hat=p_hat, sid=sid, valid=valid)


def load_all(args: Args, root: Path | str | None = None,
             idx: Tuple[int, ...] | list | None = None) -> dict:
    ids = [int(c) for c in (args.carrot_idx if idx is None else idx)]
    parts = []
    for ci in ids:
        d = load_data(args, int(ci), root=root)
        m = d["valid"]
        part = dict(
            text=d["text"][m], image=d["image"][m], p_hat=d["p_hat"][m], sid=d["sid"][m],
            obj=np.full(int(m.sum()), int(ci), dtype=np.int16),
            n_total=int(len(m)),
        )
        parts.append(part)
    keys = ("text", "image", "p_hat", "sid", "obj")
    out = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    out["per_obj_total"] = {int(ci): p["n_total"] for ci, p in zip(ids, parts)}
    return out


# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def conf_rates(p: np.ndarray, y: np.ndarray, tau: float, truth_tau: float | None) -> dict:
    thr = float(tau) if truth_tau is None else float(truth_tau)
    need = y < thr
    pred_need = p < tau
    n_need, n_ok = int(need.sum()), int((~need).sum())
    n_miss = int(np.sum(need & ~pred_need))
    n_fa = int(np.sum(~need & pred_need))
    N = len(y)
    return {
        "truth_tau": thr,
        "n_need": n_need, "n_ok": n_ok, "n_miss": n_miss, "n_false_alarm": n_fa,
        "miss_rate": n_miss / max(n_need, 1),
        "false_alarm_rate": n_fa / max(n_ok, 1),
        "detect_rate": (N - n_miss - n_fa) / max(N, 1),
    }


def tau_table(p: np.ndarray, y: np.ndarray, args) -> list:
    tt = None if bool(args.truth_tau_follow) else float(args.truth_tau)
    rows, t = [], args.tau_min
    while t <= args.tau_max + 1e-9:
        rows.append({"tau": round(float(t), 4), **conf_rates(p, y, t, tt)})
        t += args.tau_step
    return rows


# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
def main():
    args = tyro.cli(Args)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = load_all(args)
    text, image, p_hat, obj = data["text"], data["image"], data["p_hat"], data["obj"]
    n = len(text)
    carrot_ids = [int(c) for c in args.carrot_idx]
    test_ids = [int(c) for c in (args.test_carrot_idx or args.carrot_idx)]
    report_ids = list(dict.fromkeys(carrot_ids + test_ids))
    if len(carrot_ids) == 1:
        print(f"[data] carrot_{carrot_ids[0]:02d}: 总 {sum(data['per_obj_total'].values())}，有效 {n}（filter_valid={args.filter_valid}）")
    else:
        print(f"[data] 合并 {len(carrot_ids)} 个物体 {carrot_ids}："
              f"总 {sum(data['per_obj_total'].values())}，有效 {n}（filter_valid={args.filter_valid}）")
    for ci in carrot_ids:
        mm = obj == ci
        pp = p_hat[mm]
        print(f"  · carrot_{ci:02d}: 有效 {int(mm.sum()):4d}（step2 标签 {data['per_obj_total'][ci]:4d}）"
              f"  p_hat=1 {int((pp >= 0.999).sum()):4d} / =0 {int((pp <= 0.001).sum()):4d}"
              f" / 混合 {int(((pp > 0.001) & (pp < 0.999)).sum()):4d}")
    print(f"[data] 输入通路: text={args.use_text}, image={args.use_image}"
          f"（文本 {text.shape[1]} 维 / 图像 {image.shape[1]} 维；**不含显式位置/朝向/几何**）")

    t_text = t_image = t_p = test_obj = None
    n_test = 0
    if args.test_dir:
        test_extra = load_all(args, root=args.test_dir, idx=test_ids)
        t_text, t_image = test_extra["text"], test_extra["image"]
        t_p, test_obj = test_extra["p_hat"], test_extra["obj"]
        n_test = len(t_text)
        assert n_test > 0, f"测试集 {args.test_dir} 为空"
        assert t_text.shape[1] == text.shape[1] and t_image.shape[1] == image.shape[1], (
            f"测试集特征维度与训练集不一致：{t_text.shape}/{t_image.shape} vs {text.shape}/{image.shape}")
        print(f"[test] {args.test_dir}: 有效 {n_test}（filter_valid={args.filter_valid}）")
        for ci in test_ids:
            mm = test_obj == ci
            pp = t_p[mm]
            print(f"  · carrot_{ci:02d}: 有效 {int(mm.sum()):4d}（step2 标签 {test_extra['per_obj_total'][ci]:4d}）"
                  f"  p_hat=1 {int((pp >= 0.999).sum()):4d} / =0 {int((pp <= 0.001).sum()):4d}")

    rng = np.random.default_rng(args.seed)
    tr_idx, cal_idx, te_idx, split_tbl = [], [], [], {}
    test_ratio = 0.0 if args.test_dir else args.test_ratio
    for ci in carrot_ids:
        idx = np.where(obj == ci)[0]
        cnt = len(idx)
        perm = idx[rng.permutation(cnt)]
        n_te = int(round(cnt * test_ratio))
        n_ca = int(round(cnt * args.cal_ratio))
        if cnt >= 3:
            n_ca = max(1, n_ca) if args.cal_ratio > 0 else 0
            n_te = min(n_te, cnt - n_ca - 1)
        else:
            n_ca, n_te = 0, 0
        te_idx += perm[:n_te].tolist()
        cal_idx += perm[n_te:n_te + n_ca].tolist()
        tr_idx += perm[n_te + n_ca:].tolist()
        split_tbl[ci] = (int(cnt - n_te - n_ca), int(n_ca), int(n_te))
    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    cal_idx = np.asarray(cal_idx, dtype=np.int64)
    te_idx = np.asarray(te_idx, dtype=np.int64)
    n_cal = len(cal_idx)
    if args.test_dir:
        for ci in carrot_ids:
            a, b, _ = split_tbl[ci]
            print(f"[split] carrot_{ci:02d}: train {a} / cal {b}")
        print(f"[split] 合计 train {len(tr_idx)} / cal {n_cal}；独立 test {n_test}（{args.test_dir}）")
    else:
        n_test = len(te_idx)
        for ci, (a, b, c) in split_tbl.items():
            print(f"[split] carrot_{ci:02d}: train {a} / cal {b} / test {c}")
        print(f"[split] 合计 train {len(tr_idx)} / cal {n_cal} / test {n_test}")

    def to_t(a):
        return torch.as_tensor(a, device=device)

    def split_tensors(idx):
        return (
            to_t(text[idx]),
            to_t(image[idx]),
            to_t(p_hat[idx]),
        )

    txt_tr, img_tr, y_tr = split_tensors(tr_idx)
    txt_ca, img_ca, y_ca = split_tensors(cal_idx)
    if args.test_dir:
        txt_te, img_te, y_te = to_t(t_text), to_t(t_image), to_t(t_p)
        te_idx_g = torch.arange(n_test, device=device)
        obj_te = test_obj
    else:
        txt_te, img_te, y_te = split_tensors(te_idx)
        te_idx_g = torch.as_tensor(te_idx, device=device)
        obj_te = obj[te_idx] if n_test > 0 else np.zeros(0, dtype=np.int16)
    tr_idx_g = torch.as_tensor(tr_idx, device=device)
    cal_idx_g = torch.as_tensor(cal_idx, device=device)
    obj_ca = obj[cal_idx] if n_cal > 0 else np.zeros(0, dtype=np.int16)
    test_counts = {ci: int((obj_te == ci).sum()) for ci in report_ids}

    model = CapabilityNet(
        d_text=text.shape[1] if args.use_text else 0,
        d_img=image.shape[1] if args.use_image else 0,
        use_text=args.use_text,
        use_image=args.use_image,
        d_text_proj=args.d_text_proj,
        d_img_proj=args.d_img_proj,
        dropout_text=args.dropout_text,
        dropout_img=args.dropout_img,
        dropout_head=args.dropout_head,
        hidden=args.hidden,
    ).to(device)

    n_param = sum(p.numel() for p in model.parameters())
    dims = []
    if args.use_text:
        dims.append(f"text={text.shape[1]}→{args.d_text_proj}")
    if args.use_image:
        dims.append(f"image={image.shape[1]}→{args.d_img_proj}")
    print(f"[model] 参数量 {n_param/1e6:.3f}M；输入 dims: " + ", ".join(dims) + "（无显式位置通路）")

    text_params = [p for n, p in model.named_parameters() if args.use_text and "text" in n]
    other_params = [p for n, p in model.named_parameters() if not (args.use_text and "text" in n)]
    groups = [{"params": other_params, "weight_decay": args.weight_decay}]
    if text_params:
        groups.insert(0, {"params": text_params, "weight_decay": args.text_weight_decay})
    optim = torch.optim.AdamW(groups, lr=args.lr)

    n_tr = len(tr_idx)
    best = {"score": -float("inf"), "auroc": float("nan"), "state": None, "epoch": -1}
    for ep in range(args.epochs):
        model.train()
        idx = torch.randperm(n_tr, device=device)
        tot = 0.0
        for i in range(0, n_tr, args.batch_size):
            b = idx[i:i + args.batch_size]
            logit = _fwd(model, txt_tr[b], img_tr[b])
            loss = F.binary_cross_entropy_with_logits(logit, y_tr[b])
            optim.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optim.step()
            tot += loss.item() * len(b)

        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                l_ca = _predict_idx(model, txt_ca, img_ca, cal_idx_g, args.batch_size)
                p_ca = torch.sigmoid(l_ca).cpu().numpy()
                y_ca_np = y_ca.cpu().numpy()
                bce_ca = float(F.binary_cross_entropy_with_logits(l_ca, y_ca))
            auroc = _auroc(y_ca_np, p_ca)
            ece = _ece(y_ca_np, p_ca)
            score = auroc if np.isfinite(auroc) else -bce_ca
            n_need = int((y_ca_np < args.tau).sum())
            n_ok = len(y_ca_np) - n_need
            if n_need > 0 and n_ok > 0:
                cr = conf_rates(p_ca, y_ca_np, args.tau, args.tau)
                miss, fa = cr["miss_rate"], cr["false_alarm_rate"]
                sel = f"τ={args.tau:g}: miss={miss:.4f} FA={fa:.4f}"
            else:
                miss = fa = float("nan")
                sel = f"miss/FA=N/A（cal 在 τ={args.tau:g} 下只有单一类别）"
            print(f"[ep {ep+1:4d}] train_bce={tot/n_tr:.4f}  cal AUROC={auroc:.4f} ECE={ece:.4f}  {sel}")
            if score > best["score"]:
                best = {"score": score, "auroc": auroc, "miss": miss, "fa": fa,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
                        "epoch": ep + 1}

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        l_tr = _predict_idx(model, txt_tr, img_tr, tr_idx_g, args.batch_size)
        l_ca = _predict_idx(model, txt_ca, img_ca, cal_idx_g, args.batch_size)
        l_te = (_predict_idx(model, txt_te, img_te, te_idx_g, args.batch_size)
                if n_test > 0 else None)
    p_tr = torch.sigmoid(l_tr).cpu().numpy()
    p_ca = torch.sigmoid(l_ca).cpu().numpy()
    y_tr_np = y_tr.cpu().numpy()
    y_ca_np = y_ca.cpu().numpy()
    tbl_ca = tau_table(p_ca, y_ca_np, args)
    ca_at_tau = conf_rates(p_ca, y_ca_np, args.tau, args.tau)
    if n_test > 0:
        p_te = torch.sigmoid(l_te).cpu().numpy()
        y_te_np = y_te.cpu().numpy()
        tbl_te = tau_table(p_te, y_te_np, args)
        te_at_tau = conf_rates(p_te, y_te_np, args.tau, args.tau)

    print("\n================ 结果 ================")
    print(f"物体           : {carrot_ids}（合并成一份数据集训练；只保存一个权重）")
    print(f"最优 epoch      : {best['epoch']}  (按 cal AUROC 最大；τ={args.tau:g} 仅用于三率报告)")
    print(f"train  : AUROC={_auroc(y_tr_np, p_tr):.4f}  ECE={_ece(y_tr_np, p_tr):.4f}")
    print(f"cal    : AUROC={_auroc(y_ca_np, p_ca):.4f}  ECE={_ece(y_ca_np, p_ca):.4f}"
          f"  AP={_ap(y_ca_np, p_ca):.4f}"
          f"  | τ={args.tau:g}: 漏检={ca_at_tau['miss_rate']:.3f} 误检={ca_at_tau['false_alarm_rate']:.3f}")
    if n_test > 0:
        print(f"test   : AUROC={_auroc(y_te_np, p_te):.4f}  ECE={_ece(y_te_np, p_te):.4f}"
              f"  AP={_ap(y_te_np, p_te):.4f}"
              f"  | τ={args.tau:g}: 漏检={te_at_tau['miss_rate']:.3f} 误检={te_at_tau['false_alarm_rate']:.3f}")

    per_obj = {}
    if n_test > 0:
        print(f"\n[逐物体 test]  物体        n   正例率   AUROC    ECE     AP   漏检   误检  (τ={args.tau:g})")
        for ci in report_ids:
            mt = obj_te == ci
            mc = obj_ca == ci
            met = _metrics(y_te_np[mt], p_te[mt])
            mcal = _metrics(y_ca_np[mc], p_ca[mc])
            ct = conf_rates(p_te[mt], y_te_np[mt], args.tau, args.tau) if mt.sum() else None
            cc = conf_rates(p_ca[mc], y_ca_np[mc], args.tau, args.tau) if mc.sum() else None
            miss_t = ct["miss_rate"] if ct else float("nan")
            fa_t = ct["false_alarm_rate"] if ct else float("nan")
            per_obj[f"carrot_{ci:02d}"] = {
                "n_valid": int((obj == ci).sum()),
                "n_train": split_tbl.get(ci, (0, 0, 0))[0],
                "n_cal": split_tbl.get(ci, (0, 0, 0))[1],
                "n_test": test_counts[ci],
                "test_pos_rate": met["pos_rate"],
                "test_auroc": met["auroc"], "test_ece": met["ece"], "test_ap": met["ap"],
                "test_miss_at_tau": miss_t, "test_false_alarm_at_tau": fa_t,
                "cal_auroc": mcal["auroc"], "cal_ece": mcal["ece"],
                "cal_miss_at_tau": cc["miss_rate"] if cc else float("nan"),
                "cal_false_alarm_at_tau": cc["false_alarm_rate"] if cc else float("nan"),
            }
            print(f"                carrot_{ci:02d} {met['n']:4d}  {met['pos_rate']:.3f}"
                  f"   {met['auroc']:.4f}  {met['ece']:.4f}  {met['ap']:.4f}"
                  f"   {miss_t:.3f}  {fa_t:.3f}")

    if bool(args.truth_tau_follow):
        print("\n[τ 扫描] 真值线跟随 τ（τ=0.75 时标签 0.75 即为分界）；预测 p<τ 判需要恢复")
    else:
        print(f"\n[τ 扫描] 真值线 truth_tau={args.truth_tau}（标签>=该值视为不需要恢复）；"
              f"预测阈值 p<τ 判需要恢复")
    names = ["cal", "test"] if n_test > 0 else ["cal"]
    print("   τ  | " + " | ".join(f"{nm}:  漏检 / 误检 / 检出" for nm in names))
    for i, row in enumerate(tbl_ca):
        cells = [f"{row['miss_rate']:.3f} / {row['false_alarm_rate']:.3f} / {row['detect_rate']:.3f}"]
        if n_test > 0:
            r2 = tbl_te[i]
            cells.append(f"{r2['miss_rate']:.3f} / {r2['false_alarm_rate']:.3f} / {r2['detect_rate']:.3f}")
        print(f"  {row['tau']:.2f} | " + " | ".join(cells))

    print("\n[逐物体 τ 扫描] 同一 τ 在每个物体上的 漏检/误检/检出（判断阈值能否跨物体复用）")
    for ci in report_ids:
        mc = obj_ca == ci
        mt = (obj_te == ci) if n_test > 0 else np.zeros_like(obj_ca, dtype=bool)
        if mc.sum() == 0 and mt.sum() == 0:
            continue
        _ttl = "随τ" if bool(args.truth_tau_follow) else f"{args.truth_tau:.2f}"
        print(f"\n  —— carrot_{ci:02d}  n_cal={int(mc.sum())}  n_test={int(mt.sum())}  "
              f"真值线={_ttl}")
        print("     τ  | " + " | ".join(f"{nm}: 漏检/误检/检出" for nm in names))
        rows_c = tau_table(p_ca[mc], y_ca_np[mc], args) if mc.sum() else []
        rows_t = tau_table(p_te[mt], y_te_np[mt], args) if mt.sum() else []
        slot = per_obj.setdefault(f"carrot_{ci:02d}", {})
        slot["cal_tau_table"] = rows_c
        slot["test_tau_table"] = rows_t
        for i in range(max(len(rows_c), len(rows_t))):
            cells = []
            if len(rows_c) > i:
                rc = rows_c[i]
                cells.append(f"{rc['miss_rate']:.3f}/{rc['false_alarm_rate']:.3f}/{rc['detect_rate']:.3f}")
            else:
                cells.append("-")
            if n_test > 0:
                if len(rows_t) > i:
                    rt = rows_t[i]
                    cells.append(f"{rt['miss_rate']:.3f}/{rt['false_alarm_rate']:.3f}/{rt['detect_rate']:.3f}")
                else:
                    cells.append("-")
            tau_i = (rows_c[i]["tau"] if len(rows_c) > i else rows_t[i]["tau"])
            print(f"    {tau_i:.2f} | " + " | ".join(cells))

    if args.out_name:
        out_name = args.out_name
    elif len(carrot_ids) == 1:
        out_name = f"carrot_{carrot_ids[0]:02d}"
    else:
        out_name = "carrot_multi"
    out_dir = Path(args.record_dir) / args.out_subdir / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "capability.pt"
    torch.save(
        {
            "arch": {
                "d_text": text.shape[1] if args.use_text else 0,
                "d_img": image.shape[1] if args.use_image else 0,
                "use_text": args.use_text,
                "use_image": args.use_image,
                "d_text_proj": args.d_text_proj,
                "d_img_proj": args.d_img_proj,
                "hidden": tuple(args.hidden),
            },
            "state_dict": model.state_dict(),
            "select_metric": "cal_auroc",
            "report_tau": float(args.tau),
            "truth_tau_follow": bool(args.truth_tau_follow),
            "truth_tau": None if bool(args.truth_tau_follow) else args.truth_tau,
            "tau_table": tbl_ca,
            "carrot_idx": carrot_ids,
            "test_carrot_idx": test_ids,
        },
        ckpt_path,
    )
    report = {
        "carrot_idx": carrot_ids,
        "test_carrot_idx": test_ids,
        "n_objects": len(carrot_ids),
        "n_total": int(sum(data["per_obj_total"].values())),
        "n_valid": int(n),
        "n_train": int(len(tr_idx)),
        "n_cal": int(n_cal),
        "n_test": int(n_test),
        "test_dir": args.test_dir or None,
        "n_test_source": int(sum(test_extra["per_obj_total"].values())) if args.test_dir else None,
        "split_per_object": {f"carrot_{ci:02d}": {"train": split_tbl.get(ci, (0, 0, 0))[0],
                                                 "cal": split_tbl.get(ci, (0, 0, 0))[1],
                                                 "test": test_counts[ci]}
                             for ci in report_ids},
        "input_modalities": [nm for nm, on in
                             (("text", args.use_text), ("image", args.use_image)) if on],
        "best_epoch": best["epoch"],
        "select_metric": "cal_auroc",
        "report_tau": float(args.tau),
        "train_auroc": _auroc(y_tr_np, p_tr),
        "cal_auroc": _auroc(y_ca_np, p_ca),
        "cal_ece": _ece(y_ca_np, p_ca),
        "cal_ap": _ap(y_ca_np, p_ca),
        "cal_at_tau": ca_at_tau,
        "truth_tau_follow": bool(args.truth_tau_follow),
        "truth_tau": None if bool(args.truth_tau_follow) else args.truth_tau,
        "cal_tau_table": tbl_ca,
        "per_object": per_obj,
        "n_params": int(n_param),
    }
    if n_test > 0:
        report.update({
            "test_auroc": _auroc(y_te_np, p_te),
            "test_ece": _ece(y_te_np, p_te),
            "test_ap": _ap(y_te_np, p_te),
            "test_at_tau": te_at_tau,
            "test_tau_table": tbl_te,
        })
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] {ckpt_path}")
    print(f"[保存] {out_dir / 'report.json'}")
    if len(carrot_ids) > 1:
        print(f"[提示] 多物体共用一个 C 权重；下游脚本（dcap_bc_demo / train_recover 等）"
              f"若默认按 carrot_XX 找权重，需传 --cap_ckpt {ckpt_path}")


if __name__ == "__main__":
    main()
