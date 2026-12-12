import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def _infer_grid_dims(gx: np.ndarray):
    G = gx.shape[0]
    x = gx[:, 0]
    for p in range(2, G // 2 + 1):
        if G % p:
            continue
        d = float(np.abs(x[p:] - x[:-p]).mean())
        if d < 0.01:
            return p, G // p
    raise AssertionError(f"无法从 {G} 个点推网格行列数")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=170)
    a = ap.parse_args()

    z = np.load(a.npz, allow_pickle=True)
    gx = z["grid_xy_rel"].astype(np.float64)
    gc = z["grid_c"].astype(np.float64)
    snap = z["snap_xy_rel"].astype(np.float64)
    tgt = z["target_xy_rel"].astype(np.float64)
    plate = z["plate_xy_rel"].astype(np.float64)
    si = int(z["snapshot_index"])
    thr = float(z["c_threshold"]) if "c_threshold" in z.files else float(z["target_c"])

    xs = np.unique(np.round(gx[:, 0], 6))
    ys = np.unique(np.round(gx[:, 1], 6))
    nx = int(z["grid_nx"]) if "grid_nx" in z.files else 0
    ny = int(z["grid_ny"]) if "grid_ny" in z.files else 0
    if nx <= 0 or ny <= 0:
        from pathlib import Path
        import yaml
        st_path = Path(a.npz).parent.parent / "stats.yaml"
        if st_path.exists():
            st = yaml.safe_load(st_path.read_text())
            nx, ny = int(st["grid"]["nx"]), int(st["grid"]["ny"])
        else:
            nx, ny = _infer_grid_dims(gx)
    assert gx.shape[0] == nx * ny, f"网格点数 {gx.shape[0]} != {nx}x{ny}"
    C = np.full((ny, nx), np.nan)
    for k in range(gx.shape[0]):
        C[k // nx, k % nx] = gc[k]

    c2b = np.hypot(gx[:, 0], gx[:, 1])

    fig, axes = plt.subplots(1, 2, figsize=(17, 7.4), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axes[0]
    cmap = plt.cm.viridis.copy()
    cmap.set_bad("#d9d9d9")
    im = ax.imshow(np.ma.masked_invalid(C), origin="lower",
                   extent=[gx[:, 0].min(), gx[:, 0].max(), gx[:, 1].min(), gx[:, 1].max()],
                   aspect="equal",
                   cmap=cmap, norm=Normalize(vmin=np.nanmin(gc), vmax=np.nanmax(gc)),
                   interpolation="nearest")
    ax.set_xticks(xs[::3])
    ax.set_yticks(ys[::3])
    ax.set_xticklabels([f"{v:.3f}" for v in xs[::3]], rotation=90, fontsize=6)
    ax.set_yticklabels([f"{v:.3f}" for v in ys[::3]], fontsize=6)
    mid = (np.nanmin(gc) + np.nanmax(gc)) / 2
    for k in range(gx.shape[0]):
        if np.isfinite(gc[k]):
            ax.text(gx[k, 0], gx[k, 1], f"{gc[k]:.2f}", ha="center", va="center",
                    fontsize=5.2, color="w" if gc[k] < mid else "k")
    ax.plot(snap[0], snap[1], marker="*", ms=18, mfc="#ff3b30", mec="k", mew=0.6, ls="none",
            label=f"snapshot ({snap[0]:.3f},{snap[1]:.3f}) C={float(z['c_before']):.3f}")
    ax.plot(tgt[0], tgt[1], marker="o", ms=11, mfc="none", mec="#ffcc00", mew=2.2, ls="none",
            label=f"chosen target ({tgt[0]:.3f},{tgt[1]:.3f}) C={float(z['c_target']):.3f}")
    ax.plot(plate[0], plate[1], marker="s", ms=12, mfc="#00c8ff", mec="k", mew=0.8, ls="none",
            label=f"plate ({plate[0]:.3f},{plate[1]:.3f})")
    ax.set_title(f"snap {si}: grid C (base-relative, {nx}x{ny}={nx * ny} pts, "
                 f"threshold used={thr:.2f})", fontsize=11)
    ax.set_xlabel("x rel. base (m)")
    ax.set_ylabel("y rel. base (m)")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.85)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="C score")

    ax2 = axes[1]
    ok = np.isfinite(gc)
    sc = ax2.scatter(c2b[ok], gc[ok], c=gc[ok], cmap="viridis", s=26,
                     edgecolors="k", linewidths=0.3)
    if ok.sum() >= 3:
        corr = float(np.corrcoef(c2b[ok], gc[ok])[0, 1])
        p = np.polyfit(c2b[ok], gc[ok], 1)
        xx = np.linspace(c2b[ok].min(), c2b[ok].max(), 50)
        ax2.plot(xx, np.polyval(p, xx), "r--", lw=1.2, label=f"linear fit (corr={corr:+.3f})")
        ax2.legend(fontsize=8)
    ax2.axhline(thr, color="orange", lw=1.0, ls=":", label=f"threshold {thr:.2f}")
    ax2.set_xlabel("distance to base |xy| (m)")
    ax2.set_ylabel("C score")
    ax2.set_title("C vs distance-to-base", fontsize=11)
    ax2.grid(alpha=0.25)
    fig.colorbar(sc, ax=ax2, fraction=0.035, pad=0.02, label="C score")

    fig.tight_layout()
    fig.savefig(a.out, dpi=int(a.dpi))
    print(f"saved {a.out}")
    print(f"grid {nx}x{ny}, finite={int(ok.sum())}/{ok.size}, "
          f"C min={np.nanmin(gc):.3f} med={np.nanmedian(gc):.3f} max={np.nanmax(gc):.3f}, "
          f"#C>=0.85={int((gc >= 0.85).sum())} #C>=0.75={int((gc >= 0.75).sum())} "
          f"#C>=0.65={int((gc >= 0.65).sum())}")


if __name__ == "__main__":
    main()
