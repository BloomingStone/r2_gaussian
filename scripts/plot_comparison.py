"""Plot GT vs FDK vs R2-Gaussian reconstruction comparison.

Three orthogonal views (axial / coronal / sagittal) for the three volumes,
plus per-method error maps. The FDK effective FOV cylinder is overlaid on the
axial view.

Usage:
    python scripts/plot_comparison.py \
        --data data/cone_200_250/0_foot_cone \
        --fdk output/0_foot_cone_fdk/vol_fdk.npy \
        --r2g output/0_foot_cone_r2g/point_cloud/iteration_30000/vol_pred.npy \
        --mask output/fov_eval/fov_mask.npy \
        --output output/fov_eval/comparison.png
"""
import os
import os.path as osp
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from argparse import ArgumentParser


def load(path):
    return np.load(path)


def main(args):
    gt = load(osp.join(args.data, "vol_gt.npy"))
    fdk = load(args.fdk)
    r2g = load(args.r2g)
    mask = load(args.mask).astype(bool)

    with open(osp.join(args.data, "meta_data.json")) as f:
        scanner_cfg = json.load(f)["scanner"]
    dVoxel = np.array(scanner_cfg["sVoxel"]) / np.array(scanner_cfg["nVoxel"])
    r_fov = float(scanner_cfg["DSO"]) * np.sin(
        np.deg2rad((float(scanner_cfg["totalAngle"]) - 180.0) / 2.0)
    )
    r_px = r_fov / dVoxel[0]  # 圆柱半径（像素）

    n = gt.shape[0]
    c = n // 2

    # 三个正交切片: [行=显示方向, 列=方法]
    # axial:   gt[..., c]  (x-y 平面)
    # coronal: gt[:, c, :] (x-z 平面)
    # sagittal:gt[c, :, :] (y-z 平面)
    views = {
        "Axial (x-y)": lambda v: v[..., c],
        "Coronal (x-z)": lambda v: v[:, c, :],
        "Sagittal (y-z)": lambda v: v[c, :, :],
    }

    def psnr(a, b, m=None):
        if m is not None:
            a, b = a[m], b[m]
        mse = np.mean((a - b) ** 2)
        return 10 * np.log10(1.0 / mse)

    vol = {"GT": gt, "FDK": fdk, "R2-Gaussian": r2g}
    err = {
        "|FDK - GT|": np.abs(fdk - gt),
        "|R2-Gaussian - GT|": np.abs(r2g - gt),
    }

    fig, axes = plt.subplots(5, 3, figsize=(10.5, 16.5))
    for j, (vname, fn) in enumerate(views.items()):
        axes[0, j].set_title(vname, fontsize=13)

    # 第一~三行: GT / FDK / R2G
    for i, (name, v) in enumerate(vol.items()):
        for j, (vname, fn) in enumerate(views.items()):
            ax = axes[i, j]
            img = fn(v)
            ax.imshow(img.T, cmap="gray", vmin=0, vmax=1, origin="lower")
            if j == 0:
                circle = plt.Circle(
                    (c, c), r_px, fill=False, color="red", lw=1.5, ls="--"
                )
                ax.add_patch(circle)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[i, 0].set_ylabel(name, fontsize=13)

    # 第四~五行: 误差图 (FOV 内 PSNR 标注)
    for i, (name, e) in enumerate(err.items()):
        for j, (vname, fn) in enumerate(views.items()):
            ax = axes[3 + i, j]
            img = fn(e)
            im = ax.imshow(img.T, cmap="inferno", vmin=0, vmax=0.5, origin="lower")
            if j == 0:
                circle = plt.Circle(
                    (c, c), r_px, fill=False, color="cyan", lw=1.5, ls="--"
                )
                ax.add_patch(circle)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[3 + i, 0].set_ylabel(name, fontsize=13)

    # 全局与 FOV 内 PSNR
    for name, v in vol.items():
        if name == "GT":
            continue
        p_full = psnr(gt, v)
        p_fov = psnr(gt, v, mask)
        print(f"{name:14s} full PSNR {p_full:6.2f} dB | FOV PSNR {p_fov:6.2f} dB")

    fig.suptitle(
        f"200° short-scan cone-beam (250 views, noise-free) — foot\n"
        f"FDK effective FOV cylinder radius = {r_fov:.3f} (red dashed circle)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(osp.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {args.output}")


if __name__ == "__main__":
    # fmt: off
    parser = ArgumentParser(description="Plot reconstruction comparison")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--fdk", type=str, required=True)
    parser.add_argument("--r2g", type=str, required=True)
    parser.add_argument("--mask", type=str, required=True)
    parser.add_argument("--output", type=str, default="output/fov_eval/comparison.png")
    # fmt: on
    args = parser.parse_args()
    main(args)
