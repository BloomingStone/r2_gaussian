"""Reconstruction quality vs spatial frequency for FDK and R2-Gaussian
under different TV-loss weights.

Plots, per radial spatial-frequency band, the spectral SNR
    SNR(r) = 10 log10( |F_gt|^2 / |F_rec - F_gt|^2 )
and the relative error  E(r)/P(r)  for:
  * FDK
  * R2-Gaussian trained with lambda_tv in {0, 0.01, 0.05, 0.1, 0.2}

Usage:
    python scripts/analyze_frequency_tv.py \
        --data data/cone_200_250/0_foot_cone \
        --fdk output/0_foot_cone_fdk/vol_fdk.npy \
        --output output/fov_eval/frequency_tv.png
"""
import os
import os.path as osp
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from argparse import ArgumentParser

DATA = "data/cone_200_250/0_foot_cone"
FDK_PATH = "output/0_foot_cone_fdk/vol_fdk.npy"
SWEEP_ROOT = "output/sweep_tv"
TV_VALUES = [0.0, 0.01, 0.05, 0.1, 0.2]
N_BINS = 64
FREQ_LO, FREQ_HI = 0.0, 0.5


def radial_stats(vol_gt, vol_rec):
    """Return (centers, snr, rel_err) for one reconstruction."""
    n = vol_gt.shape[0]
    Fg = np.fft.fftn(vol_gt.astype(np.float64))
    Fr = np.fft.fftn(vol_rec.astype(np.float64))
    Pg = np.abs(Fg) ** 2
    E = np.abs(Fr - Fg) ** 2

    freq = np.fft.fftfreq(n, d=1.0)
    kx, ky, kz = np.meshgrid(freq, freq, freq, indexing="ij")
    r = np.sqrt(kx**2 + ky**2 + kz**2)

    edges = np.linspace(FREQ_LO, FREQ_HI, N_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(r.ravel(), edges) - 1
    P = np.full(N_BINS, np.nan)
    Emean = np.full(N_BINS, np.nan)
    Pg_r, E_r = Pg.ravel(), E.ravel()
    for b in range(N_BINS):
        m = idx == b
        if m.any():
            P[b] = Pg_r[m].mean()
            Emean[b] = E_r[m].mean()
    valid = np.isfinite(P) & (P > 0) & np.isfinite(Emean)
    eps = 1e-12
    snr = np.full(N_BINS, np.nan)
    rel = np.full(N_BINS, np.nan)
    snr[valid] = 10 * np.log10(P[valid] / (Emean[valid] + eps))
    rel[valid] = Emean[valid] / (P[valid] + eps)
    return centers, snr, rel


def main(args):
    vol_gt = np.load(osp.join(args.data, "vol_gt.npy"))
    vol_fdk = np.load(args.fdk)

    # 颜色：FDK 红色，R2G 随 TV 权重用蓝色渐变（越深=TV 越小）
    cmap = plt.cm.Blues
    tv_colors = cmap(np.linspace(0.95, 0.35, len(TV_VALUES)))

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # ---- 载入并绘制各方法 SNR / 相对误差 ----
    # FDK
    centers, snr_fdk, rel_fdk = radial_stats(vol_gt, vol_fdk)
    valid = np.isfinite(snr_fdk)
    axes[0].semilogx(centers[valid], snr_fdk[valid], color="red", lw=1.8, label="FDK")
    axes[1].loglog(centers[valid], rel_fdk[valid], color="red", lw=1.8, label="FDK")
    axes[2].plot(centers[valid], snr_fdk[valid], color="red", lw=1.8, label="FDK")

    for wtv, color in zip(TV_VALUES, tv_colors):
        vol_pred = np.load(
            osp.join(SWEEP_ROOT, f"wtv_{wtv}", "point_cloud", "iteration_30000", "vol_pred.npy")
        )
        c, snr, rel = radial_stats(vol_gt, vol_pred)
        v = np.isfinite(snr)
        lab = f"R2G $w_{{tv}}$={wtv:g}"
        axes[0].semilogx(c[v], snr[v], color=color, lw=1.6, label=lab)
        axes[1].loglog(c[v], rel[v], color=color, lw=1.6, label=lab)
        axes[2].plot(c[v], snr[v], color=color, lw=1.6, label=lab)

    # ---- 面板 0: 频谱 SNR ----
    axes[0].set_xlabel("Spatial frequency (cycles/voxel)")
    axes[0].set_ylabel("Spectral SNR (dB)")
    axes[0].set_title("Reconstruction quality vs frequency (higher = better)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)

    # ---- 面板 1: 相对误差 ----
    axes[1].set_xlabel("Spatial frequency (cycles/voxel)")
    axes[1].set_ylabel("Error power / signal power")
    axes[1].set_title("Relative error vs frequency")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)

    # ---- 面板 2: 高频放大（线性 x） ----
    axes[2].set_xlim(0.1, 0.5)
    axes[2].set_xlabel("Spatial frequency (cycles/voxel)")
    axes[2].set_ylabel("Spectral SNR (dB)")
    axes[2].set_title("High-frequency zoom (detail)")
    axes[2].grid(True, which="both", alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle(
        "Reconstruction quality vs spatial frequency — FDK vs R2-Gaussian (TV-loss sweep)\n"
        "200° short-scan, 250 views, noise-free — foot",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    os.makedirs(osp.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {args.output}")


if __name__ == "__main__":
    # fmt: off
    parser = ArgumentParser(description="Frequency-domain quality for TV sweep")
    parser.add_argument("--data", type=str, default=DATA)
    parser.add_argument("--fdk", type=str, default=FDK_PATH)
    parser.add_argument("--output", type=str, default="output/fov_eval/frequency_tv.png")
    # fmt: on
    args = parser.parse_args()
    main(args)
