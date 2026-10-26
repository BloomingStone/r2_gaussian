"""Diagnose FDK error sources: cone-beam approximation vs limited angle.

1. Full-volume band SNR (low/mid/high) for 200° vs 360° FDK.
2. Error vs z-slice (axial planes): if the error is roughly flat in z ->
   limited-angle dominated; if it grows toward |z| edges -> cone-beam
   approximation dominated. Decomposed into low- and high-frequency parts.

Usage:
    python scripts/analyze_fdk_error.py
"""
import os
import os.path as osp
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GT_PATH = "data/cone_200_250/0_foot_cone/vol_gt.npy"
FDK_200 = "output/0_foot_cone_fdk/vol_fdk.npy"
FDK_360 = "output/0_foot_cone_fdk_360/vol_fdk.npy"
OUT = "output/fov_eval/fdk_error_z.png"


def band_snr_3d(gt, pred):
    Fg = np.fft.fftn(gt.astype(np.float64))
    Fe = np.abs(np.fft.fftn(pred.astype(np.float64)) - Fg) ** 2
    Pg = np.abs(Fg) ** 2
    n = gt.shape[0]
    freq = np.fft.fftfreq(n, d=1.0)
    kx, ky, kz = np.meshgrid(freq, freq, freq, indexing="ij")
    r = np.sqrt(kx**2 + ky**2 + kz**2).ravel()
    Pg, Fe = Pg.ravel(), Fe.ravel()
    eps = 1e-12
    out = {}
    for name, lo, hi in [("low", 0.0, 0.08), ("mid", 0.08, 0.20), ("high", 0.20, 0.50)]:
        m = (r >= lo) & (r < hi)
        out[name] = 10 * np.log10(Pg[m].sum() / (Fe[m].sum() + eps))
    return out


def per_slice_stats(gt, pred, valid_mask):
    """Return (nrmse, low_rel, high_rel) arrays over z slices, NaN on invalid."""
    n = gt.shape[0]
    freq = np.fft.fftfreq(n, d=1.0)
    kx, ky = np.meshgrid(freq, freq, indexing="ij")
    r2d = np.sqrt(kx**2 + ky**2)
    low_mask = r2d < 0.08
    high_mask = r2d > 0.20
    eps = 1e-12
    nrmse = np.full(n, np.nan)
    low_rel = np.full(n, np.nan)
    high_rel = np.full(n, np.nan)
    for k in range(n):
        if not valid_mask[k]:
            continue
        g = gt[:, :, k].astype(np.float64)
        p = pred[:, :, k].astype(np.float64)
        rms = np.sqrt(np.mean(g**2))
        rmse = np.sqrt(np.mean((g - p) ** 2))
        nrmse[k] = rmse / (rms + eps)
        Fg = np.fft.fft2(g)
        E = np.abs(np.fft.fft2(p) - Fg) ** 2
        P = np.abs(Fg) ** 2
        low_rel[k] = E[low_mask].sum() / (P[low_mask].sum() + eps)
        high_rel[k] = E[high_mask].sum() / (P[high_mask].sum() + eps)
    return nrmse, low_rel, high_rel


def main():
    gt = np.load(GT_PATH)
    fdk200 = np.load(FDK_200)
    fdk360 = np.load(FDK_360)
    n = gt.shape[0]
    z = np.arange(n)

    # 只有有物体内容（每片信号功率 > 最大值 1%）的切片参与分析，避免背景除零
    slice_pow = np.mean(gt.astype(np.float64) ** 2, axis=(0, 1))
    valid_mask = slice_pow > 0.01 * slice_pow.max()
    print(f"valid slices: {int(valid_mask.sum())}/{n} (z={z[valid_mask].min()}..{z[valid_mask].max()})")

    print(f"{'config':8s} {'full PSNR':>11s} {'low':>7s} {'mid':>7s} {'high':>7s}")
    for name, vol in [("200°", fdk200), ("360°", fdk360)]:
        full_psnr = 10 * np.log10(1.0 / (np.mean((gt - vol) ** 2) + 1e-12))
        bands = band_snr_3d(gt, vol)
        print(
            f"{name:8s} {full_psnr:10.2f} dB  "
            f"{bands['low']:6.2f} {bands['mid']:6.2f} {bands['high']:6.2f}"
        )

    n200, l200, h200 = per_slice_stats(gt, fdk200, valid_mask)
    n360, l360, h360 = per_slice_stats(gt, fdk360, valid_mask)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    ax.plot(z, n200, "r-", lw=1.2, label="200°")
    ax.plot(z, n360, "b-", lw=1.2, label="360°")
    ax.set_xlabel("z slice (mid-plane at z=128)")
    ax.set_ylabel("NRMSE (RMSE / RMS of GT)")
    ax.set_title("Total normalized error vs z")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(z, l200, "r-", lw=1.2, label="200°")
    ax.plot(z, l360, "b-", lw=1.2, label="360°")
    ax.set_xlabel("z slice")
    ax.set_ylabel("Low-freq rel. error (E/P)")
    ax.set_title("Low-frequency error vs z")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(z, h200, "r-", lw=1.2, label="200°")
    ax.plot(z, h360, "b-", lw=1.2, label="360°")
    ax.set_xlabel("z slice")
    ax.set_ylabel("High-freq rel. error (E/P)")
    ax.set_title("High-frequency error vs z")
    ax.legend(); ax.grid(alpha=0.3)

    fig.suptitle(
        "FDK error vs z: cone-beam approx. grows toward |z| edges, limited-angle is flat in z\n"
        "200° short-scan vs 360° full-scan (same 250 views, noise-free) — foot",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {OUT}")


if __name__ == "__main__":
    main()
