"""Frequency-domain analysis of FDK vs R2-Gaussian reconstruction.

Computes the 3D radial power spectra of GT, FDK and R2-Gaussian volumes and
compares, per spatial-frequency band:
  * signal power  P(r) = mean |F_gt|^2
  * error power   E(r) = mean |F_rec - F_gt|^2
  * spectral SNR  SNR(r) = 10 log10(P(r) / E(r))

Usage:
    python scripts/analyze_frequency.py \
        --data data/cone_200_250/0_foot_cone \
        --fdk output/0_foot_cone_fdk/vol_fdk.npy \
        --r2g output/0_foot_cone_r2g/point_cloud/iteration_30000/vol_pred.npy \
        --output output/fov_eval/frequency.png
"""
import os
import os.path as osp
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from argparse import ArgumentParser


def radial_spectrum(vol):
    """Return (bins, P_signal, ...) for a volume. Computes |F|^2 per radial bin."""
    F = np.fft.fftn(vol.astype(np.float64))
    n = vol.shape[0]
    freq = np.fft.fftfreq(n, d=1.0)
    kx, ky, kz = np.meshgrid(freq, freq, freq, indexing="ij")
    r = np.sqrt(kx**2 + ky**2 + kz**2)
    return F, r


def bin_means(r, power, edges):
    """Average `power` over radial shells defined by `edges`."""
    idx = np.digitize(r.ravel(), edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            out[b] = power.ravel()[m].mean()
    return out


def main(args):
    gt = np.load(osp.join(args.data, "vol_gt.npy"))
    fdk = np.load(args.fdk)
    r2g = np.load(args.r2g)

    F_gt, r = radial_spectrum(gt)
    F_fdk, _ = radial_spectrum(fdk)
    F_r2g, _ = radial_spectrum(r2g)

    P_gt = np.abs(F_gt) ** 2
    E_fdk = np.abs(F_fdk - F_gt) ** 2
    E_r2g = np.abs(F_r2g - F_gt) ** 2

    n_bins = 64
    edges = np.linspace(0.0, 0.5, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    P = bin_means(r, P_gt, edges)
    Efdk = bin_means(r, E_fdk, edges)
    Er2g = bin_means(r, E_r2g, edges)

    valid = np.isfinite(P) & (P > 0) & np.isfinite(Efdk) & np.isfinite(Er2g)
    eps = 1e-12
    snr_fdk = 10 * np.log10(P / (Efdk + eps))
    snr_r2g = 10 * np.log10(P / (Er2g + eps))

    # ---- 频段汇总（低/中/高） ----
    bands = {"low (0–0.08)": 0.08, "mid (0.08–0.20)": 0.20, "high (0.20–0.50)": 0.50}
    band_ranges = [(0.0, 0.08), (0.08, 0.20), (0.20, 0.50)]
    band_names = ["low", "mid", "high"]
    print(f"{'band':16s} {'FDK SNR(dB)':>12s} {'R2G SNR(dB)':>12s}")
    band_snr = {}
    for name, (lo, hi) in zip(band_names, band_ranges):
        m = (r.ravel() >= lo) & (r.ravel() < hi)
        if m.any():
            p = P_gt.ravel()[m].sum()
            for key, E in [("fdk", E_fdk), ("r2g", E_r2g)]:
                e = E.ravel()[m].sum()
                band_snr.setdefault(key, {})[name] = 10 * np.log10(p / (e + eps))
        print(
            f"{name:16s} {band_snr['fdk'][name]:12.2f} {band_snr['r2g'][name]:12.2f}"
        )

    # ---- 作图 ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.loglog(centers[valid], P[valid], "k-", lw=1.5, label="GT signal power")
    ax.loglog(centers[valid], Efdk[valid], "r-", lw=1.5, label="FDK error")
    ax.loglog(centers[valid], Er2g[valid], "b-", lw=1.5, label="R2-Gaussian error")
    ax.set_xlabel("Spatial frequency (cycles/voxel)")
    ax.set_ylabel("Power")
    ax.set_title("Radial power spectra (GT / FDK / R2G)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[0, 1]
    ax.semilogx(centers[valid], snr_fdk[valid], "r-o", ms=3, lw=1.5, label="FDK")
    ax.semilogx(centers[valid], snr_r2g[valid], "b-o", ms=3, lw=1.5, label="R2-Gaussian")
    ax.set_xlabel("Spatial frequency (cycles/voxel)")
    ax.set_ylabel("Spectral SNR (dB)")
    ax.set_title("Frequency-domain SNR (higher = better)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    # 交叉点
    diff = snr_r2g - snr_fdk
    cross_idx = np.flatnonzero((diff[valid][:-1] <= 0) & (diff[valid][1:] > 0))
    if len(cross_idx):
        ci = cross_idx[0]
        cx = centers[valid][ci]
        ax.axvline(cx, color="gray", ls=":", lw=1)
        ax.text(cx, 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]) + ax.get_ylim()[0],
                f" crossover ≈ {cx:.3f}", fontsize=8)

    ax = axes[1, 0]
    ax.semilogx(centers[valid], diff[valid], "g-", lw=1.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Spatial frequency (cycles/voxel)")
    ax.set_ylabel("R2G SNR − FDK SNR (dB)")
    ax.set_title("R2G advantage by frequency (>0: R2G better)")
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1, 1]
    rel_fdk = Efdk / (P + eps)
    rel_r2g = Er2g / (P + eps)
    ax.loglog(centers[valid], rel_fdk[valid], "r-", lw=1.5, label="FDK")
    ax.loglog(centers[valid], rel_r2g[valid], "b-", lw=1.5, label="R2-Gaussian")
    ax.set_xlabel("Spatial frequency (cycles/voxel)")
    ax.set_ylabel("Error power / signal power")
    ax.set_title("Relative error per frequency band")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    fig.suptitle(
        f"Frequency-domain comparison ({args.label}, noise-free) — foot",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(osp.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {args.output}")


if __name__ == "__main__":
    # fmt: off
    parser = ArgumentParser(description="Frequency-domain FDK vs R2G analysis")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--fdk", type=str, required=True)
    parser.add_argument("--r2g", type=str, required=True)
    parser.add_argument("--label", type=str, default="200° short-scan, 250 views")
    parser.add_argument("--output", type=str, default="output/fov_eval/frequency.png")
    # fmt: on
    args = parser.parse_args()
    main(args)
