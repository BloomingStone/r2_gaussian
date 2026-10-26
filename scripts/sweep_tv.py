"""Sweep the TV-loss weight (lambda_tv) and report reconstruction quality.

lambda_tv = 0 disables both the voxelize query and the TV loss (use_tv =
lambda_tv > 0 in train.py), i.e. the "no-TV" baseline.

For each weight we train 30000 iterations and then compute:
  * full-volume PSNR / SSIM
  * FOV-cylinder (r = DSO*sin((totalAngle-180)/2)) PSNR / SSIM
  * radial spectral SNR in low / mid / high frequency bands

Usage:
    CUDA_VISIBLE_DEVICES=3 pixi run python scripts/sweep_tv.py
"""
import os
import os.path as osp
import sys
import json
import subprocess
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from argparse import ArgumentParser

sys.path.append("./")
from r2_gaussian.utils.image_utils import metric_vol

DATA = "data/cone_200_250/0_foot_cone"
OUT_ROOT = "output/sweep_tv"
VALUES = [0.0, 0.01, 0.05, 0.1, 0.2]
ITERATIONS = 30000


def build_cylinder_mask(scanner_cfg):
    nVoxel = np.array(scanner_cfg["nVoxel"])
    sVoxel = np.array(scanner_cfg["sVoxel"])
    offOrigin = np.array(scanner_cfg["offOrigin"])
    dVoxel = sVoxel / nVoxel
    DSO = float(scanner_cfg["DSO"])
    total_angle = float(scanner_cfg["totalAngle"])
    r_fov = DSO * np.sin(np.deg2rad((total_angle - 180.0) / 2.0))
    xs = (np.arange(nVoxel[0]) + 0.5) * dVoxel[0] - sVoxel[0] / 2 + offOrigin[0]
    ys = (np.arange(nVoxel[1]) + 0.5) * dVoxel[1] - sVoxel[1] / 2 + offOrigin[1]
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    mask = np.broadcast_to(((xx**2 + yy**2) <= r_fov**2)[..., None], tuple(nVoxel))
    return mask, r_fov


def band_snr(gt, pred):
    """Return {low, mid, high} band spectral SNR (dB)."""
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


def train(wtv):
    model_path = osp.join(OUT_ROOT, f"wtv_{wtv}")
    log = f"/tmp/sweep_tv_wtv_{wtv}.log"
    cmd = [
        sys.executable, "train.py",
        "-s", DATA,
        "-m", model_path,
        "--iterations", str(ITERATIONS),
        "--lambda_tv", str(wtv),
    ]
    print(f"[sweep] training lambda_tv={wtv} -> {model_path}")
    with open(log, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    vol_gt = np.load(osp.join(DATA, "vol_gt.npy"))
    vol_pred = np.load(osp.join(model_path, "point_cloud", f"iteration_{ITERATIONS}", "vol_pred.npy"))
    return model_path, vol_gt, vol_pred


def main():
    with open(osp.join(DATA, "meta_data.json")) as f:
        scanner_cfg = json.load(f)["scanner"]
    mask, r_fov = build_cylinder_mask(scanner_cfg)
    mask_t = torch.from_numpy(np.ascontiguousarray(mask)).bool()

    results = {}
    for wtv in VALUES:
        model_path, vol_gt, vol_pred = train(wtv)
        gt_t = torch.from_numpy(vol_gt).float()
        pr_t = torch.from_numpy(vol_pred).float()

        psnr_full, _ = metric_vol(gt_t, pr_t, "psnr")
        ssim_full, _ = metric_vol(gt_t, pr_t, "ssim")

        m = mask_t
        mse_fov = torch.mean((gt_t[m] - pr_t[m]) ** 2)
        psnr_fov = 10 * torch.log10(1.0 / mse_fov).item()

        g = gt_t[m].float()
        p = pr_t[m].float()
        mu_g, mu_p = g.mean(), p.mean()
        var_g = ((g - mu_g) ** 2).mean()
        var_p = ((p - mu_p) ** 2).mean()
        cov = ((g - mu_g) * (p - mu_p)).mean()
        C1, C2 = 0.01**2, 0.03**2
        ssim_fov = ((2 * mu_g * mu_p + C1) * (2 * cov + C2)) / (
            (mu_g**2 + mu_p**2 + C1) * (var_g + var_p + C2)
        )
        bands = band_snr(vol_gt, vol_pred)

        results[wtv] = {
            "psnr_full": float(psnr_full),
            "ssim_full": float(ssim_full),
            "psnr_fov": psnr_fov,
            "ssim_fov": float(ssim_fov),
            "snr_low": bands["low"],
            "snr_mid": bands["mid"],
            "snr_high": bands["high"],
        }
        print(
            f"  w_tv={wtv:4.2f}  PSNR full {psnr_full:6.2f}  FOV {psnr_fov:6.2f}  "
            f"SSIM FOV {float(ssim_fov):.4f}  SNR low/mid/high "
            f"{bands['low']:6.2f}/{bands['mid']:6.2f}/{bands['high']:6.2f}"
        )

    # ---- 保存结果 ----
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(osp.join(OUT_ROOT, "sweep_tv_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    xs = np.arange(len(VALUES))
    labels = [str(v) for v in VALUES]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.plot(xs, [results[v]["psnr_full"] for v in VALUES], "ko-", label="full")
    ax.plot(xs, [results[v]["psnr_fov"] for v in VALUES], "rs--", label="FOV")
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_xlabel("TV loss weight $w_{tv}$"); ax.set_ylabel("PSNR (dB)")
    ax.set_title("PSNR vs TV weight"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(xs, [results[v]["ssim_full"] for v in VALUES], "ko-", label="full")
    ax.plot(xs, [results[v]["ssim_fov"] for v in VALUES], "rs--", label="FOV")
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_xlabel("TV loss weight $w_{tv}$"); ax.set_ylabel("SSIM")
    ax.set_title("SSIM vs TV weight"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for key, c, lab in [("snr_low", "g", "low (0–0.08)"), ("snr_mid", "b", "mid (0.08–0.20)"), ("snr_high", "r", "high (0.20–0.50)")]:
        ax.plot(xs, [results[v][key] for v in VALUES], color=c, marker="o", label=lab)
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_xlabel("TV loss weight $w_{tv}$"); ax.set_ylabel("Spectral SNR (dB)")
    ax.set_title("Band SNR vs TV weight"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.plot(xs, [results[v]["snr_high"] for v in VALUES], "ro-")
    ax.set_xticks(xs); ax.set_xticklabels(labels)
    ax.set_xlabel("TV loss weight $w_{tv}$"); ax.set_ylabel("High-freq SNR (dB)")
    ax.set_title("High-frequency detail vs TV weight"); ax.grid(alpha=0.3)

    fig.suptitle(
        f"TV-loss sweep (200° short-scan, 250 views, noise-free) — foot, r_fov={r_fov:.3f}",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = osp.join(OUT_ROOT, "sweep_tv.png")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"Summary figure saved to {out_png}")


if __name__ == "__main__":
    main()
