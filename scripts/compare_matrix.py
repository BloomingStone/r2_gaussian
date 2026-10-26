"""Print the full 2x2 (angle x method) comparison matrix for FDK vs R2-Gaussian.

Also computes FOV-cylinder metrics for the 200° methods and band SNR for all.
"""
import os
import os.path as osp
import json
import numpy as np

GT_200 = "data/cone_200_250/0_foot_cone/vol_gt.npy"
FDK_200 = "output/0_foot_cone_fdk/vol_fdk.npy"
R2G_200 = "output/0_foot_cone_r2g/point_cloud/iteration_30000/vol_pred.npy"
FDK_360 = "output/0_foot_cone_fdk_360/vol_fdk.npy"
R2G_360 = "output/0_foot_cone_r2g_360/point_cloud/iteration_30000/vol_pred.npy"


def full_psnr(gt, pred):
    mse = np.mean((gt - pred) ** 2)
    return 10 * np.log10(1.0 / (mse + 1e-12))


def full_ssim(gt, pred):
    g, p = gt.ravel().astype(np.float64), pred.ravel().astype(np.float64)
    mu_g, mu_p = g.mean(), p.mean()
    var_g = ((g - mu_g) ** 2).mean()
    var_p = ((p - mu_p) ** 2).mean()
    cov = ((g - mu_g) * (p - mu_p)).mean()
    C1, C2 = 0.01**2, 0.03**2
    return ((2 * mu_g * mu_p + C1) * (2 * cov + C2)) / (
        (mu_g**2 + mu_p**2 + C1) * (var_g + var_p + C2)
    )


def fov_mask(n=256, s=2.0, DSO=5.0, total_angle=200.0):
    dVoxel = s / n
    xs = (np.arange(n) + 0.5) * dVoxel - s / 2
    xx, yy = np.meshgrid(xs, xs, indexing="ij")
    r = DSO * np.sin(np.deg2rad((total_angle - 180.0) / 2))
    return (xx**2 + yy**2) <= r**2


def masked_psnr(gt, pred, mask):
    mse = np.mean((gt[mask] - pred[mask]) ** 2)
    return 10 * np.log10(1.0 / (mse + 1e-12))


def band_snr(gt, pred):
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


def main():
    gt = np.load(GT_200)
    mask = fov_mask()

    methods = [
        ("FDK", "200°", FDK_200),
        ("R2G", "200°", R2G_200),
        ("FDK", "360°", FDK_360),
        ("R2G", "360°", R2G_360),
    ]
    print(f"{'method':6s} {'angle':6s} {'full PSNR':>10s} {'full SSIM':>10s} {'FOV PSNR':>9s} {'low':>7s} {'mid':>7s} {'high':>7s}")
    results = {}
    for method, angle, path in methods:
        vol = np.load(path)
        assert vol.shape == gt.shape, (path, vol.shape)
        psnr_full = full_psnr(gt, vol)
        ssim_full = full_ssim(gt, vol)
        bands = band_snr(gt, vol)
        key = f"{method}_{angle}"
        results[key] = {
            "full_psnr": float(psnr_full),
            "full_ssim": float(ssim_full),
            "snr_low": float(bands["low"]),
            "snr_mid": float(bands["mid"]),
            "snr_high": float(bands["high"]),
        }
        if angle == "200°":
            fov_psnr = masked_psnr(gt, vol, mask)
            results[key]["fov_psnr"] = float(fov_psnr)
        else:
            fov_psnr = float("nan")
        print(
            f"{method:6s} {angle:6s} {psnr_full:9.2f} dB {ssim_full:9.4f} "
            f"{fov_psnr:9.2f} {bands['low']:6.2f} {bands['mid']:6.2f} {bands['high']:6.2f}"
        )

    with open("output/fov_eval/compare_matrix.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved to output/fov_eval/compare_matrix.json")


if __name__ == "__main__":
    main()
