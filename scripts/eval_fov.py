"""Compare FDK vs R2-Gaussian reconstruction accuracy.

Metrics are computed both on the full volume and within the "FDK effective FOV
cylinder": the cylinder (aligned with the rotation axis z) of radius
    R_fov = DSO * sin((totalAngle - 180 deg) / 2)
which is the region where a short-scan FDK has complete data.

Usage:
    python scripts/eval_fov.py \
        --data <data_path> \
        --fdk <path to vol_fdk.npy> \
        --r2g <path to vol_pred.npy from training> \
        --output <output_dir>
"""
import os
import os.path as osp
import sys
import json
import numpy as np
import torch
import yaml
from argparse import ArgumentParser

sys.path.append("./")


def build_cylinder_mask(scanner_cfg):
    """Return a boolean mask (nVoxel) of the FDK effective FOV cylinder.

    The volume array convention is [x, y, z]; the rotation axis is z. Voxel
    world coordinates: coord = (idx + 0.5) * dVoxel - sVoxel / 2 + offOrigin.
    """
    nVoxel = np.array(scanner_cfg["nVoxel"])
    sVoxel = np.array(scanner_cfg["sVoxel"])
    offOrigin = np.array(scanner_cfg["offOrigin"])
    dVoxel = sVoxel / nVoxel

    DSO = float(scanner_cfg["DSO"])
    total_angle = float(scanner_cfg["totalAngle"])
    # Complete-data radius for a short scan (Parker/Tuy completeness).
    r_fov = DSO * np.sin(np.deg2rad((total_angle - 180.0) / 2.0))

    xs = (np.arange(nVoxel[0]) + 0.5) * dVoxel[0] - sVoxel[0] / 2 + offOrigin[0]
    ys = (np.arange(nVoxel[1]) + 0.5) * dVoxel[1] - sVoxel[1] / 2 + offOrigin[1]
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    disk = (xx**2 + yy**2) <= r_fov**2  # [nx, ny]
    mask = np.broadcast_to(disk[..., None], tuple(nVoxel))
    return mask, r_fov


@torch.no_grad()
def masked_psnr(gt, pred, mask):
    m = mask > 0
    mse = torch.mean((gt[m] - pred[m]) ** 2)
    psnr = 10 * torch.log10(1.0 / mse)
    return psnr.item()


@torch.no_grad()
def masked_ssim(gt, pred, mask):
    """Global SSIM computed over masked voxels only."""
    m = mask > 0
    g = gt[m].float()
    p = pred[m].float()
    mu_g = g.mean()
    mu_p = p.mean()
    var_g = ((g - mu_g) ** 2).mean()
    var_p = ((p - mu_p) ** 2).mean()
    cov = ((g - mu_g) * (p - mu_p)).mean()
    C1 = 0.01**2
    C2 = 0.03**2
    ssim = ((2 * mu_g * mu_p + C1) * (2 * cov + C2)) / (
        (mu_g**2 + mu_p**2 + C1) * (var_g + var_p + C2)
    )
    return ssim.item()


@torch.no_grad()
def full_psnr(gt, pred):
    mse = torch.mean((gt - pred) ** 2)
    return (10 * torch.log10(1.0 / mse)).item()


def main(args):
    # Load scanner config for the FOV cylinder.
    with open(osp.join(args.data, "meta_data.json"), "r") as f:
        meta = json.load(f)
    scanner_cfg = meta["scanner"]
    mask, r_fov = build_cylinder_mask(scanner_cfg)
    print(
        f"FDK effective FOV cylinder radius: {r_fov:.4f} "
        f"(DSO={scanner_cfg['DSO']}, totalAngle={scanner_cfg['totalAngle']})"
    )

    vol_gt = torch.from_numpy(np.load(osp.join(args.data, "vol_gt.npy"))).float()
    vol_fdk = torch.from_numpy(np.load(args.fdk)).float()
    vol_r2g = torch.from_numpy(np.load(args.r2g)).float()
    mask_t = torch.from_numpy(mask).bool()

    assert vol_gt.shape == vol_fdk.shape == vol_r2g.shape, (
        vol_gt.shape,
        vol_fdk.shape,
        vol_r2g.shape,
    )

    results = {"r_fov": float(r_fov), "n_voxels_total": int(mask.size)}
    for name, vol in [("fdk", vol_fdk), ("r2g", vol_r2g)]:
        results[name] = {
            "psnr_full": full_psnr(vol_gt, vol),
            "psnr_fov": masked_psnr(vol_gt, vol, mask_t),
            "ssim_fov": masked_ssim(vol_gt, vol, mask_t),
        }
        print(
            f"[{name}] full PSNR: {results[name]['psnr_full']:.3f} | "
            f"FOV PSNR: {results[name]['psnr_fov']:.3f} | "
            f"FOV SSIM: {results[name]['ssim_fov']:.4f}"
        )

    os.makedirs(args.output, exist_ok=True)
    np.save(osp.join(args.output, "fov_mask.npy"), mask.astype(np.uint8))
    with open(osp.join(args.output, "eval_fov.yml"), "w") as f:
        yaml.dump(results, f, default_flow_style=False, sort_keys=False)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    # fmt: off
    parser = ArgumentParser(description="FOV cylinder masked comparison")
    parser.add_argument("--data", type=str, required=True, help="Data path (contains meta_data.json).")
    parser.add_argument("--fdk", type=str, required=True, help="Path to FDK volume (vol_fdk.npy).")
    parser.add_argument("--r2g", type=str, required=True, help="Path to R2G volume (vol_pred.npy).")
    parser.add_argument("--output", type=str, default="output/fov_eval", help="Output directory.")
    # fmt: on
    args = parser.parse_args()
    main(args)
