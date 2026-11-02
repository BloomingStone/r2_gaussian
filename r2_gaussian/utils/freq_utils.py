"""Frequency-domain utilities for high-frequency residual guided densification.

Implements (实验方案 路线二):
  * 2D high-pass filtering of projection residuals (FFT),
  * re-projection sampling of the residual onto 3D Gaussian positions
    (a fast, fully-differentiable approximation of filtered back-projection:
     instead of splatting the 2D residual field into a voxel grid, we sample
     the residual at each primitive's projected detector coordinate),
  * a joint score  S_i = R~_i * (1 - D~_i)  where R~ is the back-projected
    high-frequency residual and D~ a local Gaussian-density proxy (mean scale).
"""
import torch
import torch.nn.functional as F
from r2_gaussian.utils.graphics_utils import geom_transform_points

def hf_residual_2d(pred, gt, highpass):
    """Signed high-frequency residual in the spatial domain (FFT high-pass).

    Args:
        pred, gt: (1, H, W) single-channel images.
        highpass: cycles/pixel below which frequencies are zeroed.
    Returns:
        (1, H, W) tensor of the band-passed residual (pred - gt).
    """
    residual = pred - gt
    H, W = int(residual.shape[-2]), int(residual.shape[-1])
    F = torch.fft.rfft2(residual, norm="ortho")
    fy = torch.fft.fftfreq(H, d=1.0, device=pred.device)
    fx = torch.fft.rfftfreq(W, d=1.0, device=pred.device)
    FY, FX = torch.meshgrid(fy, fx, indexing="ij")
    rho = torch.sqrt(FX**2 + FY**2)
    mask = (rho >= highpass).float().unsqueeze(0)
    F = F * mask
    return torch.fft.irfft2(F, s=(H, W), norm="ortho")


def project_to_ndc(xyz, full_proj_transform):
    """Project world-space points to NDC xy (values in [-1, 1])."""
    return geom_transform_points(xyz, full_proj_transform)


def compute_bp_scores(xyz, view_queue, highpass):
    """Back-projected high-frequency residual score for every primitive
    (re-projection sampling approximation).

    Args:
        xyz: (N, 3) world positions.
        view_queue: list of (angle, full_proj_transform, pred_image, gt_image).
        highpass: cycles/pixel high-pass cutoff.
    Returns:
        scores: (N,) average |HF residual| sampled at each primitive's projection.
        valid:  (N,) bool mask of primitives visible in at least one view.
    """
    N = xyz.shape[0]
    acc = torch.zeros(N, device=xyz.device)
    count = torch.zeros(N, device=xyz.device)

    for angle, full_proj, pred, gt in view_queue:
        hf = hf_residual_2d(pred.detach(), gt.detach(), highpass)  # (1,H,W)
        amp = hf.abs()
        ndc = project_to_ndc(xyz, full_proj)  # (N,3), xy in [-1,1]
        xy = ndc[:, :2]
        # grid_sample expects (B, C, H_out, W_out) coords in [-1,1]
        grid = xy.unsqueeze(0).unsqueeze(0)  # (1,1,N,2)
        sampled = F.grid_sample(
            amp.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros",
            align_corners=False,
        )  # (1,1,1,N)
        s = sampled.view(-1)
        inside = (ndc[:, 0] > -1) & (ndc[:, 0] < 1) & (ndc[:, 1] > -1) & (ndc[:, 1] < 1)
        acc += torch.where(inside, s, torch.zeros_like(s))
        count += inside.float()

    scores = acc / (count + 1e-8)
    valid = count > 0
    return scores, valid


def local_density_proxy(mean_scale):
    """(1 - D~): larger mean scale -> lower local Gaussian density -> higher need.

    Uses the mean primitive scale as a normalized proxy of local sparsity.
    """
    mx = mean_scale.max() + 1e-8
    return mean_scale / mx  # (1 - D~) proxy in [0,1]


def joint_densify_score(scores, mean_scale, valid):
    """S_i = R~_i * (1 - D~_i), zeroed for invisible primitives."""
    r_norm = scores / (scores.max() + 1e-8)
    d_proxy = local_density_proxy(mean_scale)
    S = r_norm * d_proxy
    S = torch.where(valid, S, torch.zeros_like(S))
    return S


def backproject_heatmap(view_queue, geo, highpass):
    """True filtered back-projection (TIGRE Atb) of high-frequency residuals.

    Args:
        view_queue: list of (angle, full_proj_transform, pred_image, gt_image),
                    pred/gt (1,H,W) tensors.
        geo: TIGRE geometry (from get_geometry_tigre).
        highpass: cycles/pixel high-pass cutoff.
    Returns:
        vol: (D,H,W) torch tensor on cuda, back-projected |HF residual| field,
             in the R2-Gaussian [x,y,z] convention covering [-1,1]^3.
    """
    import numpy as np
    import tigre

    angles = []
    projs = []
    for angle, full_proj, pred, gt in view_queue:
        hf = hf_residual_2d(pred.detach(), gt.detach(), highpass)  # (1,H,W)
        amp = hf.abs()[0]  # (H,W)
        projs.append(amp.cpu().numpy())
        angles.append(float(angle))
    angles = np.asarray(angles, dtype=np.float64)
    projs = np.stack(projs, axis=0)  # (n_proj, H, W)
    # TIGRE expects (n_proj, nDetector_v, nDetector_u) and flips the v axis
    vol = tigre.Atb(projs[:, ::-1, :], geo, angles)  # TIGRE volume
    vol = np.transpose(vol, (2, 1, 0))  # R2-Gaussian [x,y,z] convention
    return torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32)).cuda()


def sample_volume_at(vol, xyz):
    """Trilinear sample vol (D,H,W) at world positions xyz (N,3) in [-1,1].

    Args:
        vol: (D,H,W) tensor covering [-1,1]^3.
        xyz: (N,3) tensor.
    Returns:
        (N,) sampled values.
    """
    # grid_sample 3D: grid (..., x, y, z); x->W, y->H, z->D
    grid = xyz.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (1,1,1,N,3)
    vol5 = vol.unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)
    sampled = F.grid_sample(
        vol5, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )  # (1,1,1,1,N)
    return sampled.view(-1)

