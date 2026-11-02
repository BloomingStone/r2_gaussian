#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
import torch.nn as nn


def tv_3d_loss(vol, reduction="sum"):

    dx = torch.abs(torch.diff(vol, dim=0))
    dy = torch.abs(torch.diff(vol, dim=1))
    dz = torch.abs(torch.diff(vol, dim=2))

    tv = torch.sum(dx) + torch.sum(dy) + torch.sum(dz)

    if reduction == "mean":
        total_elements = (
            (vol.shape[0] - 1) * vol.shape[1] * vol.shape[2]
            + vol.shape[0] * (vol.shape[1] - 1) * vol.shape[2]
            + vol.shape[0] * vol.shape[1] * (vol.shape[2] - 1)
        )
        tv = tv / total_elements
    return tv


def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()


def hf_freq_loss(pred, gt, highpass=0.2, ramp_power=0.0):
    """3D 频域高频**相对误差**损失（体积域）.

    L = sum[ H|F(pred-gt)|^2 ] / sum[ H|F(gt)|^2 ]  (H 为径向高通掩码),
    分子分母同缩放 → 动态范围压到 O(1)，lambda 稳定可调。
    pred, gt: (D, H, W) 对齐的小块体积, 频率单位 cycles/voxel.
    """
    D, H, W = pred.shape
    F_diff = torch.fft.fftn(pred - gt)
    F_gt = torch.fft.fftn(gt)
    fx = torch.fft.fftfreq(W, d=1.0, device=pred.device)
    fy = torch.fft.fftfreq(H, d=1.0, device=pred.device)
    fz = torch.fft.fftfreq(D, d=1.0, device=pred.device)
    FZ, FY, FX = torch.meshgrid(fz, fy, fx, indexing="ij")  # (D, H, W)
    rho = torch.sqrt(FX**2 + FY**2 + FZ**2)
    weight = (rho >= highpass).float()
    if ramp_power > 0:
        weight = weight * (rho**ramp_power)
    num = (F_diff.abs() ** 2 * weight).sum()
    den = (F_gt.abs() ** 2 * weight).sum() + 1e-8
    return num / den


def hf_grad_loss(pred, gt):
    """3D 空间梯度**相对误差**损失（高频代理，局部、可微）.

    L = sum_d ||d(pred)/dx_d - d(gt)/dx_d||^2 / sum_d ||d(gt)/dx_d||^2.
    """
    num = 0.0
    den = 0.0
    for dim in range(3):
        dp = torch.diff(pred, dim=dim)
        dg = torch.diff(gt, dim=dim)
        num = num + ((dp - dg) ** 2).sum()
        den = den + (dg**2).sum()
    return num / (den + 1e-8)



def freq_weighted_l2_loss(pred, gt, ramp_power=1.0, highpass=0.0):
    """Frequency-weighted residual loss (路线一 / experiment B).

    L = mean_{2D freq} [ |f|^ramp_power * |F(pred - gt)|^2 ]

    Uses the radial frequency magnitude |f| (cycles/pixel) as a ramp-style
    weight, optionally zeroing out frequencies below `highpass`.
    """
    residual = pred - gt  # (C, H, W)
    H, W = residual.shape[-2], residual.shape[-1]
    F = torch.fft.rfft2(residual, norm="ortho")  # (C, H, W//2+1)

    fy = torch.fft.fftfreq(H, d=1.0, device=pred.device)
    fx = torch.fft.rfftfreq(W, d=1.0, device=pred.device)
    FY, FX = torch.meshgrid(fy, fx, indexing="ij")
    rho = torch.sqrt(FX**2 + FY**2)  # (H, W//2+1)

    if highpass > 0.0:
        weight = (rho**ramp_power) * (rho >= highpass).float()
    else:
        weight = rho**ramp_power
    weight = weight.unsqueeze(0)  # (1, H, W//2+1)

    power = (F.abs() ** 2) * weight
    return power.mean()


def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [
            exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
            for x in range(window_size)
        ]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(
        _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    )
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    )
    sigma12 = (
        F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel)
        - mu1_mu2
    )

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)
