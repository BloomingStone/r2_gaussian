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

import os
import os.path as osp
import torch
from random import randint
import sys
from tqdm import tqdm
from argparse import ArgumentParser
import numpy as np
import yaml

sys.path.append("./")
from r2_gaussian.arguments import ModelParams, OptimizationParams, PipelineParams
from r2_gaussian.gaussian import GaussianModel, render, query, initialize_gaussian
from r2_gaussian.utils.general_utils import safe_state
from r2_gaussian.utils.cfg_utils import load_config
from r2_gaussian.utils.log_utils import prepare_output_and_logger
from r2_gaussian.dataset import Scene
from r2_gaussian.utils.loss_utils import (
    l1_loss,
    ssim,
    tv_3d_loss,
    freq_weighted_l2_loss,
    hf_freq_loss,
    hf_grad_loss,
)
from r2_gaussian.utils.freq_utils import (
    compute_bp_scores,
    joint_densify_score,
    backproject_heatmap,
    sample_volume_at,
)
from r2_gaussian.utils.ct_utils import get_geometry_tigre
from r2_gaussian.utils.image_utils import metric_vol, metric_proj
from r2_gaussian.utils.plot_utils import show_two_slice


def noise_weights(gt_image, I0, sigma_e, max_proj):
    """Inverse signal-dependent noise-variance weights (line-integral domain).

    Var(p) ~= max_proj^2 * (1/I + sigma_e^2/I^2), I = I0 * exp(-p/max_proj),
    derived from Poisson(I) + N(0, sigma_e) in the intensity domain via the
    delta method. Weights are normalized to preserve the L1 gradient scale.
    """
    eps = 1e-8
    I = I0 * torch.exp(-gt_image / max_proj)
    var = (max_proj ** 2) * (1.0 / (I + eps) + sigma_e ** 2 / (I + eps) ** 2)
    w = 1.0 / (var + eps)
    return w / (w.mean() + eps)


def training(
    dataset: ModelParams,
    opt: OptimizationParams,
    pipe: PipelineParams,
    tb_writer,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
):
    first_iter = 0

    # Set up dataset
    scene = Scene(dataset, shuffle=False)

    # Set up some parameters
    scanner_cfg = scene.scanner_cfg
    bbox = scene.bbox
    volume_to_world = max(scanner_cfg["sVoxel"])
    max_scale = opt.max_scale * volume_to_world if opt.max_scale else None
    densify_scale_threshold = (
        opt.densify_scale_threshold * volume_to_world
        if opt.densify_scale_threshold
        else None
    )
    scale_bound = None
    if dataset.scale_min > 0 and dataset.scale_max > 0:
        scale_bound = np.array([dataset.scale_min, dataset.scale_max]) * volume_to_world
    queryfunc = lambda x: query(
        x,
        scanner_cfg["offOrigin"],
        scanner_cfg["nVoxel"],
        scanner_cfg["sVoxel"],
        pipe,
    )

    # Set up Gaussians
    gaussians = GaussianModel(scale_bound)
    initialize_gaussian(gaussians, dataset, None)
    scene.gaussians = gaussians
    gaussians.training_setup(opt)
    if checkpoint is not None:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        print(f"Load checkpoint {osp.basename(checkpoint)}.")

    # Set up loss
    use_tv = opt.lambda_tv > 0
    if use_tv:
        print("Use total variation loss")
        tv_vol_size = opt.tv_vol_size
        tv_vol_nVoxel = torch.tensor([tv_vol_size, tv_vol_size, tv_vol_size])
        tv_vol_sVoxel = torch.tensor(scanner_cfg["dVoxel"]) * tv_vol_nVoxel

    # Noise-aware weighted L1 (uses signal-dependent noise variance)
    use_noise_weight = opt.noise_weight and scanner_cfg.get("noise", False)
    if use_noise_weight:
        noise_I0 = float(scanner_cfg.get("possion_noise", 1e5))
        noise_sigma_e = float(scanner_cfg["gaussian_noise"][1])
        noise_max_proj = max(float(c.original_image.max())
                             for c in scene.getTrainCameras())
        print(f"Use noise-aware weighted L1 "
              f"(I0={noise_I0:.0e}, sigma_e={noise_sigma_e}, "
              f"max_proj={noise_max_proj:.3f})")

    # Train
    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    ckpt_save_path = osp.join(scene.model_path, "ckpt")
    os.makedirs(ckpt_save_path, exist_ok=True)
    viewpoint_stack = None
    bp_view_queue = []  # (angle, pred, gt) for back-projection guidance
    bp_geo = get_geometry_tigre(scanner_cfg) if opt.bp_use_atb else None
    if opt.bp_use_atb:
        print("Use TIGRE Atb true back-projection for densification guidance")
    progress_bar = tqdm(range(0, opt.iterations), desc="Train", leave=False)
    progress_bar.update(first_iter)
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        iter_start.record()

        # Update learning rate
        gaussians.update_learning_rate(iteration)

        # Sample batch_size cameras (multi-view gradient averaging)
        batch_size = max(1, int(opt.batch_size))
        batch_cams = []
        for _ in range(batch_size):
            if not viewpoint_stack:
                viewpoint_stack = scene.getTrainCameras().copy()
            batch_cams.append(
                viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
            )

        # Render and accumulate losses over the batch
        loss = {"total": 0.0}
        render_loss = 0.0
        viewspace_point_tensor = None
        visibility_filter = None
        radii = None
        for i, viewpoint_cam in enumerate(batch_cams):
            render_pkg = render(viewpoint_cam, gaussians, pipe)
            image = render_pkg["render"]
            gt_image = viewpoint_cam.original_image.cuda()
            if use_noise_weight:
                w = noise_weights(gt_image, noise_I0, noise_sigma_e,
                                  noise_max_proj)
                rl = torch.mean(w * torch.abs(image - gt_image))
            else:
                rl = l1_loss(image, gt_image)
            render_loss = render_loss + rl / batch_size
            if opt.lambda_freq > 0:
                loss_freq = freq_weighted_l2_loss(
                    image, gt_image, opt.freq_ramp_power, opt.freq_highpass
                )
                loss["freq"] = loss.get("freq", 0.0) + \
                    opt.lambda_freq * loss_freq / batch_size
            if opt.lambda_dssim > 0:
                loss_dssim = 1.0 - ssim(image, gt_image)
                loss["dssim"] = loss.get("dssim", 0.0) + \
                    opt.lambda_dssim * loss_dssim / batch_size
            if i == 0:
                # densification stats from the first view of the batch
                viewspace_point_tensor = render_pkg["viewspace_points"]
                visibility_filter = render_pkg["visibility_filter"]
                radii = render_pkg["radii"]
                first_cam = viewpoint_cam
                first_image = image
                first_gt_image = gt_image
        loss["render"] = render_loss
        loss["total"] += render_loss
        if "freq" in loss:
            loss["total"] += loss["freq"]
        if "dssim" in loss:
            loss["total"] += loss["dssim"]
        # 3D TV loss
        if use_tv:
            # Randomly get the tiny volume center
            tv_vol_center = (bbox[0] + tv_vol_sVoxel / 2) + (
                bbox[1] - tv_vol_sVoxel - bbox[0]
            ) * torch.rand(3)
            vol_pred = query(
                gaussians,
                tv_vol_center,
                tv_vol_nVoxel,
                tv_vol_sVoxel,
                pipe,
            )["vol"]
            loss_tv = tv_3d_loss(vol_pred, reduction="mean")
            loss["tv"] = loss_tv
            loss["total"] = loss["total"] + opt.lambda_tv * loss_tv
        # 3D volume-domain high-frequency loss (explicit high-freq supervision)
        if (
            opt.lambda_hf > 0
            and iteration > opt.densify_from_iter
            and iteration % opt.hf_interval == 0
        ):
            n_hf = opt.hf_block_size
            n_full = int(scene.vol_gt.shape[0])
            dv = torch.tensor(scanner_cfg["dVoxel"], device="cuda")
            off = torch.tensor(scanner_cfg["offOrigin"], device="cuda")
            i0 = torch.randint(0, n_full - n_hf, (3,), device="cuda")
            center = (off + dv * i0).tolist()
            sVoxel_hf = (dv * n_hf).tolist()
            vol_pred = query(
                gaussians, center, [n_hf] * 3, sVoxel_hf, pipe
            )["vol"]
            vol_gt_block = scene.vol_gt[
                i0[0] : i0[0] + n_hf,
                i0[1] : i0[1] + n_hf,
                i0[2] : i0[2] + n_hf,
            ]
            if opt.hf_loss_type == "freq":
                loss_hf = hf_freq_loss(vol_pred, vol_gt_block, opt.hf_highpass)
            else:
                loss_hf = hf_grad_loss(vol_pred, vol_gt_block)
            loss["hf"] = loss_hf
            loss["total"] = loss["total"] + opt.lambda_hf * loss_hf

        loss["total"].backward()

        iter_end.record()
        torch.cuda.synchronize()

        with torch.no_grad():
            # Adaptive control
            gaussians.max_radii2D[visibility_filter] = torch.max(
                gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
            )
            gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
            if iteration < opt.densify_until_iter:
                if (
                    iteration > opt.densify_from_iter
                    and iteration % opt.densification_interval == 0
                ):
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        opt.density_min_threshold,
                        opt.max_screen_size,
                        max_scale,
                        opt.max_num_gaussians,
                        densify_scale_threshold,
                        bbox,
                        scale_anchor=opt.scale_anchor,
                    )
            if opt.bp_guided_densify and iteration < opt.densify_until_iter:
                # 路线二：高频残差反投影引导增密
                bp_view_queue.append(
                    (
                        first_cam.angle,
                        first_cam.full_proj_transform,
                        first_image.detach(),
                        first_gt_image.detach(),
                    )
                )
                if len(bp_view_queue) > opt.bp_num_views:
                    bp_view_queue.pop(0)
                if (
                    iteration > opt.densify_from_iter
                    and iteration % opt.bp_interval == 0
                ):
                    xyz = gaussians.get_xyz
                    mean_scale = gaussians.get_scaling.mean(dim=1)
                    if opt.bp_use_atb:
                        # 真·滤波反投影（TIGRE Atb）
                        heatmap = backproject_heatmap(
                            bp_view_queue, bp_geo, opt.bp_highpass
                        )
                        scores = sample_volume_at(heatmap, xyz)
                        valid = scores > 0
                    else:
                        # 重投影采样近似
                        scores, valid = compute_bp_scores(
                            xyz, bp_view_queue, opt.bp_highpass
                        )
                    S = joint_densify_score(scores, mean_scale, valid)
                    if opt.aniso_split:
                        # 思路一 (SAD-GS): 各向异性 split，只细化违反频率的轴
                        gaussians.densify_anisotropic(
                            S,
                            opt.bp_topk_ratio,
                            opt.freq_scale_beta,
                            max_num_gaussians=opt.max_num_gaussians,
                        )
                    else:
                        # 思路二 (FDC): 频率→尺度显式修正（可选，叠加在增密之上）
                        if opt.freq_scale_beta > 0:
                            gaussians.refine_scale_frequency(
                                S, opt.bp_topk_ratio, opt.freq_scale_beta
                            )
                        gaussians.densify_guided(
                            S,
                            opt.bp_topk_ratio,
                            opt.bp_scale_shrink,
                            clone_thresh=opt.bp_clone_thresh,
                            max_num_gaussians=opt.max_num_gaussians,
                        )
            if gaussians.get_density.shape[0] == 0:
                raise ValueError(
                    "No Gaussian left. Change adaptive control hyperparameters!"
                )

            # Optimization
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            # Save gaussians
            if iteration in saving_iterations or iteration == opt.iterations:
                tqdm.write(f"[ITER {iteration}] Saving Gaussians")
                scene.save(iteration, queryfunc)

            # Save checkpoints
            if iteration in checkpoint_iterations:
                tqdm.write(f"[ITER {iteration}] Saving Checkpoint")
                torch.save(
                    (gaussians.capture(), iteration),
                    ckpt_save_path + "/chkpnt" + str(iteration) + ".pth",
                )

            # Progress bar
            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "loss": f"{loss['total'].item():.1e}",
                        "pts": f"{gaussians.get_density.shape[0]:2.1e}",
                    }
                )
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Logging
            metrics = {}
            for l in loss:
                metrics["loss_" + l] = loss[l].item()
            for param_group in gaussians.optimizer.param_groups:
                metrics[f"lr_{param_group['name']}"] = param_group["lr"]
            training_report(
                tb_writer,
                iteration,
                metrics,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                lambda x, y: render(x, y, pipe),
                queryfunc,
            )


def training_report(
    tb_writer,
    iteration,
    metrics_train,
    elapsed,
    testing_iterations,
    scene: Scene,
    renderFunc,
    queryFunc,
):
    # Add training statistics
    if tb_writer:
        for key in list(metrics_train.keys()):
            tb_writer.add_scalar(f"train/{key}", metrics_train[key], iteration)
        tb_writer.add_scalar("train/iter_time", elapsed, iteration)
        tb_writer.add_scalar(
            "train/total_points", scene.gaussians.get_xyz.shape[0], iteration
        )

    if iteration in testing_iterations:
        # Evaluate 2D rendering performance
        eval_save_path = osp.join(scene.model_path, "eval", f"iter_{iteration:06d}")
        os.makedirs(eval_save_path, exist_ok=True)
        torch.cuda.empty_cache()

        validation_configs = [
            {"name": "render_train", "cameras": scene.getTrainCameras()},
            {"name": "render_test", "cameras": scene.getTestCameras()},
        ]
        psnr_2d, ssim_2d = None, None
        for config in validation_configs:
            if config["cameras"] and len(config["cameras"]) > 0:
                images = []
                gt_images = []
                image_show_2d = []
                # Render projections
                show_idx = np.linspace(0, len(config["cameras"]), 7).astype(int)[1:-1]
                for idx, viewpoint in enumerate(config["cameras"]):
                    image = renderFunc(
                        viewpoint,
                        scene.gaussians,
                    )["render"]
                    gt_image = viewpoint.original_image.to("cuda")
                    images.append(image)
                    gt_images.append(gt_image)
                    if tb_writer and idx in show_idx:
                        image_show_2d.append(
                            torch.from_numpy(
                                show_two_slice(
                                    gt_image[0],
                                    image[0],
                                    f"{viewpoint.image_name} gt",
                                    f"{viewpoint.image_name} render",
                                    vmin=gt_image[0].min() if iteration != 1 else None,
                                    vmax=gt_image[0].max() if iteration != 1 else None,
                                    save=True,
                                )
                            )
                        )
                images = torch.concat(images, 0).permute(1, 2, 0)
                gt_images = torch.concat(gt_images, 0).permute(1, 2, 0)
                psnr_2d, psnr_2d_projs = metric_proj(gt_images, images, "psnr")
                ssim_2d, ssim_2d_projs = metric_proj(gt_images, images, "ssim")
                eval_dict_2d = {
                    "psnr_2d": psnr_2d,
                    "ssim_2d": ssim_2d,
                    "psnr_2d_projs": psnr_2d_projs,
                    "ssim_2d_projs": ssim_2d_projs,
                }
                with open(
                    osp.join(eval_save_path, f"eval2d_{config['name']}.yml"),
                    "w",
                ) as f:
                    yaml.dump(
                        eval_dict_2d, f, default_flow_style=False, sort_keys=False
                    )

                if tb_writer:
                    image_show_2d = torch.from_numpy(
                        np.concatenate(image_show_2d, axis=0)
                    )[None].permute([0, 3, 1, 2])
                    tb_writer.add_images(
                        config["name"] + f"/{viewpoint.image_name}",
                        image_show_2d,
                        global_step=iteration,
                    )
                    tb_writer.add_scalar(
                        config["name"] + "/psnr_2d", psnr_2d, iteration
                    )
                    tb_writer.add_scalar(
                        config["name"] + "/ssim_2d", ssim_2d, iteration
                    )

        # Evaluate 3D reconstruction performance
        vol_pred = queryFunc(scene.gaussians)["vol"]
        vol_gt = scene.vol_gt
        psnr_3d, _ = metric_vol(vol_gt, vol_pred, "psnr")
        ssim_3d, ssim_3d_axis = metric_vol(vol_gt, vol_pred, "ssim")
        eval_dict = {
            "psnr_3d": psnr_3d,
            "ssim_3d": ssim_3d,
            "ssim_3d_x": ssim_3d_axis[0],
            "ssim_3d_y": ssim_3d_axis[1],
            "ssim_3d_z": ssim_3d_axis[2],
        }
        with open(osp.join(eval_save_path, "eval3d.yml"), "w") as f:
            yaml.dump(eval_dict, f, default_flow_style=False, sort_keys=False)
        if tb_writer:
            image_show_3d = np.concatenate(
                [
                    show_two_slice(
                        vol_gt[..., i],
                        vol_pred[..., i],
                        f"slice {i} gt",
                        f"slice {i} pred",
                        vmin=vol_gt[..., i].min(),
                        vmax=vol_gt[..., i].max(),
                        save=True,
                    )
                    for i in np.linspace(0, vol_gt.shape[2], 7).astype(int)[1:-1]
                ],
                axis=0,
            )
            image_show_3d = torch.from_numpy(image_show_3d)[None].permute([0, 3, 1, 2])
            tb_writer.add_images(
                "reconstruction/slice-gt_pred_diff",
                image_show_3d,
                global_step=iteration,
            )
            tb_writer.add_scalar("reconstruction/psnr_3d", psnr_3d, iteration)
            tb_writer.add_scalar("reconstruction/ssim_3d", ssim_3d, iteration)
        tqdm.write(
            f"[ITER {iteration}] Evaluating: psnr3d {psnr_3d:.3f}, ssim3d {ssim_3d:.3f}, psnr2d {psnr_2d:.3f}, ssim2d {ssim_2d:.3f}"
        )

        # Record other metrics
        if tb_writer:
            tb_writer.add_histogram(
                "scene/density_histogram", scene.gaussians.get_density, iteration
            )

    torch.cuda.empty_cache()


if __name__ == "__main__":
    # fmt: off
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[5_000, 10_000, 20_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    args.test_iterations.append(args.iterations)
    args.test_iterations.append(1)
    # fmt: on

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Load configuration files
    args_dict = vars(args)
    if args.config is not None:
        print(f"Loading configuration file from {args.config}")
        cfg = load_config(args.config)
        for key in list(cfg.keys()):
            args_dict[key] = cfg[key]

    # Set up logging writer
    tb_writer = prepare_output_and_logger(args)

    print("Optimizing " + args.model_path)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        tb_writer,
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
    )

    # All done
    print("Training complete.")
