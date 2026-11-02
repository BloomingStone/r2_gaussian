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
import sys
import os.path as osp
from argparse import ArgumentParser, Namespace

sys.path.append("./")
from r2_gaussian.utils.argument_utils import ParamGroup


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self._source_path = ""
        self._model_path = ""
        self.data_device = "cuda"
        self.ply_path = ""  # Path to initialization point cloud (if None, we will try to find `init_*.npy`.)
        self.scale_min = 0.0005  # percent of volume size
        self.scale_max = 0.5  # percent of volume size
        self.eval = True
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = osp.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.0002
        self.position_lr_final = 0.00002
        self.position_lr_max_steps = 30_000
        self.density_lr_init = 0.01
        self.density_lr_final = 0.001
        self.density_lr_max_steps = 30_000
        self.scaling_lr_init = 0.005
        self.scaling_lr_final = 0.0005
        self.scaling_lr_max_steps = 30_000
        self.rotation_lr_init = 0.001
        self.rotation_lr_final = 0.0001
        self.rotation_lr_max_steps = 30_000
        self.lambda_dssim = 0.25
        self.lambda_tv = 0.05
        self.tv_vol_size = 32
        self.density_min_threshold = 0.00001
        self.densification_interval = 100
        self.densify_from_iter = 500
        self.densify_until_iter = 15000
        self.densify_grad_threshold = 5.0e-5
        self.densify_scale_threshold = 0.1  # percent of volume size
        self.max_screen_size = None
        self.max_scale = None  # percent of volume size
        self.max_num_gaussians = 500_000
        # --- 多视角 batch 与噪声感知加权 ---
        self.batch_size = 1           # views per iteration (gradient averaging)
        self.noise_weight = False     # weight L1 by inverse signal-dependent noise variance
        self.scale_anchor = 0.0       # scale anchor (world units): gaussians with σ > this are NOT split (0 = disabled)
        # --- 路线一：频率感知投影损失 ---
        self.lambda_freq = 0.0        # weight of frequency-weighted projection loss
        self.freq_ramp_power = 1.0    # radial frequency weight exponent (1 = ramp)
        self.freq_highpass = 0.0      # cycles/pixel below which residual is zeroed (0 = full-band)
        # --- 路线二：高频残差反投影引导增密 ---
        self.bp_guided_densify = False
        self.bp_use_atb = False       # True: TIGRE Atb 真反投影; False: 重投影采样近似
        self.bp_num_views = 8         # number of recent views used for back-projection
        self.bp_highpass = 0.2        # cycles/pixel high-pass cutoff for residual
        self.bp_interval = 500        # densify guidance interval
        self.bp_topk_ratio = 0.15     # fraction of top-score primitives to split
        self.bp_scale_shrink = 0.5    # extra scale shrink for guided splits (路线 D)
        self.bp_clone_thresh = 0.0    # split/clone routing boundary (world units); <=0 = no clone
        self.freq_scale_beta = 0.0    # 思路二: frequency->scale shrink strength (>0 enables)
        self.aniso_split = False      # 思路一: per-axis anisotropic split (SAD-GS style)
        # --- 3D 体积域高频损失 ---
        self.lambda_hf = 0.0          # weight of high-frequency loss in the 3D volume domain
        self.hf_loss_type = "freq"    # "freq" (FFT high-pass) or "grad" (spatial gradient)
        self.hf_highpass = 0.2        # cycles/voxel high-pass cutoff (freq type)
        self.hf_interval = 500        # apply high-freq loss every N iterations
        self.hf_block_size = 64       # sampled block size (voxels per axis)
        super().__init__(parser, "Optimization Parameters")


def get_combined_args(parser: ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = osp.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
