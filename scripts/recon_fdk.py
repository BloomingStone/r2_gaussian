"""Reconstruct the scene with FDK and save vol_fdk.npy (plus vol_gt.npy).

Usage:
    python scripts/recon_fdk.py -s <data_path> -m <output_dir>
"""
import os
import os.path as osp
import sys
import copy
import numpy as np
from argparse import ArgumentParser

sys.path.append("./")
from r2_gaussian.dataset import Scene
from r2_gaussian.utils.general_utils import t2a, safe_state
from r2_gaussian.utils.ct_utils import get_geometry_tigre, recon_volume
from r2_gaussian.arguments import ModelParams


def main(dataset: ModelParams):
    scene = Scene(dataset, shuffle=False)
    scanner_cfg = scene.scanner_cfg
    geo = get_geometry_tigre(scanner_cfg)

    projs_train = np.concatenate(
        [t2a(c.original_image) for c in scene.getTrainCameras()], axis=0
    )
    train_angles = np.stack([c.angle for c in scene.getTrainCameras()], axis=0)
    vol_gt = t2a(scene.vol_gt)

    print(
        f"Run FDK on {len(train_angles)} projections over "
        f"{np.rad2deg(train_angles.max() - train_angles.min()):.2f} deg ..."
    )
    vol_fdk = recon_volume(projs_train, train_angles, copy.deepcopy(geo), "fdk")

    save_path = dataset.model_path
    os.makedirs(save_path, exist_ok=True)
    np.save(osp.join(save_path, "vol_gt.npy"), vol_gt)
    np.save(osp.join(save_path, "vol_fdk.npy"), vol_fdk)
    print(f"FDK volume saved to {save_path}")


if __name__ == "__main__":
    # fmt: off
    parser = ArgumentParser(description="FDK reconstruction")
    model = ModelParams(parser)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    # fmt: on
    safe_state(args.quiet)
    main(model.extract(args))
