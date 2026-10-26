"""Sweep projection count at fixed angular range for FDK and R2-Gaussian.

Configs (angular step in parentheses — each 200° config has a 360° counterpart
with the same step, isolating angular range vs view-density):
    200°: 139 (1.44°) / 200 (1.0°) / 250 (0.8°) / 300 (0.67°)
    360°: 200 (1.8°)  / 360 (1.0°) / 450 (0.8°) / 540 (0.67°)

For each (angle, n_views): generate projections, FDK reconstruction, and
R2-Gaussian training. Reports full PSNR and low/mid/high band SNR, and draws
PSNR / high-freq / low-freq vs view-count curves.

Prerequisites
-------------
* Pixi env ready (tigre, simple_knn, xray rasterizer, torch+CUDA).
* Ground-truth volume at `data_generator/synthetic_dataset/volume_processed/0_foot.npy`.
  If missing, regenerate it:
      curl -L --fail -C - -o data_generator/synthetic_dataset/volume_raw/foot_256x256x256_uint8.raw \\
          http://klacansky.com/open-scivis-datasets/foot/foot_256x256x256_uint8.raw
      pixi run python data_generator/synthetic_dataset/process_raw_data.py \\
          --metadata data_generator/synthetic_dataset/raw_metadata_foot.py \\
          --output data_generator/synthetic_dataset/volume_processed --target_size 256

Usage
-----
    CUDA_VISIBLE_DEVICES=0 pixi run python -u scripts/sweep_views.py
    CUDA_VISIBLE_DEVICES=0 pixi run python -u scripts/sweep_views.py --iterations 1000  # quick smoke

Resumable: skips any step whose output exists, and saves partial results after
each config. TIGRE refuses when the GPU has <50% free memory (shared-machine
contention), so each step is retried with backoff.
"""
import os
import os.path as osp
import sys
import time
import subprocess
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from argparse import ArgumentParser

VOL = "data_generator/synthetic_dataset/volume_processed/0_foot.npy"
SCANNER = {200: "data_generator/synthetic_dataset/scanner/cone_beam_200.yml",
           360: "data_generator/synthetic_dataset/scanner/cone_beam_360.yml"}
CONFIGS = [(200, 139), (200, 200), (200, 250), (200, 300),
           (360, 200), (360, 360), (360, 450), (360, 540)]
OUT_ROOT = "output/sweep_views"
RESULTS_JSON = osp.join(OUT_ROOT, "sweep_views_results.json")


def run(cmd, log, max_retries=5, retry_sleep=120):
    """Run a subprocess, retrying on failure (e.g. GPU contention)."""
    for attempt in range(max_retries):
        try:
            with open(log, "w") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"    command failed (attempt {attempt + 1}/{max_retries}): "
                  f"exit {e.returncode}", flush=True)
            if attempt < max_retries - 1:
                print(f"    retrying in {retry_sleep}s ...", flush=True)
                time.sleep(retry_sleep)
    return False


def full_psnr(gt, pred):
    mse = np.mean((gt - pred) ** 2)
    return float(10 * np.log10(1.0 / (mse + 1e-12)))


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
        out[name] = float(10 * np.log10(Pg[m].sum() / (Fe[m].sum() + eps)))
    return out


def process(angle, n_views, args):
    tag = f"a{angle}_n{n_views}"
    data_dir = osp.join("data/sweep_views", tag)
    case_dir = osp.join(data_dir, "0_foot_cone")
    fdk_dir = osp.join(OUT_ROOT, tag + "_fdk")
    r2g_dir = osp.join(OUT_ROOT, tag + "_r2g")
    log_pfx = f"/tmp/sweep_views_{tag}"

    # 1. 生成投影
    if not osp.exists(osp.join(case_dir, "meta_data.json")):
        print(f"[{tag}] generate data ...", flush=True)
        if not run([sys.executable, "data_generator/synthetic_dataset/generate_data.py",
                    "--vol", VOL, "--scanner", SCANNER[angle], "--output", data_dir,
                    "--n_train", str(n_views), "--n_test", "100"],
                   log_pfx + "_gen.log", args.max_retries, args.retry_sleep):
            return None

    gt = np.load(osp.join(case_dir, "vol_gt.npy"))

    # 2. FDK
    if not osp.exists(osp.join(fdk_dir, "vol_fdk.npy")):
        print(f"[{tag}] FDK ...", flush=True)
        if not run([sys.executable, "scripts/recon_fdk.py", "-s", case_dir, "-m", fdk_dir],
                   log_pfx + "_fdk.log", args.max_retries, args.retry_sleep):
            return None
    vol_fdk = np.load(osp.join(fdk_dir, "vol_fdk.npy"))

    # 3. R2G：初始化 + 训练
    init_path = osp.join(case_dir, "init_0_foot_cone.npy")
    if not osp.exists(init_path):
        print(f"[{tag}] init ...", flush=True)
        if not run([sys.executable, "initialize_pcd.py", "--data", case_dir,
                    "--n_points", "50000"],
                   log_pfx + "_init.log", args.max_retries, args.retry_sleep):
            return None
    r2g_pred = osp.join(r2g_dir, "point_cloud", f"iteration_{args.iterations}", "vol_pred.npy")
    if not osp.exists(r2g_pred):
        print(f"[{tag}] train R2G ({args.iterations} iters) ...", flush=True)
        if not run([sys.executable, "train.py", "-s", case_dir, "-m", r2g_dir,
                    "--iterations", str(args.iterations)],
                   log_pfx + "_train.log", args.max_retries, args.retry_sleep):
            return None
    vol_r2g = np.load(r2g_pred)

    res = {
        "angle": angle,
        "n_views": n_views,
        "step_deg": round(angle / n_views, 4),
        "fdk_psnr": full_psnr(gt, vol_fdk),
        "r2g_psnr": full_psnr(gt, vol_r2g),
    }
    for k, v in band_snr(gt, vol_fdk).items():
        res["fdk_" + k] = round(v, 3)
    for k, v in band_snr(gt, vol_r2g).items():
        res["r2g_" + k] = round(v, 3)
    print(f"[{tag}] FDK {res['fdk_psnr']:6.2f} dB (low/mid/high "
          f"{res['fdk_low']:5.2f}/{res['fdk_mid']:5.2f}/{res['fdk_high']:5.2f}) | "
          f"R2G {res['r2g_psnr']:6.2f} dB (low/mid/high "
          f"{res['r2g_low']:5.2f}/{res['r2g_mid']:5.2f}/{res['r2g_high']:5.2f})", flush=True)
    return res


def plot(results):
    os.makedirs(OUT_ROOT, exist_ok=True)
    a200 = [r for r in results if r["angle"] == 200]
    a360 = [r for r in results if r["angle"] == 360]
    a200.sort(key=lambda r: r["n_views"])
    a360.sort(key=lambda r: r["n_views"])

    def xs(rs):
        return [r["n_views"] for r in rs]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    ax.plot(xs(a200), [r["fdk_psnr"] for r in a200], "r-o", label="FDK 200°")
    ax.plot(xs(a200), [r["r2g_psnr"] for r in a200], "b-o", label="R2G 200°")
    ax.plot(xs(a360), [r["fdk_psnr"] for r in a360], "r-s", label="FDK 360°")
    ax.plot(xs(a360), [r["r2g_psnr"] for r in a360], "b-s", label="R2G 360°")
    ax.set_xlabel("number of views"); ax.set_ylabel("Full PSNR (dB)")
    ax.set_title("Full PSNR vs view count"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(xs(a200), [r["fdk_high"] for r in a200], "r-o", label="FDK 200°")
    ax.plot(xs(a200), [r["r2g_high"] for r in a200], "b-o", label="R2G 200°")
    ax.plot(xs(a360), [r["fdk_high"] for r in a360], "r-s", label="FDK 360°")
    ax.plot(xs(a360), [r["r2g_high"] for r in a360], "b-s", label="R2G 360°")
    ax.set_xlabel("number of views"); ax.set_ylabel("High-freq SNR (dB)")
    ax.set_title("High-frequency detail vs view count"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(xs(a200), [r["fdk_low"] for r in a200], "r-o", label="FDK 200°")
    ax.plot(xs(a200), [r["r2g_low"] for r in a200], "b-o", label="R2G 200°")
    ax.plot(xs(a360), [r["fdk_low"] for r in a360], "r-s", label="FDK 360°")
    ax.plot(xs(a360), [r["r2g_low"] for r in a360], "b-s", label="R2G 360°")
    ax.set_xlabel("number of views"); ax.set_ylabel("Low-freq SNR (dB)")
    ax.set_title("Low-frequency (large-scale) vs view count"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle("View-count sweep at fixed angular range (noise-free, foot) — FDK vs R2-Gaussian",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(osp.join(OUT_ROOT, "sweep_views.png"), dpi=150, bbox_inches="tight")
    print(f"Figure saved to {osp.join(OUT_ROOT, 'sweep_views.png')}")


def main():
    parser = ArgumentParser(description="View-count sweep for FDK vs R2-Gaussian")
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-sleep", type=int, default=120)
    args = parser.parse_args()

    if not osp.exists(VOL):
        sys.exit(f"ERROR: ground-truth volume not found at {VOL}. "
                 "Regenerate it first (see script docstring).")

    # 断点续跑：加载已有结果，跳过已完成组合
    done = {}
    if osp.exists(RESULTS_JSON):
        with open(RESULTS_JSON) as f:
            for r in json.load(f):
                done[(r["angle"], r["n_views"])] = r
    results = list(done.values())

    for angle, n_views in CONFIGS:
        if (angle, n_views) in done:
            print(f"[a{angle}_n{n_views}] already done, skip", flush=True)
            continue
        res = process(angle, n_views, args)
        if res is not None:
            results.append(res)
        # 每完成一个就落盘，方便中断后续跑
        os.makedirs(OUT_ROOT, exist_ok=True)
        with open(RESULTS_JSON, "w") as f:
            json.dump(results, f, indent=2)
        plot(results)

    print(f"All done. {len(results)}/{len(CONFIGS)} configs completed.")


if __name__ == "__main__":
    main()
