"""Synthesize RGB images for the Harvard hyperspectral dataset with HSI2RGB.

Harvard (Chakrabarti & Zickler 2011) has no RGB counterparts, so they are
rendered from each 31-band cube (420-720 nm, 10 nm steps) with the colour
matching function method of Magnusson et al. 2020 (D65 illuminant, threshold
0.002 as in the HSI2RGB demo). HSI2RGB is not bundled: clone it first,
  git clone https://github.com/JakobSig/HSI2RGB tools/hsi2rgb
(or pass --hsi2rgb_dir). The unmodified repository works with any NumPy version.

Output: <harvard_dir>/RGB/<name>.png  (8-bit sRGB, same name as the .mat)

Usage:
  python tools/make_harvard_rgb.py --harvard_dir dataset/HARWARD [--hsi2rgb_dir tools/hsi2rgb] [--overwrite]
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import scipy.io as sio

HARVARD_WL = np.arange(420, 721, 10).tolist()  # 31 bands


def load_hsi2rgb(repo_dir):
    """Import HSI2RGB from a clone of github.com/JakobSig/HSI2RGB."""
    repo_dir = os.path.abspath(repo_dir)
    if not os.path.isfile(os.path.join(repo_dir, "HSI2RGB.py")):
        raise SystemExit(f"HSI2RGB.py not found in {repo_dir}. Run:\n"
                         f"  git clone https://github.com/JakobSig/HSI2RGB {repo_dir}")
    if not hasattr(np, "trapz"):          # removed in NumPy 2.4, used by HSI2RGB.py
        np.trapz = np.trapezoid
    sys.path.insert(0, repo_dir)
    from HSI2RGB import HSI2RGB
    return HSI2RGB


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--harvard_dir", required=True)
    p.add_argument("--illuminant", type=int, default=65, choices=[50, 55, 65, 75])
    p.add_argument("--threshold", type=float, default=0.002)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--hsi2rgb_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "hsi2rgb"),
                   help="clone of github.com/JakobSig/HSI2RGB (default tools/hsi2rgb)")
    opt = p.parse_args()
    HSI2RGB = load_hsi2rgb(opt.hsi2rgb_dir)
    opt.harvard_dir = os.path.abspath(opt.harvard_dir)

    out_dir = os.path.join(opt.harvard_dir, "RGB")
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(opt.harvard_dir, "*.mat")))
    print(f"{len(files)} Harvard cubes -> {out_dir}")
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        out = os.path.join(out_dir, name + ".png")
        if os.path.exists(out) and not opt.overwrite:
            continue
        hsi = sio.loadmat(f)["ref"].astype(np.float64)          # H x W x 31
        h, w, b = hsi.shape
        assert b == len(HARVARD_WL), f"{name}: expected 31 bands, got {b}"
        # NB: the HSI2RGB demo passes (xdim, ydim); the function expects (rows, cols)
        cwd = os.getcwd()
        os.chdir(opt.hsi2rgb_dir)          # HSI2RGB.py reads ./D_illuminants.mat
        try:
            rgb = HSI2RGB(HARVARD_WL, hsi.reshape(-1, b) / hsi.max(), h, w, opt.illuminant, opt.threshold)
        finally:
            os.chdir(cwd)
        rgb8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
        cv2.imwrite(out, cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR))
        print(f"  {name}: {h}x{w} -> {os.path.basename(out)}")
    print("done")


if __name__ == "__main__":
    main()
