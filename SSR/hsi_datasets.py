"""One data loader for all spectral super-resolution datasets (RGB -> HSI).

Supported datasets (see configs/datasets/*.yaml):
  dfc2018  one large remote-sensing scene (.mat); cut into non-overlapping patches
           and split by ratio, exactly like the original hsi_dataset_rs.py
  arad1k   NTIRE 2022 ARAD_1K: Train_RGB/ValRGB (.jpg) + Train_Spec (.mat, h5 'cube')
  cave     CAVE: one folder per scene with 31 band PNGs and an RGB .bmp
  harvard  Harvard: .mat 'ref' cubes + RGB synthesized with tools/make_harvard_rgb.py

Every dataset returns (rgb, hsi) float32 tensors shaped [3,H,W] and [C,H,W],
RGB scaled to [0,1] and HSI normalized as described per dataset below.

build_datasets(cfg) -> dict(train=..., val=..., test=...), n_bands
"""
import glob
import os
import random

import cv2
import h5py
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset, Subset


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _read_list(path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def _read_rgb(path):
    """Read an 8-bit RGB image file as float32 [H,W,3] in [0,1]."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _augment(rgb, hsi):
    """Same random rotation/flip for both [C,H,W] arrays (as in the original ARAD loader)."""
    k = random.randint(0, 3)
    if k:
        rgb, hsi = np.rot90(rgb, k, axes=(1, 2)), np.rot90(hsi, k, axes=(1, 2))
    if random.random() < 0.5:
        rgb, hsi = rgb[:, :, ::-1], hsi[:, :, ::-1]
    if random.random() < 0.5:
        rgb, hsi = rgb[:, ::-1, :], hsi[:, ::-1, :]
    return rgb, hsi


def _center_crop(a, size):
    """Crop [C,H,W] to the centre. size: int, [h,w] or None (= full image).
    Both sides are then trimmed to a multiple of 32 so U-Net style models fit."""
    _, h, w = a.shape
    if size is None:
        th, tw = h, w
    elif isinstance(size, int):
        th, tw = min(size, h), min(size, w)
    else:
        th, tw = min(size[0], h), min(size[1], w)
    th, tw = th - th % 32, tw - tw % 32
    top, left = (h - th) // 2, (w - tw) // 2
    return a[:, top:top + th, left:left + tw]


def _to_tensor(rgb, hsi):
    return (torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(hsi, dtype=np.float32)))


# --------------------------------------------------------------------------
# DFC2018: one scene, patches split by ratio (behaviour of hsi_dataset_rs.py)
# --------------------------------------------------------------------------
class DFC2018Dataset(Dataset):
    """Non-overlapping crop_size patches (stride = crop_size) of the single scene,
    row by row. HSI divided by its global maximum, RGB used as stored (0-1)."""

    def __init__(self, hsi_path, rgb_path, hsi_key, rgb_key, crop_size):
        hsi = sio.loadmat(hsi_path)[hsi_key]
        rgb = sio.loadmat(rgb_path)[rgb_key]
        mx = float(np.max(hsi))
        if mx == 0:
            raise ValueError("Maximum value of HSI data is 0, normalization cannot be performed.")
        self.hsi = (hsi / mx).astype(np.float32)          # H x W x C
        self.rgb = rgb.astype(np.float32)                 # H x W x 3
        self.n_bands = self.hsi.shape[-1]
        h, w, _ = self.hsi.shape
        self.coords = [(t, l) for t in range(0, h - crop_size + 1, crop_size)
                       for l in range(0, w - crop_size + 1, crop_size)]
        self.crop = crop_size

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        t, l = self.coords[i]
        c = self.crop
        rgb = self.rgb[t:t + c, l:l + c].transpose(2, 0, 1)
        hsi = self.hsi[t:t + c, l:l + c].transpose(2, 0, 1)
        return _to_tensor(rgb, hsi)


def _split_by_ratio(ds, train_pct, val_pct):
    n = len(ds)
    a = int(n * train_pct / 100)
    b = a + int(n * val_pct / 100)
    return Subset(ds, range(0, a)), Subset(ds, range(a, b)), Subset(ds, range(b, n))


# --------------------------------------------------------------------------
# Scene datasets (ARAD1K, CAVE, Harvard)
# --------------------------------------------------------------------------
class SceneDataset(Dataset):
    """Generic list-of-scenes dataset.

    mode='train': each item is a random crop_size crop (+ rotation/flip) of a scene;
                  one epoch = patches_per_scene crops of every scene.
    mode='eval' : each item is one whole scene, centre-cropped to eval_crop
                  (trimmed to a multiple of 32).
    Subclasses implement load(scene) -> rgb [3,H,W], hsi [C,H,W] (float32).
    """

    def __init__(self, scenes, mode, crop_size=128, patches_per_scene=16, eval_crop=None,
                 augment=True, cache=False):
        assert mode in ("train", "eval")
        self.scenes, self.mode = list(scenes), mode
        self.crop, self.pps, self.eval_crop = crop_size, patches_per_scene, eval_crop
        self.augment, self.cache = augment, cache
        self._cache = {}

    def load(self, scene):
        raise NotImplementedError

    def _get(self, idx):
        if self.cache and idx in self._cache:
            rgb, hsi = self._cache[idx]
            return rgb.astype(np.float32), hsi.astype(np.float32)
        rgb, hsi = self.load(self.scenes[idx])
        assert rgb.shape[1:] == hsi.shape[1:], f"{self.scenes[idx]}: RGB {rgb.shape} vs HSI {hsi.shape}"
        if self.cache:   # stored as float16 to halve memory
            self._cache[idx] = (rgb.astype(np.float16), hsi.astype(np.float16))
        return rgb, hsi

    def __len__(self):
        return len(self.scenes) * (self.pps if self.mode == "train" else 1)

    def __getitem__(self, i):
        if self.mode == "eval":
            rgb, hsi = self._get(i)
            return _to_tensor(_center_crop(rgb, self.eval_crop), _center_crop(hsi, self.eval_crop))
        rgb, hsi = self._get(i // self.pps)
        _, h, w = hsi.shape
        c = self.crop
        t, l = random.randint(0, h - c), random.randint(0, w - c)
        rgb, hsi = rgb[:, t:t + c, l:l + c], hsi[:, t:t + c, l:l + c]
        if self.augment:
            rgb, hsi = _augment(rgb, hsi)
        return _to_tensor(rgb, hsi)


class ARAD1KDataset(SceneDataset):
    """ARAD_1K (NTIRE 2022). The cubes are already normalized to [0,1] by the
    challenge ('norm_factor'); stored as [C,W,H] and transposed here."""
    n_bands = 31

    def __init__(self, root, scenes, rgb_dir, **kw):
        super().__init__(scenes, **kw)
        self.root, self.rgb_dir = root, rgb_dir

    def load(self, scene):
        with h5py.File(os.path.join(self.root, "Train_Spec", scene + ".mat"), "r") as m:
            hsi = np.array(m["cube"], dtype=np.float32).transpose(0, 2, 1)
        rgb = _read_rgb(os.path.join(self.root, self.rgb_dir, scene + ".jpg")).transpose(2, 0, 1)
        return rgb, hsi


class CAVEDataset(SceneDataset):
    """CAVE: 31 band PNGs (16-bit, 400-700 nm) scaled to [0,1] by 65535.
    watercolors_ms stores 8-bit 3-channel PNGs; their first channel is used, scaled by 255."""
    n_bands = 31

    def __init__(self, root, scenes, **kw):
        super().__init__(scenes, **kw)
        self.root = root

    def load(self, scene):
        d = os.path.join(self.root, scene)
        pngs = sorted(glob.glob(os.path.join(d, "**", "*_ms_[0-9][0-9].png"), recursive=True))
        bmps = glob.glob(os.path.join(d, "**", "*.bmp"), recursive=True)
        if len(pngs) != 31 or len(bmps) != 1:
            raise RuntimeError(f"{d}: expected 31 band PNGs and 1 RGB bmp, found {len(pngs)} and {len(bmps)}")
        bands = []
        for p in pngs:
            im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if im.ndim == 3:
                im = im[..., 0]
            scale = 65535.0 if im.dtype == np.uint16 else 255.0
            bands.append(im.astype(np.float32) / scale)
        hsi = np.stack(bands, 0)
        rgb = _read_rgb(bmps[0]).transpose(2, 0, 1)
        return rgb, hsi


class HarvardDataset(SceneDataset):
    """Harvard: 'ref' cube (1040x1392x31, 420-720 nm) divided by its own maximum
    (the same per-image normalization HSI2RGB used to render the RGB)."""
    n_bands = 31

    def __init__(self, root, scenes, rgb_dir="RGB", **kw):
        super().__init__(scenes, **kw)
        self.root, self.rgb_dir = root, rgb_dir

    def load(self, scene):
        ref = sio.loadmat(os.path.join(self.root, scene + ".mat"))["ref"].astype(np.float32)
        hsi = (ref / ref.max()).transpose(2, 0, 1)
        rgb = _read_rgb(os.path.join(self.root, self.rgb_dir, scene + ".png")).transpose(2, 0, 1)
        return rgb, hsi


# --------------------------------------------------------------------------
# factory
# --------------------------------------------------------------------------
def build_datasets(cfg):
    """cfg: dict from configs/datasets/<name>.yaml (paths relative to the yaml's
    'root'). Returns ({'train','val','test'}: Dataset, n_bands)."""
    name = cfg["name"].lower()
    root = cfg["root"]

    if name == "dfc2018":
        ds = DFC2018Dataset(os.path.join(root, cfg["hsi_file"]), os.path.join(root, cfg["rgb_file"]),
                            cfg["hsi_key"], cfg["rgb_key"], cfg["crop_size"])
        tr, va, te = _split_by_ratio(ds, cfg["train_ratio"], cfg["val_ratio"])
        return {"train": tr, "val": va, "test": te}, ds.n_bands

    split = {k: _read_list(os.path.join(root, cfg["splits"][k])) for k in ("train", "val", "test")}
    common_train = dict(mode="train", crop_size=cfg["crop_size"], patches_per_scene=cfg["patches_per_scene"],
                        augment=cfg.get("augment", True), cache=cfg.get("cache", False))
    common_eval = dict(mode="eval", eval_crop=cfg.get("eval_crop"), cache=cfg.get("cache", False))

    if name == "arad1k":
        mk = lambda s, rgb_dir, kw: ARAD1KDataset(root, s, rgb_dir, **kw)
        out = {"train": mk(split["train"], "Train_RGB", common_train),
               "val": mk(split["val"], "ValRGB", common_eval),
               "test": mk(split["test"], "ValRGB", common_eval)}
        if split["test"] == split["val"]:
            out["test"] = out["val"]    # ARAD1K: no GT for the official test set, val doubles as test
        return out, ARAD1KDataset.n_bands
    if name == "cave":
        return {k: CAVEDataset(root, split[k], **(common_train if k == "train" else common_eval))
                for k in ("train", "val", "test")}, CAVEDataset.n_bands
    if name == "harvard":
        return {k: HarvardDataset(root, split[k], rgb_dir=cfg.get("rgb_dir", "RGB"),
                                  **(common_train if k == "train" else common_eval))
                for k in ("train", "val", "test")}, HarvardDataset.n_bands
    raise ValueError(f"unknown dataset '{cfg['name']}' (dfc2018, arad1k, cave, harvard)")
