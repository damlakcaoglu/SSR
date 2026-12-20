"""Model zoo for DL4sSR spectral super-resolution (RGB -> HSI).

Models are imported lazily, so a model whose optional dependency is missing
(e.g. ``mamba_ssm`` for the Mamba models, or a CUDA toolchain for the RWKV
kernel) only fails when that model is actually requested.

model_generator(method, pretrained_model_path=None, in_channels=3, out_channels=31)
  * train.py passes ``out_channels`` = the band count of the dataset (48 for DFC2018, 31 otherwise).
"""
import os
import sys
import importlib

import numpy as np
import torch
import torch.nn as nn

_MODELS_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
for _p in (_MODELS_DIR, os.path.join(_MODELS_DIR, "M3SR-main")):
    if _p not in sys.path:
        sys.path.append(_p)


def _load(module_name, attr):
    return getattr(importlib.import_module(module_name), attr)


# --------------------------------------------------------------------------
# Adapters for models whose forward() needs more than the RGB image
# --------------------------------------------------------------------------
class HPRNWrapper(nn.Module):
    """HPRN (2023wu2) needs multi-scale SLIC superpixel maps as a second input.
    They are computed here from the RGB input on the fly (no gradient), with
    the scales used in the original HPRN demo code."""

    def __init__(self, in_channels=3, out_channels=31, slic_scales=(8, 12, 16, 20)):
        super().__init__()
        HPRN = _load("2023wu2", "HPRN")
        self.slic_scales = tuple(slic_scales)
        self.net = HPRN(inplanes=in_channels, outplanes=out_channels, interplanes=200, n_DRBs=10,
                        window_size=8 * 8, n_scales=len(self.slic_scales), patch_num=4)

    @torch.no_grad()
    def _semantic_labels(self, rgb):
        from skimage import segmentation
        labels = []
        for img in rgb.detach().float().cpu().numpy():
            img = np.transpose(img[:3], (1, 2, 0))
            lo, hi = img.min(), img.max()
            img = np.uint8(255.0 * (img - lo) / (hi - lo + 1e-8))
            per_scale = [segmentation.slic(img, start_label=1, n_segments=s)[None] for s in self.slic_scales]
            labels.append(np.concatenate(per_scale, axis=0))
        return torch.from_numpy(np.stack(labels).astype(np.float32)).to(rgb.device)

    def forward(self, x):
        return self.net(x, self._semantic_labels(x))


class DAUNetWrapper(nn.Module):
    """DAU-Net (2023du) is a deep-unfolding model that needs the camera spectral
    response (CSR) matrix [3 x bands]. DFC2018 provides none, so a CSR matrix is
    learned jointly with the network (initialised to a uniform average)."""

    def __init__(self, in_channels=3, out_channels=31, channels=48, iters=12):
        super().__init__()
        ModelNet = _load("2023du", "ModelNet")
        self.net = ModelNet(channels=channels, iter=iters, n_bands=out_channels, in_channels=in_channels)
        self.csr = nn.Parameter(torch.full((in_channels, out_channels), 1.0 / out_channels))

    def forward(self, x):
        res = self.csr.to(x.dtype).unsqueeze(0).expand(x.shape[0], -1, -1)
        return self.net(x, res)


# --------------------------------------------------------------------------
# Registry: name -> builder(in_channels, out_channels)
# --------------------------------------------------------------------------
def _gmsr(i, o):
    if o != 48:
        raise ValueError("GMSR has a hard-coded 48-band output; out_channels must be 48 (got %d)" % o)
    return _load("2024wang", "GMSR")(inp_channels=i, out_channels=o, dim=o)


MODEL_BUILDERS = {
    # ---- original DL4sSR models ----
    "DenseUnet": lambda i, o: _load("2017galliani", "DenseU")(in_channel=i, out_channel=o),
    "CanNet":    lambda i, o: _load("2018can", "Cannet")(in_channel=i, out_channel=o),
    "HSCNN+":    lambda i, o: _load("2018shi", "hscnn_plus")(38, in_channels=i, out_channels=o),
    "sRCNN":     lambda i, o: _load("2019gewali", "sRCNN")(in_channel=i, out_channel=o, L=16, F=128, K=3, P=1),
    "AWAN":      lambda i, o: _load("2020li2", "AWAN")(inplanes=i, planes=o, reduction=8),
    "FMNet":     lambda i, o: _load("2020zhang_sSR", "FMNet")(bNum=3, nblocks=4, input_features=o, num_features=64, out_features=o),
    "HRNet":     lambda i, o: _load("2020zhao", "SGN")(in_channels=i, out_channels=o),
    "HSRnet":    lambda i, o: _load("2021he", "HSRnet")(i, o),
    "HSACS":     lambda i, o: _load("2021li", "HSACS")(inplanes=i, planes=o),
    "GDNet":     lambda i, o: _load("2021zhu", "reconnet")(in_ch=i, out_ch=o),
    "SSDCN":     lambda i, o: _load("2022chen", "SSDCN")(in_channels=i, out_channels=o),
    # ---- more recent models ----
    "MSCNN":     lambda i, o: _load("2018yan", "Model")(input_features=i, output_features=o),
    "MPRNet":    lambda i, o: _load("2021zamir", "MPRNet")(in_c=o, out_c=o, n_feat=o, scale_unetfeats=o, scale_orsnetfeats=o),
    "MSTPP":     lambda i, o: _load("2022cai", "MST_Plus_Plus")(in_channels=i, out_channels=o, n_feat=o, stage=3),
    "HDNet":     lambda i, o: _load("2022hu", "HDNet")(in_ch=i, out_ch=o),
    "DRCRNet":   lambda i, o: _load("2022li", "DRCR")(inplanes=i, planes=o, channels=200, n_DRBs=8),
    "DAUNet":    lambda i, o: DAUNetWrapper(in_channels=i, out_channels=o),
    "RepCPSI":   lambda i, o: _load("2023wu", "RepCPSI")(in_channels=i, out_channels=o),
    "HPRN":      lambda i, o: HPRNWrapper(in_channels=i, out_channels=o),
    "MSFN":      lambda i, o: _load("2024wu", "MSFN")(in_channels=i, out_channels=o, n_feat=o, stage=3),
    # ---- need Linux + CUDA extras (mamba_ssm / triton / nvcc) ----
    "GMSR":        _gmsr,
    "SSRMamba":    lambda i, o: _load("2025li", "SSRMamba")(hsi_bands=o),
    "M3SR":        lambda i, o: _load("2026zhang", "M3SR")(in_channels=i, out_channels=o, n_feat=o),
    "RestoreRWKV": lambda i, o: _load("2024yang", "Restore_RWKV")(inp_channels=i, out_channels=o),
}
# alternative spellings used in the other code bases
MODEL_ALIASES = {"DRCR": "DRCRNet", "MST++": "MSTPP"}

AVAILABLE_METHODS = sorted(MODEL_BUILDERS)


def model_generator(method, pretrained_model_path=None, in_channels=3, out_channels=31):
    method = MODEL_ALIASES.get(method, method)
    if method not in MODEL_BUILDERS:
        raise ValueError(f"Method {method} is not defined. Available: {', '.join(AVAILABLE_METHODS)}")
    model = MODEL_BUILDERS[method](in_channels, out_channels)
    if pretrained_model_path is not None:
        print(f'load model from {pretrained_model_path}')
        checkpoint = torch.load(pretrained_model_path, map_location="cpu")
        model.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint['state_dict'].items()},
                              strict=True)
    return model
