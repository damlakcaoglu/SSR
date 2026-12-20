"""Evaluate a checkpoint written by train.py on the test (or val) split.

The dataset settings are read from the config.yaml saved next to the
checkpoint, so the same bands, split and crops are used as in training.

  python test.py --checkpoint checkpoint/cave/MSTPP_b8_lr0.0002/<time>/net_best.pth
  python test.py --checkpoint ... --split val --save_dir output/cave_mstpp   # also write .mat cubes
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_utils import load_yaml, finalize_dataset_cfg  # noqa: E402
from hsi_datasets import build_datasets  # noqa: E402
from model import model_generator  # noqa: E402
from train import Metrics, predict  # noqa: E402
from utils import AverageMeter  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="DL4sSR test")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--run_config", default=None, help="config.yaml of the run (default: next to the checkpoint)")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--save_dir", default=None, help="write output/target/rgb cubes as .mat (needs hdf5storage)")
    opt = p.parse_args()

    run_cfg = load_yaml(opt.run_config or os.path.join(os.path.dirname(opt.checkpoint), "config.yaml"))
    data_cfg = finalize_dataset_cfg(run_cfg["data"])
    splits, n_bands = build_datasets(data_cfg)
    ds = splits[opt.split]
    is_dfc = data_cfg["name"].lower() == "dfc2018"
    bs = opt.batch_size or (run_cfg["train"]["batch_size"] if is_dfc else 1)
    loader = DataLoader(ds, batch_size=bs, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(opt.checkpoint, map_location="cpu")
    method = ck.get("method", run_cfg["train"]["method"])
    model = model_generator(method, None, in_channels=3, out_channels=n_bands)
    model.load_state_dict({k.replace("module.", ""): v for k, v in ck["state_dict"].items()})
    model = model.to(device).eval()

    if opt.save_dir:
        import hdf5storage
        for sub in ("output", "target", "rgb"):
            os.makedirs(os.path.join(opt.save_dir, opt.split, sub), exist_ok=True)

    metrics, meters, times = Metrics(device), {k: AverageMeter() for k in ("MRAE", "RMSE", "PSNR", "SAM")}, []
    with torch.no_grad():
        for i, (rgb, hsi) in enumerate(loader):
            rgb, hsi = rgb.to(device), hsi.to(device)
            t0 = time.time()
            out = predict(model, rgb)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t0)
            for k, v in metrics(out, hsi).items():
                meters[k].update(v, rgb.shape[0])
            if opt.save_dir:
                for b in range(out.shape[0]):
                    idx = i * bs + b
                    for sub, t in (("output", out), ("target", hsi), ("rgb", rgb)):
                        hdf5storage.write({u"cube": t[b].permute(1, 2, 0).cpu().numpy().astype(np.float32)},
                                          filename=os.path.join(opt.save_dir, opt.split, sub, f"{idx:04d}.mat"),
                                          path=".", matlab_compatible=True)

    print(f"{method} on {data_cfg['name']} / {opt.split} ({len(ds)} samples), {np.mean(times):.4f}s per batch")
    print("===> MRAE     RMSE      PSNR     SAM")
    print("     {:.4f}   {:.4f}   {:.4f}   {:.4f}".format(*(meters[k].avg for k in ("MRAE", "RMSE", "PSNR", "SAM"))))


if __name__ == "__main__":
    main()
