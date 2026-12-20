"""Train a spectral super-resolution model (RGB -> HSI) on any configured dataset.

One epoch = one pass over the training loader; the cosine learning rate is
stepped every iteration. The model's output size is
taken from the dataset, so every model is built for 31 bands on ARAD1K / CAVE /
Harvard and 48 bands on DFC2018.

Examples (from the SSR folder):
  python train.py --dataset dfc2018 --method HSCNN+
  python train.py --dataset cave --method MSTPP --batch_size 8 --end_epoch 100
  python train.py --dataset arad1k --method AWAN --data.crop_size 64 --threads 4
  python train.py --config configs/my_run.yaml
"""
import datetime
import os
import random
import sys
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_utils import parse_config  # noqa: E402
from hsi_datasets import build_datasets  # noqa: E402
from model import model_generator  # noqa: E402
from utils import AverageMeter, initialize_logger, time2file_name, Loss_MRAE, Loss_RMSE, Loss_PSNR, Loss_SAM  # noqa: E402


def amp_enabled(device, opt):
    if device.type != "cuda" or not opt.amp:
        return False
    name = torch.cuda.get_device_name(0)
    if "GTX 16" in name:
        # GTX 16xx (Turing without tensor cores) returns NaN from some float16 convolutions
        # (seen with CanNet on a GTX 1660 Ti), and float32 is faster there anyway.
        print(f"AMP disabled on {name}: float16 convolutions are unreliable on GTX 16xx cards")
        return False
    return True


class Metrics:
    def __init__(self, device):
        self.fns = {"MRAE": Loss_MRAE().to(device), "RMSE": Loss_RMSE().to(device),
                    "PSNR": Loss_PSNR().to(device), "SAM": Loss_SAM().to(device)}

    def __call__(self, out, target):
        r = {k: self.fns[k](out, target).item() for k in ("RMSE", "SAM")}
        # MRAE is undefined where the ground truth is exactly 0 (CAVE has such pixels, which made
        # every CAVE scene infinite); average the relative error over pixels with target > 0 only.
        valid = target > 0
        r["MRAE"] = (torch.abs(out - target)[valid] / target[valid]).mean().item() if valid.any() else float("nan")
        r["PSNR"] = self.fns["PSNR"](out.clone(), target.clone()).item()   # Loss_PSNR works in place
        return r


def _forward_tiled(model, x, tile, overlap):
    """Run the model on overlapping tile x tile windows and average the overlaps.
    Image sides are multiples of 32 (see hsi_datasets._center_crop), so are the tiles."""
    _, _, h, w = x.shape
    th, tw = min(tile, h), min(tile, w)
    def starts(n, t):
        s = list(range(0, n - t + 1, max(t - overlap, 32)))
        return s if s[-1] == n - t else s + [n - t]
    out = cnt = None
    for t in starts(h, th):
        for l in starts(w, tw):
            y = model(x[:, :, t:t + th, l:l + tw]).float()
            if out is None:
                out = x.new_zeros((x.shape[0], y.shape[1], h, w), dtype=torch.float32)
                cnt = x.new_zeros((1, 1, h, w), dtype=torch.float32)
            out[:, :, t:t + th, l:l + tw] += y
            cnt[:, :, t:t + th, l:l + tw] += 1
    return out / cnt


@torch.no_grad()
def predict(model, x, tile=128, overlap=32):
    """Whole-image inference. Models with global attention over all pixels (e.g. AWAN)
    run out of GPU memory on full scenes; they are then evaluated in overlapping tiles."""
    if not getattr(model, "_eval_tiled", False):
        try:
            return model(x).float()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            model._eval_tiled = True
            print(f"\n [eval] out of GPU memory on a {x.shape[2]}x{x.shape[3]} image; "
                  f"using {tile}x{tile} tiles with {overlap}px overlap from now on")
    return _forward_tiled(model, x, tile, overlap)


@torch.no_grad()
def evaluate(model, loader, device, metrics, use_amp):
    model.eval()
    meters = {k: AverageMeter() for k in ("MRAE", "RMSE", "PSNR", "SAM")}
    for rgb, hsi in loader:
        rgb, hsi = rgb.to(device, non_blocking=True), hsi.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = predict(model, rgb)
        m = metrics(out.float(), hsi)
        if np.isfinite(m["MRAE"]):
            for k, v in m.items():
                meters[k].update(v, rgb.shape[0])
    return {k: (v.avg if v.count else float("nan")) for k, v in meters.items()}


def train_one_epoch(model, loader, optimizer, scheduler, scaler, criterion, device, epoch, iteration,
                    use_amp, max_iters):
    model.train()
    losses = AverageMeter()
    t0 = time.time()
    for b, (rgb, hsi) in enumerate(loader):
        rgb, hsi = rgb.to(device, non_blocking=True), hsi.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(rgb)
            loss = criterion(out.float(), hsi)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.update(loss.item())
        iteration += 1
        if iteration % 20 == 0:
            print(f"\r ===> Epoch[{epoch}]({b + 1}/{len(loader)}): train_loss.avg={losses.avg:.6f} "
                  f"time/20it={time.time() - t0:.2f}s lr={optimizer.param_groups[0]['lr']:.9f}", end="")
            t0 = time.time()
        if max_iters and b + 1 >= max_iters:
            break
    return iteration, losses.avg


def save(path, epoch, iteration, model, optimizer, best_mrae, opt, data_cfg, n_bands):
    sd = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save({"epoch": epoch, "iter": iteration, "state_dict": sd, "optimizer": optimizer.state_dict(),
                "best_mrae": best_mrae, "method": opt.method, "dataset": data_cfg["name"],
                "in_channels": 3, "out_channels": n_bands}, path)


def main():
    opt, data_cfg = parse_config("DL4sSR training")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(opt.gpus)
    if opt.seed is not None:
        random.seed(opt.seed); np.random.seed(opt.seed); torch.manual_seed(opt.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cudnn.benchmark = False

    # ---- data ----
    print(f"\nloading dataset '{data_cfg['name']}' from {data_cfg['root']} ...")
    splits, n_bands = build_datasets(data_cfg)
    print(f"bands={n_bands}  train={len(splits['train'])}  val={len(splits['val'])}  test={len(splits['test'])}")
    eval_bs = opt.batch_size if data_cfg["name"].lower() == "dfc2018" else 1   # whole scenes: one at a time
    workers = int(opt.threads)
    train_loader = DataLoader(splits["train"], batch_size=opt.batch_size, shuffle=True, num_workers=workers,
                              pin_memory=device.type == "cuda", drop_last=True, persistent_workers=workers > 0)
    val_loader = DataLoader(splits["val"], batch_size=eval_bs, shuffle=False, num_workers=workers,
                            pin_memory=device.type == "cuda", persistent_workers=workers > 0)

    # ---- model ----
    model = model_generator(opt.method, None, in_channels=3, out_channels=n_bands).to(device)
    print(f"{opt.method}: {sum(p.numel() for p in model.parameters()):,} parameters, output {n_bands} bands")
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = optim.Adam(model.parameters(), lr=opt.lr, betas=(0.9, 0.999))
    steps_per_epoch = len(train_loader) if not opt.max_iters_per_epoch else min(len(train_loader), opt.max_iters_per_epoch)
    total_steps = max(steps_per_epoch * (opt.end_epoch - opt.start_epoch + 1), 1)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-8)
    use_amp = amp_enabled(device, opt)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = nn.L1Loss()
    metrics = Metrics(device)

    # ---- output ----
    run_name = f"{opt.method}_b{opt.batch_size}_lr{opt.lr}"
    outf = opt.outf if os.path.isabs(opt.outf) else os.path.join(os.path.dirname(os.path.abspath(__file__)), opt.outf)
    save_dir = os.path.join(outf, data_cfg["name"], run_name, time2file_name(str(datetime.datetime.now())))
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "config.yaml"), "w") as f:   # exact settings of this run
        yaml.safe_dump({"train": vars(opt), "data": data_cfg, "n_bands": n_bands}, f, sort_keys=False)
    logger = initialize_logger(os.path.join(save_dir, "train.log"))
    logger.info("dataset=%s method=%s bands=%d batch=%d lr=%g", data_cfg["name"], opt.method, n_bands,
                opt.batch_size, opt.lr)
    print("saving to", save_dir)

    # ---- resume ----
    start_epoch, iteration, best_mrae = opt.start_epoch, 0, float("inf")
    if opt.pretrained_model_path:
        ck = torch.load(opt.pretrained_model_path, map_location=device)
        target = model.module if isinstance(model, nn.DataParallel) else model
        target.load_state_dict({k.replace("module.", ""): v for k, v in ck["state_dict"].items()})
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch, iteration = ck.get("epoch", 0) + 1, ck.get("iter", 0)
        best_mrae = ck.get("best_mrae", best_mrae)
        for _ in range(iteration):
            scheduler.step()
        print(f"resumed from {opt.pretrained_model_path} (epoch {start_epoch}, iteration {iteration})")

    # ---- loop ----
    for epoch in range(start_epoch, opt.end_epoch + 1):
        iteration, train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, criterion, device,
                                                epoch, iteration, use_amp, opt.max_iters_per_epoch)
        v = evaluate(model, val_loader, device, metrics, use_amp)
        print(f"\n Val MRAE {v['MRAE']:.6f}, RMSE {v['RMSE']:.6f}, PSNR {v['PSNR']:.6f}, SAM {v['SAM']:.6f}")
        improved = bool(np.isfinite(v["MRAE"])) and v["MRAE"] < best_mrae
        if improved:
            best_mrae = v["MRAE"]
            save(os.path.join(save_dir, "net_best.pth"), epoch, iteration, model, optimizer, best_mrae, opt,
                 data_cfg, n_bands)
        if not opt.save_best_only and epoch % opt.save_epoch == 0:
            save(os.path.join(save_dir, f"net_{epoch}epoch.pth"), epoch, iteration, model, optimizer, best_mrae,
                 opt, data_cfg, n_bands)
        logger.info("Iter[%06d], Epoch[%04d], lr %.9f, Train L1 %.6f, Val MRAE %.6f RMSE %.6f PSNR %.4f SAM %.4f%s",
                    iteration, epoch, optimizer.param_groups[0]["lr"], train_loss,
                    v["MRAE"], v["RMSE"], v["PSNR"], v["SAM"], "  *best*" if improved else "")
    print(f"\nbest validation MRAE {best_mrae:.6f}; checkpoint: {os.path.join(save_dir, 'net_best.pth')}")


if __name__ == "__main__":
    main()
