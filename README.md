# Spectral super-resolution (RGB → hyperspectral) benchmark

This repository trains and evaluates deep networks that reconstruct a
hyperspectral image (HSI) from a single RGB image. It covers 24 published
models and four datasets: DFC2018, ARAD_1K, CAVE and Harvard. One training
script works for every model and dataset. You pick the dataset in a config
file, and each model is built with as many output bands as that dataset has.

It builds on the benchmark of He et al., *Spectral super-resolution meets deep
learning: achievements and challenges* (Information Fusion, 2023),
[DL4sSR](https://github.com/JiangHe96/DL4sSR). This repository keeps only
the spectral recovery part, in `SSR/` (named `2SR` in the original); the
colorization and compressive-imaging parts of the original are left out.

## Contents

```
SSR/                     spectral recovery (RGB -> HSI): everything below is about this folder
  train.py               training, any model on any dataset
  test.py                evaluate a trained checkpoint
  model.py               model registry: --method name -> network
  hsi_datasets.py        data loader for DFC2018, ARAD_1K, CAVE, Harvard
  config_utils.py        reads the YAML configs and command-line overrides
  utils.py               losses / metrics (MRAE, RMSE, PSNR, SAM), logging
  configs/
    train.yaml           default training settings
    datasets/*.yaml      one file per dataset (paths, splits, crop sizes)
  dataset/               put the datasets here (only the split lists are in git)
  tools/
    make_harvard_rgb.py  renders RGB images for Harvard (it has none)
    make_splits.py       recreates the CAVE / Harvard split lists
models/                  network definitions, one file per paper
```

## Installation

Python 3.10 or newer. Install PyTorch for your CUDA version first
(see [pytorch.org](https://pytorch.org/get-started/locally/)), then:

```bash
pip install -r requirements.txt
```

Tested on Windows 11 and Python 3.11, with torch 2.14 (CUDA 12.6) and
numpy 2.4. A few models need extra packages that only build on Linux with
CUDA, for example on Google Colab (see the [model table](#models)).

## Datasets

The datasets are not included because of their size. Download them and
arrange them under `SSR/dataset/` as shown below. The split lists
(`split_txt/`) are already in the repository. To keep the data elsewhere,
change `root:` in the dataset's config.

| dataset | bands | source | split used here |
|---|---|---|---|
| DFC2018 | 48 (380–1050 nm) | [2018 IEEE GRSS Data Fusion Contest](https://hyperspectral.ee.uh.edu/?page_id=1075) | one scene cut into 128×128 patches, first 80 % train / next 10 % val / last 10 % test |
| ARAD_1K | 31 (400–700 nm) | [NTIRE 2022 spectral recovery challenge](https://codalab.lisn.upsaclay.fr/competitions/721); spectra also on [Zenodo](https://doi.org/10.5281/zenodo.7839604) | 897 train / 50 val; val is also the test set |
| CAVE | 31 (400–700 nm) | [Columbia CAVE multispectral database](https://www.cs.columbia.edu/CAVE/databases/multispectral/) | 22 / 5 / 5 scenes |
| Harvard | 31 (420–720 nm) | [Harvard real-world hyperspectral images](https://vision.seas.harvard.edu/hyperspec/) | 36 / 7 / 7 scenes |

### Expected layout

```
SSR/dataset/
  DFC2018/                  (placeholder folder with a README.txt in git)
    DFC2018_48band.mat      key image_data: H x W x 48 hyperspectral cube
    DFC2018_RGB.mat         key RGB: H x W x 3, values 0-1, aligned with the cube
  ARAD1K/
    Train_RGB/ARAD_1K_0001.jpg ... ARAD_1K_0900.jpg
    ValRGB/ARAD_1K_0901.jpg ... ARAD_1K_0950.jpg
    Train_Spec/ARAD_1K_0001.mat ... ARAD_1K_0950.mat    (HDF5, key 'cube', training and validation spectra)
    split_txt/              (in git)
  CAVE/
    balloons_ms/ ... watercolors_ms/   32 scene folders; each holds (at any depth)
                                       31 band PNGs *_ms_01.png ... *_ms_31.png and one RGB .bmp
    split_txt/              (in git)
  HARWARD/                  (folder name as used in the config)
    img1.mat ... (50 files, key 'ref': 1040 x 1392 x 31)
    RGB/                    created by tools/make_harvard_rgb.py, see below
    split_txt/              (in git)
```

Notes per dataset:

* **DFC2018** is a single large scene. `hsi_datasets.py` cuts it into
  non-overlapping `crop_size` patches row by row and splits the patches in
  order by `train_ratio` / `val_ratio`. The HSI is divided by its global
  maximum, and the RGB file is used as stored (0–1).
* **ARAD_1K** has no public ground truth for its official test RGBs, so the
  50 validation scenes serve as both validation and test set.
  `train_list.txt` leaves out scenes 0314, 0340 and 0531, whose spectra contain
  negative values (0531 is almost entirely dark). To train on all 900, set
  `splits.train: split_txt/train_list_900.txt` in `configs/datasets/arad1k.yaml`.
* **CAVE**: the band PNGs are 16-bit and divided by 65535. In some copies,
  `watercolors_ms` stores 8-bit 3-channel PNGs instead; the loader handles
  both.
* **Harvard** comes without RGB images. Render them once before training with
  [HSI2RGB](https://github.com/JakobSig/HSI2RGB) (Magnusson et al., IGARSS
  2020; CIE colour matching functions, D65 illuminant):

  ```bash
  cd SSR
  git clone https://github.com/JakobSig/HSI2RGB tools/hsi2rgb
  python tools/make_harvard_rgb.py --harvard_dir dataset/HARWARD
  ```

  This writes `dataset/HARWARD/RGB/<name>.png`. Each cube is divided by its
  own maximum, both for rendering and in the loader.

`tools/make_splits.py --dataset_root dataset` regenerates the CAVE and
Harvard lists with the same seed (2026). You only need it if you change the
split.

## Training

Run from the `SSR` folder:

```bash
cd SSR
python train.py --dataset dfc2018 --method HSCNN+
python train.py --dataset cave    --method MSTPP --batch_size 8 --end_epoch 100
python train.py --dataset arad1k  --method AWAN  --data.crop_size 64 --threads 4
python train.py --dataset harvard --method HRNet --lr 4e-4
```

Defaults come from `configs/train.yaml`. Any key there can be overridden as
`--key value`. Dataset settings use the `data.` prefix, for example
`--data.crop_size 64` or `--data.splits.train split_txt/train_list_900.txt`.
For repeated experiments, copy `train.yaml`, edit it and pass
`--config path/to/my.yaml`.

| key (`train.yaml`) | default | meaning |
|---|---|---|
| `dataset` | dfc2018 | `dfc2018`, `arad1k`, `cave`, `harvard`, or a path to a dataset YAML |
| `method` | HSCNN+ | model name, see [Models](#models) |
| `lr`, `batch_size` | 2e-4, 16 | Adam learning rate (cosine decay to 1e-8), batch size |
| `accum_steps` | 1 | split each batch into this many micro-batches (gradient accumulation): less GPU memory, same effective batch |
| `start_epoch`, `end_epoch` | 1, 200 | epochs to run |
| `save_epoch` | 5 | also keep a checkpoint every N epochs |
| `save_best_only` | false | keep only `net_best.pth` |
| `threads` | 0 | DataLoader workers |
| `outf` | checkpoint/ | output folder |
| `amp` | true | float16 mixed precision on GPU (off automatically on GTX 16xx cards, see below) |
| `max_iters_per_epoch` | 0 | if > 0, stop each epoch early (quick tests) |
| `seed` | null | random seed |
| `pretrained_model_path` | null | resume from a checkpoint written by `train.py` |

| key (`configs/datasets/*.yaml`) | meaning |
|---|---|
| `root` | dataset folder, relative to `SSR/` or absolute |
| `crop_size` | training patch size (DFC2018: patch size of the split) |
| `patches_per_scene` | random crops taken from every training scene per epoch (ARAD_1K, CAVE, Harvard) |
| `augment` | random 90° rotations and flips |
| `eval_crop` | centre crop for val/test; `null` = whole image. Harvard uses 512, because whole 1040×1392 scenes do not fit in 6 GB of GPU memory |
| `cache` | keep decoded scenes in RAM as float16 (CAVE ≈ 0.5 GB, Harvard ≈ 3.5 GB) |
| `splits` | train / val / test list files |

**How an epoch works:** one epoch is one pass over the training set: all
DFC2018 training patches, or `patches_per_scene` random crops of every scene.
The learning rate follows a cosine schedule that is updated after every
iteration. The model is validated after each epoch. Validation and test use
whole scenes (or `eval_crop`), trimmed to a multiple of 32 pixels so that
U-Net style models fit.

**Output:** `checkpoint/<dataset>/<method>_b<batch>_lr<lr>/<date_time>/` contains

* `config.yaml`: the exact training and dataset settings of the run
* `train.log`: training loss and validation metrics per epoch
* `net_best.pth`: the epoch with the lowest validation MRAE
* `net_<N>epoch.pth`: every `save_epoch` epochs

## Testing

```bash
python test.py --checkpoint checkpoint/cave/MSTPP_b8_lr0.0002/<date_time>/net_best.pth
python test.py --checkpoint <...>/net_best.pth --split val --save_dir output/cave_mstpp
```

`test.py` reads the `config.yaml` saved next to the checkpoint, so it uses the
same dataset, bands and split as the training run. It prints MRAE, RMSE, PSNR
and SAM. `--save_dir` also writes the reconstructed, ground-truth and RGB
images as `.mat` files.

**About MRAE:** MRAE is averaged over pixels whose ground truth is above 0,
because relative error is undefined at 0. CAVE contains pixels that are
exactly 0, which would otherwise make every CAVE score infinite. CAVE's dark
backgrounds still inflate its MRAE, so RMSE, PSNR and SAM are the more
meaningful numbers on CAVE.

## Models

Use the name in the first column with `--method`. The network files are in
`models/`.

| `--method` | paper (file in `models/`) | notes |
|---|---|---|
| DenseUnet | Galliani et al. 2017 (`2017galliani`) | |
| CanNet | Can & Timofte 2018 (`2018can`) | |
| HSCNN+ | Shi et al. 2018 (`2018shi`) | |
| MSCNN | Yan et al. 2018 (`2018yan`) | |
| sRCNN | Gewali et al. 2019 (`2019gewali`) | very memory hungry: about 15 GB even at batch 2, crop 64 |
| AWAN | Li et al. 2020 (`2020li2`) | global attention: whole scenes do not fit in 6 GB, so validation/test fall back to 128×128 tiles automatically (slower) |
| FMNet | Zhang et al. 2020 (`2020zhang_sSR`) | |
| HRNet | Zhao et al. 2020 (`2020zhao`) | |
| HSRnet | He et al. 2021 (`2021he`) | branch widths scale with the band count |
| HSACS | Li et al. 2021 (`2021li`) | GPU only |
| GDNet | Zhu et al. 2021 (`2021zhu`) | |
| MPRNet | Zamir et al. 2021 (`2021zamir`) | |
| SSDCN | Chen et al. 2022 (`2022chen`) | |
| MSTPP (or `MST++`) | Cai et al. 2022 (`2022cai`) | |
| HDNet | Hu et al. 2022 (`2022hu`) | |
| DRCRNet (or `DRCR`) | Li et al. 2022 (`2022li`) | |
| DAUNet | Du et al. 2023 (`2023du`) | learns the camera response, see below |
| RepCPSI | Wu et al. 2023 (`2023wu`) | |
| HPRN | Wu et al. 2023 (`2023wu2`) | computes superpixel maps itself, see below |
| MSFN | Wu et al. 2024 (`2024wu`) | |
| GMSR | Wang et al. 2024 (`2024wang`) | needs `mamba-ssm` (Linux + CUDA); 48 bands only |
| SSRMamba | Li et al. 2025 (`2025li`, `mamba_2025li`) | needs `mamba-ssm` (Linux + CUDA) |
| M3SR | Zhang et al. 2026 (`2026zhang`, `M3SR-main/`) | needs `mamba-ssm`, `triton`, `pytorch_wavelets` (Linux + CUDA) |
| RestoreRWKV | Yang et al. 2024 (`2024yang`, `cuda/`) | compiles a CUDA kernel at import, needs `nvcc` (Linux) |

Models are imported only when selected, so a missing optional package only
affects the model that needs it. On Colab:
`pip install mamba-ssm causal-conv1d pytorch_wavelets`.

**HPRN** expects multi-scale SLIC superpixel maps as a second input. The
wrapper in `model.py` computes them from each RGB batch (8, 12, 16 and 20
segments, as in the authors' demo). SLIC runs on the CPU, so HPRN is slower
than models of similar size.

**DAU-Net** is a deep-unfolding network that needs the camera spectral
response (a 3 × bands matrix). The datasets do not come with one, so the
wrapper learns it, starting from a uniform average. If you know your sensor's
response, replace `self.csr` in `DAUNetWrapper` with a fixed tensor.

## Papers

The paper behind each model, with a link to it and to the authors' code where
it is public. Venues and years are those of the journal or conference version.

| `--method` | paper | venue | links |
|---|---|---|---|
| DenseUnet | S. Galliani et al., "Learned spectral super-resolution" | arXiv 2017 | [paper](https://arxiv.org/abs/1703.09470) |
| CanNet | Y. B. Can, R. Timofte, "An efficient CNN for spectral reconstruction from RGB images" | arXiv 2018 | [paper](https://arxiv.org/abs/1804.04647), [code](https://github.com/ybarancan/efficient_spectral_cnn) |
| HSCNN+ | Z. Shi et al., "HSCNN+: Advanced CNN-based hyperspectral recovery from RGB images" | CVPRW 2018 | [paper](https://openaccess.thecvf.com/content_cvpr_2018_workshops/w13/html/Shi_HSCNN_Advanced_CNN-Based_CVPR_2018_paper), [code](https://github.com/ngchc/HSCNN-Plus) |
| MSCNN | Y. Yan et al., "Accurate spectral super-resolution from single RGB image using multi-scale CNN" | PRCV 2018 | [paper](https://arxiv.org/abs/1806.03575), [code](https://github.com/SaoYan/Multiscale-Super-Spectral) |
| sRCNN | U. B. Gewali, S. T. Monteiro, E. Saber, "Spectral super-resolution with optimized bands" | Remote Sensing 2019 | [paper](https://www.mdpi.com/2072-4292/11/14/1648), [code](https://github.com/UBGewali/optimized-spectral-superresolution) |
| AWAN | J. Li et al., "Adaptive weighted attention network with camera spectral sensitivity prior for spectral reconstruction from RGB images" | CVPRW 2020 | [paper](https://arxiv.org/abs/2005.09305), [code](https://github.com/Deep-imagelab/AWAN) |
| FMNet | L. Zhang et al., "Pixel-aware deep function-mixture network for spectral super-resolution" | AAAI 2020 | [paper](https://ojs.aaai.org/index.php/AAAI/article/view/6978), [arXiv](https://arxiv.org/abs/1903.10501) |
| HRNet | Y. Zhao et al., "Hierarchical regression network for spectral reconstruction from RGB images" | CVPRW 2020 | [paper](https://arxiv.org/abs/2005.04703), [code](https://github.com/zhaoyuzhi/Hierarchical-Regression-Network-for-Spectral-Reconstruction-from-RGB-Images) |
| HSRnet | J. He et al., "Spectral response function-guided deep optimization-driven network for spectral super-resolution" | IEEE TNNLS 2022 | [paper](https://ieeexplore.ieee.org/document/9357488), [arXiv](https://arxiv.org/abs/2011.09701), [code](https://github.com/JiangHe96/HSRnet) |
| HSACS | J. Li et al., "Deep hybrid 2-D–3-D CNN based on dual second-order attention with camera spectral sensitivity prior for spectral super-resolution" | IEEE TNNLS 2023 | [paper](https://ieeexplore.ieee.org/document/9506982) |
| GDNet | Z. Zhu et al., "Deep amended gradient descent for efficient spectral reconstruction from single RGB images" | IEEE TCI 2021 | [paper](https://ieeexplore.ieee.org/document/9599509), [arXiv](https://arxiv.org/abs/2108.05547), [code](https://github.com/zbzhzhy/GD-Net) |
| MPRNet | S. W. Zamir et al., "Multi-stage progressive image restoration" | CVPR 2021 | [paper](https://arxiv.org/abs/2102.02808), [code](https://github.com/swz30/MPRNet) |
| SSDCN | W. Chen, X. Zheng, X. Lu, "Semi-supervised spectral degradation constrained network for spectral super-resolution" | IEEE GRSL 2022 | [paper](https://ieeexplore.ieee.org/document/9440658), [code](https://github.com/XiangtaoZheng/SSDCN) |
| MSTPP | Y. Cai et al., "MST++: Multi-stage spectral-wise transformer for efficient spectral reconstruction" | CVPRW 2022 | [paper](https://arxiv.org/abs/2204.07908), [code](https://github.com/caiyuanhao1998/MST-plus-plus) |
| HDNet | X. Hu et al., "HDNet: High-resolution dual-domain learning for spectral compressive imaging" | CVPR 2022 | [paper](https://arxiv.org/abs/2203.02149), [code](https://github.com/caiyuanhao1998/MST) |
| DRCRNet | J. Li et al., "DRCR Net: Dense residual channel re-calibration network with non-local purification for spectral super resolution" | CVPRW 2022 | [paper](https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/html/Li_DRCR_Net_Dense_Residual_Channel_Re-Calibration_Network_With_Non-Local_Purification_CVPRW_2022_paper.html), [code](https://github.com/jojolee6513/DRCR-net) |
| DAUNet | S. Du et al., "Degradation aware unfolding network for spectral super-resolution" | IEEE GRSL 2023 | [paper](https://ieeexplore.ieee.org/document/10376181), [code](https://github.com/dusongcheng/DAUNet-master) |
| RepCPSI | C. Wu et al., "RepCPSI: Coordinate-preserving proximity spectral interaction network with reparameterization for lightweight spectral super-resolution" | IEEE TGRS 2023 | [record](https://dblp.org/rec/journals/tgrs/WuLSLD23) |
| HPRN | C. Wu et al., "HPRN: Holistic prior-embedded relation network for spectral super-resolution" | IEEE TNNLS 2023 | [paper](https://arxiv.org/abs/2112.14608), [code](https://github.com/Deep-imagelab/HPRN) |
| MSFN | Y. Wu, R. Dian, S. Li, "Multistage spatial–spectral fusion network for spectral super-resolution" | IEEE TNNLS 2025 | [paper](https://doi.org/10.1109/TNNLS.2024.3460190), [code](https://github.com/Matsuri247/MSFN-for-Spectral-Super-Resolution) |
| GMSR | X. Wang et al., "GMSR: Gradient-guided Mamba for spectral reconstruction from RGB images" | Neural Networks 2025 | [arXiv](https://arxiv.org/abs/2405.07777), [code](https://github.com/wxy11-27/GMSR) |
| SSRMamba | B. Li, X. Wang, H. Xu, "SSRMamba: Efficient visual state space model for spectral super-resolution" | ICASSP 2025 | [record](https://dblp.org/pid/234/2761.html) |
| M3SR | Y. Zhang et al., "M3SR: Multi-scale multi-perceptual Mamba for efficient spectral reconstruction" | AAAI 2026 | [paper](https://doi.org/10.1609/aaai.v40i15.38297), [code](https://github.com/zhangyuzecn/M3SR) |
| RestoreRWKV | Z. Yang et al., "Restore-RWKV: Efficient and effective medical image restoration with RWKV" | arXiv 2024 | [paper](https://arxiv.org/abs/2407.11087), [code](https://github.com/Yaziwel/Restore-RWKV) |


## Practical notes

* **Tiled evaluation:** if a whole validation/test image does not fit in GPU memory,
  `train.py` and `test.py` switch to overlapping 128×128 tiles for that model and
  print a note. The metrics are still computed on the whole image.
* **GPU memory:** 6 GB fits most models at `--batch_size 8 --data.crop_size 64`.
  Batch 16 at crop 128 needs more memory for the larger models.
* **Mixed precision:** float16 autocast is on by default. It is switched off
  automatically on GeForce GTX 16xx cards, where some float16 convolutions
  return NaN; float32 is also faster there. Use `--amp false` to turn it off
  on other GPUs.
* **DataLoader workers:** `threads: 0` is the safe default, especially on
  Windows. With `cache: true`, each worker process keeps its own copy of the
  cached data.

## Credits

* Benchmark framework and the original models: He et al., *Spectral
  super-resolution meets deep learning: achievements and challenges*,
  Information Fusion 2023 ([DL4sSR](https://github.com/JiangHe96/DL4sSR)).
* Every network in `models/` belongs to the authors of the paper named in
  its file. Please cite them when you use a model.
* Harvard RGB rendering: M. Magnusson et al., *Creating RGB images from
  hyperspectral images using a color matching function*, IGARSS 2020
  ([HSI2RGB](https://github.com/JakobSig/HSI2RGB)).
* Datasets: DFC2018 (IEEE GRSS and the University of Houston), ARAD_1K
  (NTIRE 2022), CAVE (Columbia University), Harvard (Chakrabarti & Zickler,
  CVPR 2011).
