Put the DFC2018 files here (not included in the repository because of their size):

  DFC2018_48band.mat   key image_data: H x W x 48 hyperspectral cube
  DFC2018_RGB.mat      key RGB: H x W x 3, values 0-1, aligned with the cube

DFC2018 is a single scene, so it has no split lists: train.py cuts it into
patches and splits them by ratio (see configs/datasets/dfc2018.yaml).
