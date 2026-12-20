"""Write the scene-level train/val/test lists for CAVE and Harvard (seeded, reproducible).

CAVE (32 scenes): 22 train / 5 val / 5 test. The 2 scenes that came in the downloaded CAVE/val folder
(balloons, watercolors) are kept in the validation list.
Harvard (50 scenes): 36 train / 7 val / 7 test.
ARAD1K already has lists in ARAD1K/split_txt (train_list.txt = 897 scenes,
valid_list.txt = 50 scenes, also used as test); DFC2018 is one scene split by ratio.

Lists hold paths relative to the dataset folder, one per line.

Usage: python tools/make_splits.py --dataset_root dataset [--seed 2026]
"""
import argparse
import glob
import os
import random


def write(path, items):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(items) + "\n")
    print(f"  {path}: {len(items)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_root", required=True)
    p.add_argument("--seed", type=int, default=2026)
    opt = p.parse_args()

    # ---- CAVE ----
    # all 32 scene folders sit directly in CAVE/ (the downloaded train/val folders were merged)
    cave = os.path.join(opt.dataset_root, "CAVE")
    scenes = sorted(os.path.basename(d) for d in glob.glob(os.path.join(cave, "*_ms")))
    assert len(scenes) == 32, len(scenes)
    given_val = ["balloons_ms", "watercolors_ms"]      # the scenes of the downloaded val folder
    others = [s for s in scenes if s not in given_val]
    random.Random(opt.seed).shuffle(others)
    n_val_extra, n_test = 5 - len(given_val), 5
    val = sorted(given_val + others[:n_val_extra])
    test = sorted(others[n_val_extra:n_val_extra + n_test])
    train = sorted(others[n_val_extra + n_test:])
    print("CAVE")
    for name, items in (("train", train), ("val", val), ("test", test)):
        write(os.path.join(cave, "split_txt", f"{name}_list.txt"), items)

    # ---- Harvard ----
    harv = os.path.join(opt.dataset_root, "HARWARD")
    scenes = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(harv, "*.mat")))
    assert len(scenes) == 50, len(scenes)
    random.Random(opt.seed).shuffle(scenes)
    print("Harvard")
    write(os.path.join(harv, "split_txt", "val_list.txt"), sorted(scenes[:7]))
    write(os.path.join(harv, "split_txt", "test_list.txt"), sorted(scenes[7:14]))
    write(os.path.join(harv, "split_txt", "train_list.txt"), sorted(scenes[14:]))


if __name__ == "__main__":
    main()

