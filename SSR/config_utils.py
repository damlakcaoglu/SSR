"""Config handling shared by train.py and test.py.

configs/train.yaml holds the training defaults; configs/datasets/<name>.yaml
describes each dataset. Any key of train.yaml can be overridden on the command
line (--key value), and any dataset key with --data.<key> value
(e.g. --data.crop_size 64 --data.splits.train split_txt/train_list_900.txt).
"""
import argparse
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))


def load_yaml(path):
    with open(path, encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


def _parse_value(text):
    # reuse YAML typing for command-line values: true -> bool, null -> None, [64, 64] -> list
    return _numeric(yaml.safe_load(text))


def _numeric(v):
    # YAML 1.1 reads "4e-4" (no dot) as a string; turn number-like strings into numbers
    if isinstance(v, str):
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
    return v


def _set_nested(d, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def resolve_dataset_cfg(name_or_path):
    path = name_or_path
    if not (path.endswith(".yaml") or path.endswith(".yml")):
        path = os.path.join(HERE, "configs", "datasets", f"{name_or_path.lower()}.yaml")
    elif not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(HERE, path)
    cfg = load_yaml(path)
    cfg["_file"] = path
    return cfg


def finalize_dataset_cfg(cfg):
    if not os.path.isabs(cfg["root"]):
        cfg["root"] = os.path.normpath(os.path.join(HERE, cfg["root"]))
    return cfg


def parse_config(description, default_config="configs/train.yaml", extra_args=None):
    """Returns (opt: Namespace with training keys, data_cfg: dict)."""
    p = argparse.ArgumentParser(description=description, allow_abbrev=False)
    p.add_argument("--config", default=default_config, help="training yaml (default configs/train.yaml)")
    for name, kwargs in (extra_args or []):
        p.add_argument(name, **kwargs)
    known, rest = p.parse_known_args()

    cfg_path = known.config if os.path.isabs(known.config) or os.path.exists(known.config) \
        else os.path.join(HERE, known.config)
    cfg = {k: _numeric(v) for k, v in load_yaml(cfg_path).items()}
    data_over = {}
    i = 0
    while i < len(rest):
        tok = rest[i]
        if not tok.startswith("--"):
            raise SystemExit(f"unexpected argument {tok}")
        key, val = tok[2:], None
        if "=" in key:
            key, val = key.split("=", 1)
        else:
            if i + 1 >= len(rest) or rest[i + 1].startswith("--"):
                raise SystemExit(f"missing value for --{key}")
            val = rest[i + 1]
            i += 1
        i += 1
        if key.startswith("data."):
            _set_nested(data_over, key[5:], _parse_value(val))
        else:
            if key not in cfg:
                raise SystemExit(f"unknown option --{key}; known: {', '.join(sorted(cfg))} (or --data.<key>)")
            cfg[key] = _parse_value(val)
    for k, v in vars(known).items():
        cfg[k] = v

    data_cfg = resolve_dataset_cfg(str(cfg["dataset"]))
    for k, v in data_over.items():
        if isinstance(v, dict) and isinstance(data_cfg.get(k), dict):
            data_cfg[k].update(v)
        else:
            data_cfg[k] = v
    return argparse.Namespace(**cfg), finalize_dataset_cfg(data_cfg)
