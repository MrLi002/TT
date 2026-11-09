from pathlib import Path
import copy
import yaml


def merge(base, update):
    out = copy.deepcopy(base)
    for key, value in update.items():
        out[key] = merge(out.get(key, {}), value) if isinstance(value, dict) else value
    return out


def load_config(path, overrides=(), _seen=None, *, bins=None):
    path = Path(path).resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError(f"Cyclic config inheritance: {path}")
    seen.add(path)
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = merge(load_config(path.parent / parent, _seen=seen), cfg)
    for text in overrides:
        key, value = text.split("=", 1)
        keys, dest = key.split("."), cfg
        for part in keys[:-1]:
            dest = dest.setdefault(part, {})
        dest[keys[-1]] = yaml.safe_load(value)
    if bins is not None:
        from tt.data.representations import checked_bins
        cfg.setdefault("tracker", {})["bins"] = checked_bins(bins)
    return cfg


def save_config(cfg, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
