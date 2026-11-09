from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
from .events import load_events, concat_events


def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), np.float32)/255.


def tensor_rgb(array):
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))[None]


class VfiDataset:
    """Manifest-driven raw event dataset. No pseudo-event reconstruction from voxel grids."""
    def __init__(self, manifest, cfg):
        self.path = Path(manifest).resolve()
        self.rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        if not self.rows: raise ValueError("Empty VFI manifest")
        self.cfg = cfg

    def __len__(self): return len(self.rows)

    def resolve(self, path):
        path = Path(path)
        return path if path.is_absolute() else self.path.parent/path

    def choose_targets(self, row, rng):
        internal = [{**v, "interior": True} for v in row["targets"]]
        if not internal: raise ValueError("Training needs at least one real intermediate frame")
        g = self.cfg.get("target_pair_gap_frames", 2)
        all_frames = [{"path": row["image0"], "time": row["t0"], "frame_index": 0, "interior": False},
                      *internal, {"path": row["image1"], "time": row["t1"],
                                  "frame_index": row.get("gap_frames", len(internal)+1), "interior": False}]
        for i, v in enumerate(all_frames): v.setdefault("frame_index", i)
        pairs = [(a, b) for i, a in enumerate(all_frames) for b in all_frames[i+1:]
                 if a["interior"] or b["interior"]]
        both = [(a, b) for a, b in pairs if a["interior"] and b["interior"]]
        exact = [(a, b) for a, b in both if b["frame_index"]-a["frame_index"] == g]
        if not exact:
            exact = [(a, b) for a, b in pairs if b["frame_index"]-a["frame_index"] == g]
        if not exact:
            error = min(abs(b["frame_index"]-a["frame_index"]-g) for a, b in pairs)
            exact = [(a, b) for a, b in pairs if abs(b["frame_index"]-a["frame_index"]-g) == error]
        return list(exact[int(rng.integers(len(exact)))])

    def load(self, index, rng=None, training=False):
        row = self.rows[index]
        rng = np.random.default_rng(0) if rng is None else rng
        chosen = self.choose_targets(row, rng) if training else row["targets"]
        images = [read_rgb(self.resolve(row[k])) for k in ("image0", "image1")]
        targets = [read_rgb(self.resolve(v["path"])) for v in chosen]
        H, W = images[0].shape[:2]
        if any(im.shape != images[0].shape for im in images[1:]+targets):
            raise ValueError(f"Image sizes differ in {row.get('id', index)}")
        t0, t1 = float(row["t0"]), float(row["t1"])
        opts = {**self.cfg.get("events", {}), **row.get("event_options", {})}
        files = row["events"] if isinstance(row["events"], list) else [row["events"]]
        streams = []
        for i, path in enumerate(files):
            offset = opts.get("time_offset_s", 0.)
            if opts.get("timestamp_mode", "absolute") == "relative_per_interval": offset += row["event_interval_starts"][i]
            ev = load_events(self.resolve(path), time_start=t0-offset, time_end=t1-offset,
                             **{k: opts[k] for k in ("polarity", "time_unit", "coordinate_scale", "keys") if k in opts})
            ev.t = ev.t+offset
            streams.append(ev)
        events = concat_events(streams)
        events = events.slice(t0, np.nextafter(t1, np.inf))
        if len(events):
            valid = (events.x >= 0) & (events.x < W) & (events.y >= 0) & (events.y < H)
            if valid.mean() < .9:
                raise ValueError("More than 10% event coordinates outside image; check coordinate_scale/alignment")
        # Subtract absolute start in float64 before producing model tensors.
        events.t = events.t-t0
        times = [float(v["time"])-t0 for v in chosen]
        top = left = 0
        h, w = H, W
        flip_x = flip_y = False
        if training:
            crop = self.cfg.get("crop_hw", [256, 256])
            h, w = min(H, crop[0]), min(W, crop[1])
            top, left = int(rng.integers(H-h+1)), int(rng.integers(W-w+1))
            flip_x = bool(rng.random() < self.cfg.get("hflip_probability", .5))
            flip_y = bool(rng.random() < self.cfg.get("vflip_probability", 0.))
        def transform(im):
            im = im[top:top+h, left:left+w]
            if flip_x: im = im[:, ::-1]
            if flip_y: im = im[::-1]
            return tensor_rgb(im)
        events = events.crop(top, left, h, w, flip_x, flip_y)
        return {"I0": transform(images[0]), "I1": transform(images[1]), "targets": [transform(im) for im in targets],
                "times": times, "events": events, "t0": 0., "t1": t1-t0, "id": row.get("id", str(index)),
                "sequence": row.get("sequence", "unknown"), "target_frame_indices": [v.get("frame_index") for v in chosen]}


class StatefulOrder:
    """Resumable shuffle and augmentation RNG; synchronous loads avoid worker-prefetch drift."""
    def __init__(self, length, seed=0):
        self.length = length
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(length)
        self.position = 0
        self.epoch = 0

    def next(self):
        if self.position == self.length:
            self.order = self.rng.permutation(self.length)
            self.position, self.epoch = 0, self.epoch+1
        value = int(self.order[self.position])
        self.position += 1
        return value

    def state_dict(self):
        return {"length": self.length, "rng": self.rng.bit_generator.state, "order": self.order,
                "position": self.position, "epoch": self.epoch}

    def load_state_dict(self, state):
        if self.length != state["length"]: raise ValueError("Dataset length changed on resume")
        self.rng.bit_generator.state = state["rng"]
        self.order, self.position, self.epoch = state["order"], state["position"], state["epoch"]
