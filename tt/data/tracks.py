from pathlib import Path
import json
import numpy as np
import torch
from .events import EventStream
from .representations import build_representation, make_bin_times
from .dataset import tensor_rgb


class TrackDataset:
    """GT annotation times remain independent from fixed-bin input voxel times."""
    def __init__(self, manifest, tracker_cfg):
        self.manifest = Path(manifest).resolve()
        self.rows = [json.loads(v) for v in self.manifest.read_text().splitlines() if v.strip()]
        self.cfg = tracker_cfg

    def __len__(self): return len(self.rows)

    def load(self, i, device):
        path = Path(self.rows[i]["file"])
        if not path.is_absolute(): path = self.manifest.parent/path
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        image = data["image0"].astype(np.float32)
        if image.ndim != 3 or image.shape[-1] != 3: raise ValueError("Track image0 must be HWC RGB [0,1]")
        H, W = image.shape[:2]
        if H % 4 or W % 4 or min(H, W) < 64: raise ValueError("Track clips must be multiples of four, >=64")
        events = EventStream(*(np.array(data[k], copy=True) for k in ("x", "y", "t", "p")))
        if not np.isin(events.p, [-1, 1]).all() or np.any(np.diff(events.t) < 0):
            raise ValueError("Track NPZ must contain sorted events and signed polarity")
        gt_times = data["node_times"].astype(np.float64)
        if len(gt_times) < 2 or np.any(np.diff(gt_times) <= 0): raise ValueError("Invalid annotation time axis")
        times = make_bin_times(float(gt_times[0]), float(gt_times[-1]), self.cfg.get("bins", 128))
        video, _ = build_representation(events, times, H, W, self.cfg)
        gt = torch.from_numpy(data["tracks"].astype(np.float32))[None].to(device)
        if gt.shape[1] != len(gt_times): raise ValueError("GT tracks/time lengths differ")
        valid = torch.from_numpy(data.get("valid", np.isfinite(data["tracks"]).all(-1)).astype(np.float32))[None].to(device)
        gt = torch.nan_to_num(gt)
        query_array = data["queries"].astype(np.float32).copy()
        original_indices = query_array[:, 0].astype(int)
        if np.any(original_indices < 0) or np.any(original_indices >= len(gt_times)):
            raise ValueError("Query time index outside GT annotations")
        query_times = gt_times[original_indices]
        query_index = (query_times-times[0])/(times[-1]-times[0])*(len(times)-1)
        if not np.allclose(query_index, np.rint(query_index), rtol=0, atol=1e-5):
            raise ValueError("A noninitial query does not align with a voxel center; use first-frame queries or choose bins with aligned query times")
        query_array[:, 0] = np.rint(query_index)
        queries = torch.from_numpy(query_array)[None].to(device)
        after = torch.tensor(gt_times[None, :, None] >= query_times[None, None, :], device=device)
        valid = valid*after
        vis = vis_valid = None
        if "visibility" in data:
            raw = torch.from_numpy(data["visibility"].astype(np.float32))[None].to(device)
            vis_valid = (raw >= 0).float()*after
            vis = raw.clamp(0, 1)
        return {"video": video.to(device), "image": tensor_rgb(image).to(device), "queries": queries,
                "gt": gt, "valid": valid, "vis": vis, "vis_valid": vis_valid, "hw": (H, W),
                "prediction_times": times, "gt_times": gt_times, "query_times": query_times}
