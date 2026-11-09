import torch
from torch import nn
import torch.nn.functional as F
from tt.checkpoint import load_weights
from .native_tracker import NativeTracker


class Tracker(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.backend = cfg.get("backend", "etap")
        if self.backend == "etap":
            state = torch.get_rng_state()
            from tt.vendor.etap.model import Etap
            torch.set_rng_state(state)  # Undo upstream import-time manual_seed(0).
            self.model = Etap(num_in_channels=cfg.get("channels", 10), stride=4,
                              window_len=cfg.get("window_len", 8), num_virtual_tracks=64)
        elif self.backend == "native":
            self.model = NativeTracker(cfg)
        else: raise ValueError(f"Unknown tracker backend: {self.backend}")
        self.weight_report = load_weights(self.model, cfg.get("checkpoint"), cfg.get("allow_random_init", False))
        self.frozen = cfg.get("freeze", True)
        if self.frozen:
            self.model.requires_grad_(False)
            self.model.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen: self.model.eval()
        return self

    def _forward(self, video, queries, image, training):
        B, T, C, H, W = video.shape
        if queries.shape[1] == 0:
            return {"coords_predicted": video.new_zeros(B, T, 0, 2),
                    "vis_predicted": video.new_zeros(B, T, 0), "windows": []}
        if H % 4 or W % 4 or min(H, W) < 64:
            raise ValueError("Tracker input must be padded to multiple of 4, at least 64 px")
        if self.backend == "native": return self.model(video, queries, image, is_train=training)
        S = self.cfg.get("window_len", 8)
        padded = video
        if T < S: padded = torch.cat((video, video[:, -1:].expand(-1, S-T, -1, -1, -1)), 1)
        raw = self.model(padded, queries, iters=self.cfg.get("iterations", 6), is_train=training)
        coords = raw["coords_predicted"][:, :T]
        vis = raw["vis_predicted"][:, :T]
        windows = []
        if training:
            cp, vp, _ = raw["train_data"]
            for j, (preds, visible) in enumerate(zip(cp, vp)):
                start = j*(S//2)
                length = max(0, min(T-start, preds[0].shape[1]))
                if not length: continue
                mask = video.new_ones(B, length, queries.shape[1])
                if start > 0: mask[:, :S//2] = 0
                windows.append({"start": start, "coords": [p[:, :length] for p in preds],
                                "visibility": [visible[:, :length]], "update_mask": mask})
        coords = coords.clone()
        for b in range(B):
            coords[b, queries[b, :, 0].long(), torch.arange(queries.shape[1], device=queries.device)] = queries[b, :, 1:]
        return {"coords_predicted": coords, "vis_predicted": vis, "windows": windows}

    def forward(self, video, queries, image, training=False):
        if self.frozen:
            with torch.no_grad(): return self._forward(video, queries, image, False)
        return self._forward(video, queries, image, training)
