from argparse import Namespace
import torch
from torch import nn
from tt.checkpoint import load_weights
from tt.geometry import pad_to_multiple


class FlowTeacher(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from tt.vendor.raft.raft import RAFT
        self.cfg = cfg
        self.model = RAFT(Namespace(small=False, mixed_precision=False, alternate_corr=False, dropout=0))
        self.weight_report = load_weights(self.model, cfg.get("checkpoint"), cfg.get("allow_random_init", False))
        self.model.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, a, b):
        # RAFT uses [0,255], unlike DOT. Clamp policy is explicit and matches image display/metrics.
        a, (H, W) = pad_to_multiple(a.clamp(0, 1)*255, multiple=8, minimum=128)
        b, _ = pad_to_multiple(b.clamp(0, 1)*255, multiple=8, minimum=128)
        _, flow = self.model(a, b, iters=self.cfg.get("iterations", 12), test_mode=True)
        return flow[..., :H, :W]
