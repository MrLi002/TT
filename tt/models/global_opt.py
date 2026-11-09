from pathlib import Path
from types import SimpleNamespace
import json
import torch
from torch import nn
import torch.nn.functional as F
from tt.vendor.dot.raft import RAFT
from tt.geometry.warp import pad_to_multiple, sample_at, pixel_grid
from tt.checkpoint import load_weights
from .correlation import make_correlation


class FlowRefiner(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        default = Path(__file__).resolve().parents[1]/"vendor/dot/configs/raft_patch_4_alpha.json"
        architecture = json.loads(default.read_text())
        if cfg.get("config"): architecture.update(json.loads(Path(cfg["config"]).read_text()))
        architecture.update({k: cfg[k] for k in ("patch_size", "refine_alpha", "num_iter") if k in cfg})
        if not architecture["refine_alpha"]:
            raise ValueError("This baseline uses DOT's alpha refinement architecture")
        self.net = RAFT(SimpleNamespace(**architecture))
        self.weight_report = load_weights(self.net, cfg.get("checkpoint"), cfg.get("allow_random_init", False))
        self.stride = self.net.patch_size

    def forward(self, src, tgt, coarse_flow, alpha, target_valid=None):
        src, (H, W) = pad_to_multiple(src, self.stride)
        tgt, _ = pad_to_multiple(tgt, self.stride)
        Hp, Wp = src.shape[-2:]
        pad = (0, Wp-W, 0, Hp-H)
        flow = F.pad(coarse_flow, pad, mode="replicate")
        alpha = F.pad(alpha, pad, mode="replicate")
        if target_valid is not None:
            target_valid = F.pad(target_valid, pad, mode="constant", value=0)
        fmap1, cmap = self.net.initialize_feats(None, src)
        fmap2, _ = self.net.initialize_feats(None, tgt)
        # Suppress invalid target evidence BEFORE correlation. Lowering alpha alone is insufficient.
        if target_valid is not None:
            valid_features = F.interpolate(target_valid.detach(), fmap2.shape[-2:], mode="area")
            fmap2 = fmap2 * valid_features
        size = fmap1.shape[-2:]
        coarse = F.interpolate(flow, size=size, mode=self.cfg.get("flow_downsample", "area"))
        coarse = coarse * flow.new_tensor([size[1]/Wp, size[0]/Hp])[None, :, None, None]
        alpha_small = F.interpolate(alpha, size=size, mode="area")[:, 0].clamp(.01, .99)
        origin, points = self.net.initialize_flow(fmap1, coarse.permute(0, 2, 3, 1))
        logits = self.net.initialize_alpha(fmap1, alpha_small)
        corr = make_correlation(fmap1, fmap2, self.cfg)
        hidden, context = cmap.split([128, 128], 1)
        hidden, context = hidden.tanh(), context.relu()
        outputs = []
        for _ in range(self.net.num_iter):
            points, logits = points.detach(), logits.detach()
            lookup = corr(points)
            hidden, upmask, delta, alpha_mask, delta_alpha = self.net.update_block(hidden, context, lookup, points-origin, logits)
            if target_valid is not None:
                gate, _ = sample_at(valid_features, points)
                delta = delta*gate.detach()
            points = points + delta
            logits = logits + delta_alpha
            final_flow = self.net.upsample_flow(points-origin, upmask)[..., :H, :W]
            final_alpha = self.net.upsample_alpha(logits, alpha_mask).sigmoid()[..., :H, :W]
            if target_valid is not None:
                grid = pixel_grid(src.shape[0], H, W, src.device, final_flow.dtype)
                before, _ = sample_at(target_valid[..., :H, :W], grid+coarse_flow)
                after, _ = sample_at(target_valid[..., :H, :W], grid+final_flow)
                gate = ((before > .99) & (after > .99)).to(final_flow.dtype).detach()
                final_flow = coarse_flow + gate*(final_flow-coarse_flow)
                final_alpha = torch.where(gate > 0, final_alpha, alpha[..., :H, :W])
            outputs.append((final_flow, final_alpha))
        return outputs[-1][0], outputs[-1][1], outputs
