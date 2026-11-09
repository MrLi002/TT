"""DOT-compatible local lookup without allocating the N x N correlation matrix."""
import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tt.vendor.dot.raft_utils.corr import CorrBlock


class LocalTorchCorr:
    def __init__(self, fmap1, fmap2, num_levels=4, radius=4, chunk=256, checkpoint_chunks=True):
        self.source, self.targets = fmap1, [fmap2]
        self.radius, self.chunk = radius, chunk
        self.checkpoint_chunks = checkpoint_chunks
        for _ in range(1, num_levels):
            self.targets.append(F.avg_pool2d(self.targets[-1], 2, 2))

    @staticmethod
    def lookup(source, target, centers, delta):
        B, C, Q = source.shape
        H, W = target.shape[-2:]
        xy = centers[:, :, None, :] + delta[None, None]
        grid = torch.stack((2*xy[..., 0]/(W-1)-1, 2*xy[..., 1]/(H-1)-1), -1)
        values = F.grid_sample(target, grid, align_corners=True, padding_mode="zeros")
        return (values * source[..., None]).sum(1) / math.sqrt(C)

    def __call__(self, coords):
        B, C, H, W = self.source.shape
        src = self.source.reshape(B, C, H*W)
        centers = coords.permute(0, 2, 3, 1).reshape(B, H*W, 2)
        r = self.radius
        axis = torch.arange(-r, r+1, device=coords.device, dtype=coords.dtype)
        # Match DOT's channel ordering exactly (including its meshgrid coordinate order).
        delta = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
        levels = []
        for level, target in enumerate(self.targets):
            chunks = []
            for k in range(0, H*W, self.chunk):
                args = (src[:, :, k:k+self.chunk], target, centers[:, k:k+self.chunk]/2**level, delta)
                if self.checkpoint_chunks and torch.is_grad_enabled() and (src.requires_grad or target.requires_grad):
                    values = checkpoint(self.lookup, *args, use_reentrant=False)
                else:
                    values = self.lookup(*args)
                chunks.append(values)
            levels.append(torch.cat(chunks, 1))
        return torch.cat(levels, -1).reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous().float()


def make_correlation(fmap1, fmap2, cfg):
    kind = cfg.get("corr_impl", "all_pairs")
    if kind == "all_pairs":
        n = fmap1.shape[-2]*fmap1.shape[-1]
        budget = cfg.get("max_all_pairs_mb", 2048)
        estimate = fmap1.shape[0]*n*n*4*1.328125/1e6
        if estimate > budget:
            raise RuntimeError(f"Correlation alone needs about {estimate:.0f} MB; set refiner.corr_impl=local_torch")
        return CorrBlock(fmap1, fmap2)
    if kind == "local_torch":
        return LocalTorchCorr(fmap1, fmap2, chunk=cfg.get("corr_chunk", 256),
                              checkpoint_chunks=cfg.get("corr_checkpoint", True))
    if kind == "alternate":
        try:
            import alt_cuda_corr  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("alt_cuda_corr is not built. Use local_torch (no extension) or build RAFT's extension") from exc
        from tt.vendor.raft.corr import AlternateCorrBlock
        return AlternateCorrBlock(fmap1, fmap2)
    raise ValueError(f"Unknown correlation implementation: {kind}")
