"""Trainable event tracker inspired by the guide, NOT official TimeTracker.
Adjacent multiscale local patch all-pairs -> temporal/spatial Transformer.
The architecture is new and cannot load ETAP/CoTracker weights directly.
"""
import torch
from torch import nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, channels, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels, dim//2, 5, 2, 2), nn.GroupNorm(4, dim//2), nn.GELU(),
                                 nn.Conv2d(dim//2, dim, 3, 2, 1), nn.GroupNorm(4, dim), nn.GELU(),
                                 nn.Conv2d(dim, dim, 3, 1, 1))
    def forward(self, x): return self.net(x)


def patch_sample(fmap, coords, radius):
    # fmap [B,S,C,h,w], coords [B,S,K,2], feature-pixel coordinates.
    B, S, C, H, W = fmap.shape
    axis = torch.arange(-radius, radius+1, device=fmap.device, dtype=fmap.dtype)
    dy, dx = torch.meshgrid(axis, axis, indexing="ij")
    delta = torch.stack((dx, dy), -1).reshape(-1, 2)
    xy = coords[..., None, :] + delta
    grid = torch.stack((2*xy[..., 0]/max(W-1, 1)-1, 2*xy[..., 1]/max(H-1, 1)-1), -1)
    values = F.grid_sample(fmap.reshape(B*S, C, H, W), grid.reshape(B*S, coords.shape[2], -1, 2),
                           align_corners=True, padding_mode="border")
    return values.reshape(B, S, C, coords.shape[2], -1).permute(0, 1, 3, 4, 2)


class SpaceTimeBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.time = nn.TransformerEncoderLayer(dim, heads, dim*3, dropout=0., batch_first=True, norm_first=True)
        self.space = nn.TransformerEncoderLayer(dim, heads, dim*3, dropout=0., batch_first=True, norm_first=True)
    def forward(self, x):
        B, S, K, D = x.shape
        x = self.time(x.permute(0, 2, 1, 3).reshape(B*K, S, D)).reshape(B, K, S, D).permute(0, 2, 1, 3)
        return self.space(x.reshape(B*S, K, D)).reshape(B, S, K, D)


class NativeTracker(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg.get("feature_dim", 64)
        d = cfg.get("hidden_dim", 192)
        self.radius = cfg.get("patch_radius", 1)
        corr_dim = cfg.get("corr_dim", 32)
        self.event_encoder = Encoder(cfg.get("channels", 5), c)
        self.image_encoder = Encoder(3, c)
        patch_area = (2*self.radius+1)**2
        self.corr_encoder = nn.ModuleList([nn.Sequential(nn.Linear(patch_area**2, corr_dim), nn.GELU()) for _ in range(4)])
        self.project = nn.Linear(c*2+corr_dim*4+2+32+1, d)
        self.blocks = nn.ModuleList([SpaceTimeBlock(d, cfg.get("heads", 4)) for _ in range(cfg.get("depth", 4))])
        self.head = nn.Linear(d, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def window(self, pyramid, image_features, coords, vis, queries, start, update_mask):
        B, S, K, _ = coords.shape
        records, vis_records = [], []
        for _ in range(self.cfg.get("iterations", 5)):
            coords = coords.detach()
            corr_features = []
            content = None
            for level, fmap in enumerate(pyramid):
                patch = patch_sample(fmap, coords/(4*2**level), self.radius)
                if level == 0: content = patch[..., patch.shape[-2]//2, :]
                adjacent = torch.cat((patch[:, 1:], patch[:, -1:]), 1)
                corr = torch.einsum("bskpc,bskqc->bskpq", patch, adjacent) / patch.shape[-1]**.5
                corr_features.append(self.corr_encoder[level](corr.flatten(-2)))
            image_content = patch_sample(image_features[:, None], queries[:, None, :, 1:]/4, 0)[:, 0, :, 0]
            image_content = image_content[:, None].expand(-1, S, -1, -1)
            delta = torch.cat((coords[:, 1:]-coords[:, :-1], torch.zeros_like(coords[:, :1])), 1)
            relative = coords-queries[:, None, :, 1:]
            freq = (2.**torch.arange(8, device=coords.device, dtype=coords.dtype))/32
            emb = relative[..., None]*freq
            emb = torch.cat((emb.sin(), emb.cos()), -1).flatten(-2)
            token = self.project(torch.cat((content, image_content, *corr_features, delta, emb, vis[..., None]), -1))
            # Explicit temporal position, independent of sampled physical dt (fixed-window baseline).
            position = torch.arange(S, device=coords.device, dtype=coords.dtype)[None, :, None, None]/max(S-1, 1)
            token = token + position
            for block in self.blocks: token = block(token)
            update = self.head(token)
            coords = coords + update[..., :2]*update_mask[..., None]
            vis = vis + update[..., 2]*update_mask
            # All queried anchor nodes are exact by construction.
            idx = queries[..., 0].long()-start
            for b in range(B):
                selected = (idx[b] >= 0) & (idx[b] < S)
                qi = torch.arange(K, device=coords.device)[selected]
                fixed = coords.clone()
                fixed[b, idx[b, selected], qi] = queries[b, selected, 1:]
                coords = fixed
            records.append(coords)
            vis_records.append(vis.sigmoid())
        return coords, vis, records, vis_records

    def forward(self, video, queries, images, is_train=False):
        B, T, C, H, W = video.shape
        K = queries.shape[1]
        feats = self.event_encoder(video.reshape(B*T, C, H, W))
        h, w = feats.shape[-2:]
        feats = feats.reshape(B, T, -1, h, w)
        levels = [feats]
        for _ in range(3):
            prev = levels[-1]
            levels.append(F.avg_pool2d(prev.flatten(0, 1), 2, 2).reshape(B, T, prev.shape[2], prev.shape[-2]//2, prev.shape[-1]//2))
        image_features = self.image_encoder(images)
        L = self.cfg.get("window_len", 10)
        step = max(1, L//2)
        coords_all = queries[:, None, :, 1:].expand(-1, T, -1, -1).clone()
        vis_all = video.new_zeros(B, T, K)
        windows = []
        starts = [0] if T <= L else list(range(0, T-L+1, step))
        if starts[-1]+L < T: starts.append(starts[-1]+step)
        for start in starts:
            end = min(T, start+L)
            coords = coords_all[:, start:end].clone()
            vis = vis_all[:, start:end].clone()
            mask = video.new_ones(B, end-start, K)
            if start > 0:
                known = max(0, min(L-step, end-start))
                coords[:, :known] = coords_all[:, start:start+known].detach()
                coords[:, known:] = coords[:, known-1:known].detach() if known else coords[:, known:]
                mask[:, :known] = 0
            after_query = (torch.arange(start, end, device=video.device)[None, :, None] >= queries[:, None, :, 0]).to(video.dtype)
            coords, vis, preds, vs = self.window([v[:, start:end] for v in levels], image_features,
                                                coords, vis, queries, start, mask*after_query)
            # Detach cross-window recurrence, retain per-window predictions for supervision.
            next_coords, next_vis = coords_all.clone(), vis_all.clone()
            next_coords[:, start:end], next_vis[:, start:end] = coords, vis
            coords_all, vis_all = next_coords, next_vis
            windows.append({"start": start, "coords": preds, "visibility": vs, "update_mask": mask*after_query})
        return {"coords_predicted": coords_all, "vis_predicted": vis_all.sigmoid(), "windows": windows}
