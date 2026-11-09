import torch
import torch.nn.functional as F


def pixel_grid(batch, height, width, device=None, dtype=torch.float32):
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=dtype),
                          torch.arange(width, device=device, dtype=dtype), indexing="ij")
    return torch.stack((x, y), 0)[None].expand(batch, -1, -1, -1)


def sample_at(image, xy, padding_mode="zeros"):
    """image [B,C,H,W], xy [B,2,h,w] in image pixel coordinates."""
    H, W = image.shape[-2:]
    if min(H, W) < 2:
        raise ValueError("align_corners pixel sampling needs H,W >= 2")
    finite = torch.isfinite(xy).all(1, keepdim=True)
    xy = torch.nan_to_num(xy, nan=-1e6, posinf=1e6, neginf=-1e6)
    grid = torch.stack((2 * xy[:, 0] / (W - 1) - 1,
                        2 * xy[:, 1] / (H - 1) - 1), -1)
    valid = finite & (xy[:, :1] >= 0) & (xy[:, :1] <= W-1) & (xy[:, 1:] >= 0) & (xy[:, 1:] <= H-1)
    values = F.grid_sample(image, grid.to(image.dtype), mode="bilinear",
                           padding_mode=padding_mode, align_corners=True)
    return values, valid.to(values.dtype)


def backward_warp(image_b, flow_ab):
    B, _, H, W = flow_ab.shape
    return sample_at(image_b, pixel_grid(B, H, W, flow_ab.device, flow_ab.dtype) + flow_ab)


def resize_flow(flow, size, mode="bilinear"):
    H, W = flow.shape[-2:]
    h, w = size
    kwargs = {"align_corners": True} if mode in ("bilinear", "bicubic") else {}
    resized = F.interpolate(flow, size=(h, w), mode=mode, **kwargs)
    return resized * flow.new_tensor([w / W, h / H])[None, :, None, None]


def pad_to_multiple(x, multiple=4, minimum=64):
    H, W = x.shape[-2:]
    h = max(minimum, ((H + multiple - 1) // multiple) * multiple)
    w = max(minimum, ((W + multiple - 1) // multiple) * multiple)
    return F.pad(x, (0, w-W, 0, h-H), mode="replicate"), (H, W)
