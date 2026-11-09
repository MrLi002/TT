from pathlib import Path
import cv2
import numpy as np
import torch


def load_flow_gt(path):
    path = Path(path)
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        flow = np.asarray(data['flow'], np.float32)
        if flow.shape[0] != 2: flow = np.moveaxis(flow, -1, 0)
        if flow.shape[0] != 2: raise ValueError("GT flow must be CHW/HWC, two channels")
        valid = np.asarray(data.get('valid', np.isfinite(flow).all(0)), np.float32).reshape(1, *flow.shape[1:])
        vis = np.asarray(data['visibility'], np.float32).reshape(1, *flow.shape[1:]) if 'visibility' in data else None
        coarse = np.asarray(data['coarse_flow'], np.float32) if 'coarse_flow' in data else None
        if coarse is not None and coarse.shape[0] != 2: coarse = np.moveaxis(coarse, -1, 0)
    elif path.suffix == '.png':
        # DSEC uint16 RGB convention: u,v,valid; cv2 reads BGR.
        encoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if encoded is None or encoded.dtype != np.uint16 or encoded.ndim != 3:
            raise ValueError("DSEC GT must be uint16 three-channel PNG")
        rgb = encoded[..., ::-1].astype(np.float32)
        flow = np.moveaxis((rgb[..., :2]-32768)/128, -1, 0)
        valid = (rgb[..., 2] == 1).astype(np.float32)[None]
        vis = coarse = None
    else: raise ValueError("Expected NPZ or DSEC PNG flow labels")
    valid = valid*np.isfinite(flow).all(0, keepdims=True)
    return {'flow': torch.from_numpy(np.nan_to_num(flow))[None],
            'valid': torch.from_numpy(valid)[None],
            'visibility': torch.from_numpy(vis)[None] if vis is not None else None,
            'coarse': torch.from_numpy(coarse)[None] if coarse is not None else None}
