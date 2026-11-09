import os
import random
from pathlib import Path
import numpy as np
import torch


def load_weights(module, path, allow_random=False):
    if not path:
        if allow_random: return {"random_init": True}
        raise FileNotFoundError("Pretrained weights are required; set checkpoint or explicitly allow_random_init for diagnostics")
    data = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("model", "state_dict"):
        if isinstance(data, dict) and key in data and isinstance(data[key], dict): data = data[key]
    data = {k.removeprefix("module."): v for k, v in data.items()}
    module.load_state_dict(data, strict=True)
    return {"checkpoint": str(Path(path).resolve()), "strict": True}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, optimizer, scheduler, step, cfg, sampler_state, scaler=None):
    # Full resume files contain Python/NumPy RNG data. Only load trusted local resume files.
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scheduler": scheduler.state_dict(), "step": step, "config": cfg,
               "sampler": sampler_state, "python_rng": random.getstate(),
               "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
               "scaler": scaler.state_dict() if scaler else None}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def resume_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None):
    data = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(data["model"], strict=True)
    if optimizer is not None: optimizer.load_state_dict(data["optimizer"])
    if scheduler is not None: scheduler.load_state_dict(data["scheduler"])
    if scaler is not None and data.get("scaler"): scaler.load_state_dict(data["scaler"])
    random.setstate(data["python_rng"])
    np.random.set_state(data["numpy_rng"])
    torch.set_rng_state(data["torch_rng"])
    if torch.cuda.is_available() and data.get("cuda_rng") is not None: torch.cuda.set_rng_state_all(data["cuda_rng"])
    return data
