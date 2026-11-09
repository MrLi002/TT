from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch


def save_rgb(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = image[0].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    Image.fromarray(np.rint(array*255).astype(np.uint8)).save(path)


def save_diagnostics(output, state, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for key in ("pred", "fused", "coarse_fused", "proxy0", "proxy1"):
        if key in output: save_rgb(output[key], directory/f"{key}.png")
    arrays = {k: v.detach().float().cpu().numpy() for k, v in output.items() if isinstance(v, torch.Tensor)}
    for i, branch in enumerate(state.branches):
        arrays[f"tracks{i}"] = branch["tracks"].detach().cpu().numpy()
        arrays[f"queries{i}"] = branch["regions"].queries.detach().cpu().numpy()
        arrays[f"labels{i}"] = branch["regions"].labels.detach().cpu().numpy()
    arrays["node_times"] = state.times
    np.savez_compressed(directory/"diagnostics.npz", **arrays)
    (directory/"stats.json").write_text(json.dumps({"time": output["time"], **state.stats}, ensure_ascii=False, indent=2))
