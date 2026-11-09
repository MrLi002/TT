"""Run the actual optional ESIM package; no fake fallback simulator."""
from pathlib import Path
import argparse
import json
import numpy as np
from PIL import Image
import torch

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--images', required=True)
    p.add_argument('--timestamps', required=True, help='One timestamp in seconds per image')
    p.add_argument('--output', required=True)
    p.add_argument('--threshold', type=float, default=.2)
    p.add_argument('--refractory-ns', type=int, default=0)
    args = p.parse_args()
    try: import esim_torch
    except ImportError as exc: raise SystemExit('Install rpg_vid2e/esim_torch with its CUDA extension first; see docs/DATA_FORMAT.md') from exc
    if not torch.cuda.is_available(): raise SystemExit('esim_torch requires CUDA')
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    times = np.loadtxt(args.timestamps, ndmin=1, dtype=np.float64)
    if len(times) != len(paths) or np.any(np.diff(times) <= 0): raise ValueError('Invalid timestamps')
    simulator = esim_torch.ESIM(contrast_threshold_neg=args.threshold, contrast_threshold_pos=args.threshold,
                               refractory_period_ns=args.refractory_ns)
    chunks = []
    for path, t in zip(paths, times):
        gray = np.asarray(Image.open(path).convert('L'), np.float32)/255
        events = simulator.forward(torch.from_numpy(np.log(gray+1e-5)).cuda(),
                                    torch.tensor(round(t*1e9), device='cuda', dtype=torch.int64))
        if events is not None:
            chunks.append({k: v.detach().cpu().numpy() for k, v in events.items()})
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    # ESIM CUDA uses signed event polarity; store signed and make units explicit.
    arrays = {k: np.concatenate([v[k] for v in chunks]) if chunks else np.empty(0) for k in ('x','y','t','p')}
    if len(arrays['p']) and not np.isin(arrays['p'], [-1, 1]).all():
        if np.isin(arrays['p'], [0, 1]).all(): arrays['p'] = 2*arrays['p'].astype(np.int32)-1
        else: raise ValueError('Unexpected ESIM polarity output')
    np.savez_compressed(output, **arrays)
    output.with_suffix('.meta.json').write_text(json.dumps({'simulator': 'esim_torch', 'event_time_unit': 'ns',
        'polarity': 'signed', 'threshold_pos': args.threshold, 'threshold_neg': args.threshold,
        'refractory_ns': args.refractory_ns, 'source_images': str(Path(args.images).resolve()),
        'preupsampling': 'caller_supplied', 'events': len(arrays['t'])}, indent=2))
