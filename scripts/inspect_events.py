"""Export the actual TimeLens-style full-interval voxel tensor without loading a model."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
from tt.cli import common
from tt.config import load_config
from tt.data.dataset import VfiDataset
from tt.data.representations import voxel_grid, make_bin_times

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    common(p)
    p.add_argument('--manifest', required=True)
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg = load_config(args.config, args.set, bins=args.bins)
    sample = VfiDataset(args.manifest, cfg.get('data', {})).load(args.index)
    bins = cfg['tracker'].get('bins', 128)
    H, W = sample['I0'].shape[-2:]
    times = make_bin_times(sample['t0'], sample['t1'], bins)
    events = sample['events']
    forward = voxel_grid(events, sample['t0'], sample['t1'], bins, H, W,
                         normalize=cfg['tracker'].get('voxel_normalize', False))
    reverse = voxel_grid(events.reverse(sample['t0'], sample['t1']), sample['t0'], sample['t1'], bins, H, W,
                         normalize=cfg['tracker'].get('voxel_normalize', False))
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, voxel=forward.numpy(), reverse_voxel=reverse.numpy(), bin_times=times)
    print(json.dumps({'shape': list(forward.shape), 'bins': bins, 'interval_s': sample['t1']-sample['t0'],
                      'bin_center_spacing_s': float(times[1]-times[0]), 'events': len(events), 'output': str(output)}))
