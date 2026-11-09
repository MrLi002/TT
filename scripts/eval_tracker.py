from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import torch
from tt.cli import common
from tt.config import load_config
from tt.models.tracker import Tracker
from tt.data.tracks import TrackDataset
from tt.metrics import tap_metrics
from tt.data.representations import interpolate_sequence

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Tracking evaluation on canonical annotated NPZ clips')
    common(p)
    p.add_argument('--manifest', required=True)
    p.add_argument('--weights')
    p.add_argument('--visibility-threshold', type=float, default=.8)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config, args.set, bins=args.bins)
    tracker_cfg = {**cfg['tracker'], 'freeze': True}
    if args.weights: tracker_cfg['checkpoint'] = args.weights
    model = Tracker(tracker_cfg).to(args.device).eval()
    dataset = TrackDataset(args.manifest, tracker_cfg)
    rows = []
    with torch.inference_mode():
        for i in range(len(dataset)):
            batch = dataset.load(i, args.device)
            if batch['vis'] is None: raise ValueError('AJ/OA need real visibility labels; MultiFlow positional labels alone are insufficient')
            pred = model(batch['video'], batch['queries'], batch['image'])
            valid = (batch['valid'] > .5) & (batch['vis_valid'] > .5)
            coords = interpolate_sequence(pred['coords_predicted'], batch['prediction_times'], batch['gt_times'])
            visible = interpolate_sequence(pred['vis_predicted'], batch['prediction_times'], batch['gt_times'])
            # Compare and exclude query time on the original annotation axis.
            after = torch.tensor(batch['gt_times'][None, :, None] > batch['query_times'][None, None, :], device=args.device)
            valid &= after
            rows.append(tap_metrics(coords, batch['gt'], visible > args.visibility_threshold,
                                    batch['vis'] > .5, valid, batch['hw']))
    result = {'clip_mean': {k: sum(r[k] for r in rows)/len(rows) for k in rows[0]}, 'clips': rows,
              'protocol': 'canonical clips; thresholds on 256x256 scaled coordinates; query frame excluded'}
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))
