import argparse
from pathlib import Path
import torch
from tt.config import load_config
from tt.engine import build_model, train_vfi, train_tracker, evaluate_vfi
from tt.data.dataset import VfiDataset
from tt.io import save_diagnostics


def common(parser):
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--set", action="append", default=[], help="dotted.key=YAML_value; may be repeated")
    parser.add_argument("--bins", type=int, help="Full-interval temporal voxel count (>=2); overrides tracker.bins")
    parser.add_argument("--threads", type=int, default=4)


def train():
    parser = argparse.ArgumentParser(description="Train complete VFI or event tracker")
    common(parser)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", choices=["vfi", "tracker"], default="vfi")
    parser.add_argument("--resume")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config, args.set, bins=args.bins)
    fn = train_vfi if args.stage == "vfi" else train_tracker
    fn(cfg, args.manifest, args.output, torch.device(args.device), args.resume)


def evaluate():
    parser = argparse.ArgumentParser(description="Full-image VFI evaluation; no unannounced resize/tile")
    common(parser)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config, args.set, bins=args.bins)
    dataset = VfiDataset(args.manifest, cfg.get("data", {}))
    model = build_model(cfg, args.checkpoint).to(args.device)
    evaluate_vfi(model, dataset, args.output, torch.device(args.device), args.max_samples, args.save)


def infer():
    parser = argparse.ArgumentParser(description="Any-time interpolation for one indexed interval")
    common(parser)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--times", nargs="+", required=True, type=float, help="Normalized times theta in [0,1]")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config(args.config, args.set, bins=args.bins)
    sample = VfiDataset(args.manifest, cfg.get("data", {})).load(args.index, training=False)
    model = build_model(cfg, args.checkpoint).to(args.device).eval()
    with torch.inference_mode():
        state = model.prepare(sample["I0"].to(args.device), sample["I1"].to(args.device), sample["events"], sample["t0"], sample["t1"])
        for theta in args.times:
            if not 0 <= theta <= 1: raise ValueError("theta outside [0,1]")
            result = model.query(state, sample["t0"]+theta*(sample["t1"]-sample["t0"]))
            save_diagnostics(result, state, Path(args.output)/f"theta_{theta:.6f}")
