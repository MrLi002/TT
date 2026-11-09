from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from tt.data.indexing import index_sequences

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Index adjacent NPZ/H5 event files or one whole-sequence event file")
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--skips", type=int, nargs="+", required=True)
    p.add_argument("--fps", type=float)
    p.add_argument("--timestamp-name", default="timestamps.txt")
    p.add_argument("--timestamp-unit", choices=["s", "ms", "us", "ns"], default="s")
    p.add_argument("--image-dir", default="images")
    p.add_argument("--event-dir", default="events")
    p.add_argument("--event-file")
    p.add_argument("--sample-step", type=int)
    p.add_argument("--polarity", choices=["zero_one", "signed"], default="zero_one")
    p.add_argument("--event-time-unit", choices=["s", "ms", "us", "ns"], default="us")
    p.add_argument("--coordinate-scale", type=float, default=1.)
    p.add_argument("--event-timestamp-mode", choices=["absolute", "relative_per_interval"], default="absolute")
    args = p.parse_args()
    print("indexed intervals:", index_sequences(**vars(args)))
