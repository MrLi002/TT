"""Explicit, opt-in weight download. Source files are already bundled in the project."""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request

URLS = {
    'dot': ('movi_f_raft_patch_4_alpha.pth', 'https://huggingface.co/16lemoing/dot/resolve/main/movi_f_raft_patch_4_alpha.pth'),
    'etap': ('ETAP_v1_cvpr25.pth', 'https://drive.google.com/uc?id=18mnwu8CsrVJvDXeRtvU0Wgp6shdxn0HD'),
}
VERIFIED_SHA256 = {
    'dot': 'ae2b478a99f1948384c237f0935eff2a61be4f7b736493c922b2fb5223117fb9',
    'etap': 'e40bbba52275572909422ecb2d00998fa53f22c24e3dd8ea71f0b01e75d55510',
}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', choices=['dot', 'etap'], default=['dot', 'etap'])
    p.add_argument('--output', default='checkpoints')
    args = p.parse_args()
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    records = []
    for model in args.models:
        filename, url = URLS[model]
        target = root/filename
        if not target.exists():
            tmp = target.with_suffix('.download')
            if model == 'etap':
                try: import gdown
                except ImportError as exc: raise SystemExit('Install gdown: python -m pip install gdown') from exc
                result = gdown.download(url, str(tmp), quiet=False)
                if result is None: raise RuntimeError('ETAP download failed; use its official README link manually')
            else:
                with urllib.request.urlopen(url, timeout=120) as r, tmp.open('wb') as stream:
                    while chunk := r.read(1024*1024): stream.write(chunk)
            if tmp.stat().st_size < 1000000: raise RuntimeError(f'{model}: downloaded payload too small; not a valid checkpoint')
            tmp.replace(target)
        sha = hashlib.sha256(target.read_bytes()).hexdigest()
        if sha != VERIFIED_SHA256[model]:
            raise RuntimeError(f'{model}: SHA256 differs from the verified upstream checkpoint; inspect the source/version before using it')
        records.append({'model': model, 'file': str(target), 'sha256_local': sha, 'source': url})
        print(json.dumps(records[-1]))
    (root/'downloads.json').write_text(json.dumps(records, indent=2))
