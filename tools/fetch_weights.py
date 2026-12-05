"""Fetch the three pinned inference checkpoints and verify their SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry['bytes']:
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == entry['sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'artifacts/weights.json').read_text())
    for entry in manifest['files']:
        target = ROOT / 'weights/dreamer-v4' / entry['file']
        if not verify(target, entry):
            if args.verify_only:
                raise SystemExit(f'Missing or invalid checkpoint: {entry["file"]}')
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f'Downloading {entry["file"]} ({entry["bytes"]:,} bytes)', flush=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as stage:
                temporary = Path(stage) / target.name
                with urlopen(entry['url'] + '?download=true', timeout=60) as response:
                    with temporary.open('wb') as stream:
                        shutil.copyfileobj(response, stream)
                if not verify(temporary, entry):
                    raise SystemExit(f'Checkpoint hash or size mismatch: {entry["file"]}')
                temporary.replace(target)
        print(f'Verified {entry["file"]}', flush=True)


if __name__ == '__main__':
    main()
