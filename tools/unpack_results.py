"""Verify and unpack the archived episode records into a fresh output directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'results/extended'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/archive')
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        raise SystemExit(f'Output already exists: {destination}. Choose a fresh directory.')
    hashes = json.loads((ARCHIVE / 'episode_sha256.json').read_text())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / 'archive'
        episodes = stage / 'episodes'
        episodes.mkdir(parents=True)
        seen = set()
        with tarfile.open(ARCHIVE / 'episodes.tar.gz', 'r|gz') as archive:
            for member in archive:
                if not member.isfile() or Path(member.name).name != member.name:
                    raise ValueError(f'Unexpected archive member: {member.name}')
                if member.name not in hashes or member.name in seen:
                    raise ValueError(f'Unexpected episode record: {member.name}')
                with archive.extractfile(member) as stream:
                    payload = stream.read()
                if hashlib.sha256(payload).hexdigest() != hashes[member.name]:
                    raise ValueError(f'Checksum mismatch: {member.name}')
                (episodes / member.name).write_bytes(payload)
                seen.add(member.name)
        if seen != hashes.keys():
            raise ValueError('One or more episode records are missing')
        for path in ARCHIVE.glob('*.json'):
            shutil.copyfile(path, stage / path.name)
        stage.rename(destination)
    print(f'Verified and unpacked {len(seen)} episode records into {destination}')


if __name__ == '__main__':
    main()
