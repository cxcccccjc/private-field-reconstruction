"""Fetch pinned author code into the preserved experiment project layout."""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
VENDOR = Path('outputs/manuscript_20261012/primary_artifact/project/work/upgrade/vendor')


def ensure_sources(project_root, only_mamba=False):
    project_root = Path(project_root).resolve()
    entries = json.loads((ROOT/'third_party/author_sources.json').read_text(encoding='utf-8'))
    for entry in entries:
        if only_mamba and entry['path'] != 'model_package/Mamba.py':
            continue
        repository_name = entry['repository'].split('/')[-1]
        destination = project_root / VENDOR / repository_name / entry['path']
        if destination.is_file():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != entry['sha256']:
                raise RuntimeError(f'Existing author source differs from pinned source: {destination}')
            continue
        request = urllib.request.Request(entry['download_url'], headers={'User-Agent':'private-field-reconstruction-reproduction'})
        with urllib.request.urlopen(request, timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != entry['upstream_sha256']:
            raise RuntimeError(f'Upstream source checksum mismatch: {entry["repository"]}/{entry["path"]}')
        # The retained snapshots use LF plus one terminal newline added at import.
        # Validate both the upstream bytes and the exact experimental copy.
        data = data.replace(b'\r\n', b'\n') + b'\n'
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise RuntimeError(f'Normalized source differs from experimental snapshot: {entry["path"]}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix+'.download')
        temporary.write_bytes(data)
        temporary.replace(destination)
        print(f'Fetched {entry["repository"]}/{entry["path"]} at {entry["commit"][:12]}', flush=True)
    return project_root


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=ROOT/'reproduction/experiment_source')
    parser.add_argument('--only-mamba', action='store_true')
    args = parser.parse_args()
    ensure_sources(args.project_root, args.only_mamba)

