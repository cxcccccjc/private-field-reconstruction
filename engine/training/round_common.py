"""New-round helpers. Existing upgrade sources and reports are read-only inputs."""
from pathlib import Path
import sys, json, csv, hashlib, time, shutil
ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'upgrade'
sys.path.insert(0, str(OLD))
from common import np, torch, P

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def serial(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    raise TypeError(type(value).__name__)

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=serial), encoding='utf-8')

def write_rows(path, rows):
    if not rows: return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def source_hashes():
    return {str(p.relative_to(ROOT.parent.parent)): digest(p)
            for p in sorted(list(OLD.glob('*.py')) + list(ROOT.glob('*.py')))}

def begin_run(tag, config):
    out = ROOT / 'results' / tag; out.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    for rel in hashes:
        src = ROOT.parent.parent / rel; dest = out / 'source' / rel
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dest)
    save_json(out / 'lock.json', {**config, 'source_hashes_at_start': hashes, 'start_unix': time.time()})
    return out, hashes

def end_run(out, hashes, rows, started):
    current = {p: digest(ROOT.parent.parent / p) for p in hashes}
    save_json(out / 'run.json', {'wall_seconds': time.time()-started, 'rows': len(rows),
              'source_unchanged': current == hashes, 'source_hashes_at_end': current})
    assert current == hashes, 'Loaded source changed; this run is development only.'
