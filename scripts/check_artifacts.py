"""Verify data and checkpoint files against the release manifest."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bootstrap import ensure_artifacts,sha256
ensure_artifacts(ROOT)
manifest=json.loads((ROOT/'release_artifacts.json').read_text())
for entry in manifest['files']:
    path=ROOT/entry['path']
    if path.stat().st_size!=entry['bytes'] or sha256(path)!=entry['sha256']:
        raise ValueError('Integrity verification failed: '+entry['path'])
print(f"Verified {len(manifest['files'])} data and checkpoint files.")
