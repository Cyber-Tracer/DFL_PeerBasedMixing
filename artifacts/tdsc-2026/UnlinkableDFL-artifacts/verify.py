import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
records = json.loads((root / 'MANIFEST.json').read_text())
expected = {}
for line in (root / 'SHA256SUMS').read_text().splitlines():
    sha, name = line.split('  ', 1)
    target = root / name
    if target.is_symlink() or not target.resolve().is_relative_to(root):
        raise ValueError(name)
    expected[name] = sha
actual = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name != 'SHA256SUMS'}
if actual != set(expected):
    raise ValueError('File list differs from SHA256SUMS')
for name, sha in expected.items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
        raise ValueError(name)
for dataset in records['data'].values():
    with (root / dataset['file']).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != dataset['columns'] or sum(1 for _ in reader) != dataset['rows']:
            raise ValueError(dataset['file'])
print(f'Verified {len(expected)} files and {len(records["data"])} tables')
