import csv,json,sys
from pathlib import Path
from hashlib import sha256
d=Path(sys.argv[1]);rows=[]
for i in range(10):
    with (d/f'task_{i}'/'cases.csv').open() as f:rows.extend(csv.DictReader(f))
assert len(rows)==20
with (d/'cases.csv').open('x') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
failed=[r for r in rows if r['success']=='0']
(d/'verified.json').write_text(json.dumps(dict(replayed=20,cases=sha256((d/'cases.csv').read_bytes()).hexdigest(),failed=failed),indent=2))
