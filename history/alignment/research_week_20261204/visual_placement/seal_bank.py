import hashlib,json,sys
from pathlib import Path
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
out=Path(sys.argv[1]).resolve()
files={}
count=0
for t in range(10):
    src=out/f'task_{t}'/'library.npz';r=json.loads((src.parent/'verified.json').read_text())
    assert sha(src)==r['bank'];count+=r['train'];files[str(src)]=r['bank']
assert count==308
(out/'verified.json').write_text(json.dumps(dict(count=count,files=files),indent=2))
