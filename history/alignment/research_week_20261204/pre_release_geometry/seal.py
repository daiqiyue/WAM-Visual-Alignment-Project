import json,sys
from pathlib import Path
from hashlib import sha256
def sha(p):return sha256(p.read_bytes()).hexdigest()
def run(out):
    paths=[out/f'task_{t}'/'records.json' for t in range(10)]
    rows=[json.loads(p.read_bytes()) for p in paths]
    assert sum(len(r['training_ids']) for r in rows)==308
    (out/'verified.json').write_text(json.dumps(dict(train=308,donors=sum(len(r['records']) for r in rows),
        events=sum(len(es) for r in rows for es in r['records'].values()),assets={str(p.resolve()):sha(p) for p in paths},
        protocol=sha(out.parent/'protocol.md')),indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
