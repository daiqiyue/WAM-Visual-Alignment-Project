"""Make the registered clean frame manifest immutable before using the teacher."""

from pathlib import Path
import sys

from v33.common import sha, write
from research_week_20261204.grasp_handoff.model import read


def seal(out):
    files=[out/f'task_{t}/registered.json' for t in range(10)]
    rows=[read(f) for f in files]
    assert [r['task'] for r in rows]==list(range(10))
    assert all(sha(path)==h for d in rows for path,h in d['sources'].items())
    train=sum(r['train'] for r in rows)
    val=sum(r['validation'] for r in rows)
    assert (train,val)==(308,70)
    assert len({a['episode'] for d in rows for a in d['rows']})==378
    write(out/'verified.json',dict(train=train,validation=val,assets={str(f.resolve()):sha(f) for f in files}))


if __name__=='__main__':
    seal(Path(sys.argv[1]))
