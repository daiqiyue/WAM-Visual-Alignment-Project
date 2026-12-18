"""Seal successful clean placement medians before any physical policy test."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def run(out):
    targets,assets={},{}
    count=0
    train_ids=set()
    for t in range(10):
        file=out/f'task_{t}/targets.json'
        rows=json.loads(file.read_text())
        assets[str(file.resolve())]=sha(file)
        group=defaultdict(list)
        for r in rows['rows']:
            assert r['episode'] in rows['train_ids']
            group['/'.join(r['goal'])].append(r)
        assert not(set(rows['train_ids'])&train_ids)
        train_ids.update(rows['train_ids'])
        targets[str(t)]={}
        for goal,items in group.items():
            n=len({i['episode'] for i in items})
            count+=len(items)
            targets[str(t)][goal]=dict(n=n,supported=n>=5,
                                      median_xyz=np.median([r['target_xyz'] for r in items],axis=0).tolist())
    assert len(train_ids)==308 and count>0
    path=out/'medians.json'
    path.write_text(json.dumps(targets,indent=2)+'\n')
    receipt=dict(training_episodes=len(train_ids),preopening_measurements=count,
                 supported_roles=sum(x['supported'] for d in targets.values() for x in d.values()),
                 sources=assets,medians=sha(path),protocol=sha(out.parent/'protocol.md'))
    (out/'verified.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print({k:v for k,v in receipt.items() if k!='sources'},flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
