"""Publish the clean placement target data and checked comparison tables."""
from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE=Path(__file__).resolve().parent
W=HERE.parent


def archive(bank,clean,benchmark,audit,hold):
    p=read(bank/'verified.json')
    c=read(clean/'verified.json')
    b=read(benchmark/'verified.json')
    h=read(hold/'verified.json')
    assert p['training_episodes']==308 and c['episodes']==h['episodes']==70 and b['n']==10
    target=bank/'medians.json'
    assert sha(target)==p['medians']
    files=dict(p['sources'])
    for f in (target,bank/'verified.json',clean/'verified.json',clean/'cases.csv',benchmark/'verified.json',
              audit/'events.csv',audit/'verified.json',hold/'verified.json',hold/'cases.csv'):
        files[str(f)]=sha(f)
    publish(W,files,'carry_and_placement_dec05','carry_placement_shared_receipt.json')


if __name__=='__main__':
    archive(*(Path(p) for p in sys.argv[1:]))
