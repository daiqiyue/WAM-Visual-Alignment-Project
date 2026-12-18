"""Archive action traces, registered geometry and the new receiver readout."""

from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE = Path(__file__).resolve().parent
W = HERE.parent


def archive(split,registration,readout):
    folders = [HERE/f'{kind}_{j}' for j,kind in zip((split,registration,readout),
                                                   ('split_feedback','components','receiver_readout'))]
    a,b,c = [read(d/'verified.json') for d in folders]
    assert a['counts']['both_truth']==4 and len(a['rows'])==16
    assert a['new_policy_rollouts']==c['new_policy_rollouts']==0 and b['plus_inputs']==c['plus_inputs']==0
    files = dict(b['assets'])
    files[str(folders[0]/'actions.npz')] = a['actions']
    for p in folders[2].iterdir():
        if p.suffix in ('.json','.csv') and p.name!='verified.json':
            files[str(p)] = c['evidence'][str(p)]
    for d in folders:
        p = d/'verified.json'
        files[str(p)] = sha(p)
    for p,h in files.items():
        Path(p).relative_to(W)
        assert sha(Path(p))==h,p
    publish(W,files,'carry_and_placement_dec05',f'receiver_readout_{readout}_shared_receipt.json')


if __name__ == '__main__':
    archive(*map(int,sys.argv[1:]))
