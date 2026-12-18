"""Summarize only complete, command-audited paired simulator rollouts."""

from argparse import ArgumentParser
from pathlib import Path

from v33.common import sha, write

from . import evaluate


def paired(rows, baseline):
    wins = [r['case'] for r in rows if r['matched_gripper'] and not r[baseline]]
    losses = [r['case'] for r in rows if r[baseline] and not r['matched_gripper']]
    return dict(gains=wins,losses=losses,net=len(wins)-len(losses))


def compare(scope,through_shard=None):
    plan = evaluate.checked()
    if through_shard is not None:
        assert scope=='development' and 1<=through_shard<=5
    count = 1 if scope=='clean' else (7 if through_shard is None else through_shard+1)
    proofs, trials = {}, {}
    for arm in evaluate.ARMS:
        branch = evaluate.OUT/arm
        result = []
        for shard in range(count):
            path = branch/f'verified_commands_shard{shard}.json'
            receipt = evaluate.read(path)
            assert receipt['plan']==plan['identity_sha256'] and receipt['optimizer_updates']==0
            assert receipt['proof']==sha(branch/f'verified_shard{shard}.json')
            result.extend(receipt['rows'])
            proofs[str(path)] = sha(path)
        assert [r['case'] for r in result]==plan['cases'][:count*20]
        trials[arm]=result
    rows = []
    for aligned,control in zip(*(trials[k] for k in evaluate.ARMS),strict=True):
        assert all(aligned[k]==control[k] for k in ('case','category','task','gated','native','v398'))
        rows.append(dict(case=aligned['case'],category=aligned['category'],task=aligned['task'],gated=aligned['gated'],
                         native=bool(aligned['native']),v398=bool(aligned['v398']),
                         matched_gripper=bool(aligned['success']),shifted_gripper=bool(control['success']),
                         matched_changed=aligned['gripper_commands_changed'],shifted_changed=control['gripper_commands_changed'],
                         matched_metadata=aligned['metadata'],shifted_metadata=control['metadata']))
    groups = {g:[r for r in rows if r['category']==g] for g in ('Clean','Light Conditions','Background Textures','Sensor Noise')}
    groups['Plus']=[r for r in rows if r['category']!='Clean']
    summary={}
    arms=('native','v398',*evaluate.ARMS)
    for name,group in groups.items():
        if group:
            summary[name]=dict(cases=len(group),gated=sum(r['gated'] for r in group),
                               successes={arm:sum(r[arm] for r in group) for arm in arms},
                               contrasts={arm:paired(group,arm) for arm in arms if arm!='matched_gripper'},
                               matched_changed=sum(r['matched_changed'] for r in group),
                               shifted_changed=sum(r['shifted_changed'] for r in group))
    name = f'{scope}_through_shard_{through_shard}' if through_shard is not None else scope
    target=Path(__file__).resolve().parent/f'paired_{name}.json'
    assert not target.exists()
    write(target,dict(locked_plan=plan['identity_sha256'],sources=proofs,summary=summary,
                      rows=rows,direct_rollouts=len(rows)*2,through_shard=count-1,complete_development_protocol=count==7,
                      optimizer_updates=0,formal_holdout_accessed=False))
    print('GRIPPER_PAIRED_DIRECT',name,{g:s['successes'] for g,s in summary.items()},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('scope',choices=('clean','development'))
    cli.add_argument('--through-shard',type=int,choices=range(1,6))
    args=cli.parse_args()
    compare(args.scope,args.through_shard)
