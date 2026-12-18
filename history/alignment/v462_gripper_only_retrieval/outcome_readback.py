"""Locate the earliest executed gripper changes in outcome-discordant Plus cases."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from v33.common import sha, write

from . import action_divergence as divergence


ROOT = Path(__file__).resolve().parent
read = divergence.read
ARMS = divergence.ARMS


def run(report):
    paired=read(report)
    last=paired['through_shard']
    assert 1<=last<=6 and paired['optimizer_updates']==0 and not paired['formal_holdout_accessed']
    assert all(sha(f)==h for f,h in paired['sources'].items())
    historical={r['case_id']:r for r in read(divergence.ANCHOR)['rows'] if r['arm']=='query_free_wrist_alignment'}
    records={}
    sources={str(f):sha(f) for f in (report,Path(__file__),Path(divergence.__file__),divergence.ANCHOR)}
    for arm in ARMS:
        snapshots={}
        for shard in range(1,last+1):
            scope=ROOT/'development'/arm
            proof=scope/f'verified_shard{shard}.json'
            attested=scope/f'verified_commands_shard{shard}.json'
            assert sha(attested)==paired['sources'][str(attested)] and sha(proof)==read(attested)['proof']
            sources[str(proof)]=sha(proof)
            snapshots.update({row['case_id']:row for row in read(proof)['rows']})
        records[arm]=snapshots
    exposed=[r for r in paired['rows'] if r['category']!='Clean']
    assert len(exposed)==20*last and all(len(group)==len(exposed) for group in records.values())
    disagreement=[]
    for row in exposed:
        votes={arm:row[arm] for arm in ('native',*ARMS)}
        if len(set(votes.values()))==1:
            continue
        case=row['case']
        entries={'native':historical[case],**{arm:records[arm][case] for arm in ARMS}}
        observed,starts={},[]
        for arm,record in entries.items():
            directory=Path(record['metadata']).parent
            actions,guard=(directory/f for f in ('actions.npy','canonical_start_guard.json'))
            assert sha(actions)==record['executed_action_array_sha256'] and read(guard)['passed']
            for path in (actions,guard): sources[str(path)]=sha(path)
            observed[arm]=divergence.commands(directory)
            starts.append(read(guard)['actual'])
        assert starts[0]==starts[1]==starts[2] and row['gated']
        frame={}
        comparisons=tuple((arm,'native') for arm in ARMS)+((ARMS[0],ARMS[1]),)
        for left,right in comparisons:
            a,b=observed[left],observed[right]
            item=divergence.contrast(a,b)
            first=item['first_execution_difference']
            if item['first_difference_only_gripper']:
                assert a[first,6] in (-1.,1.) and b[first,6] in (-1.,1.)
                item['first_fork_values']=[float(a[first,6]),float(b[first,6])]
            frame[f'{left}_vs_{right}']=item
        disagreement.append(dict(case=case,category=row['category'],success=votes,
                                 end={arm:r['termination_reason'] for arm,r in entries.items()},comparisons=frame))
    summary={}
    for arm in ARMS:
        counts=Counter()
        for row in exposed:
            if row[arm]!=row['native']:
                counts[(row['category'],'gain' if row[arm] else 'loss')]+=1
        summary[arm]={category:{kind:counts[(category,kind)] for kind in ('gain','loss')}
                      for category in sorted({r['category'] for r in exposed})}
    out=ROOT/f'outcome_readback_through_shard_{last}.json'
    assert not out.exists()
    write(out,dict(scope='Audited Plus development cases from complete paired shards 1 through the specified shard.',
                   completed_plus_cases=len(exposed),disagreements=len(disagreement),summary=summary,rows=disagreement,
                   sources=sources,first_step_zero_based=True,new_rollouts=0,optimizer_updates=0))
    print('GRIPPER_OUTCOME_TRACE',len(exposed),len(disagreement),summary,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('report',type=Path)
    run(cli.parse_args().report.resolve())
