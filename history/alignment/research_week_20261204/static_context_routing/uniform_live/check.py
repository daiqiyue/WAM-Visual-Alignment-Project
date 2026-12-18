"""Execute only the starts whose actor changed under the fixed uniform control."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.static_context_routing import live
from research_week_20261204.static_context_routing.report import paired
from research_week_20261204.grasp_handoff.archive import publish


HERE=Path(__file__).resolve().parent
ORIGINAL=HERE.parent/'development_execution.json'
BASE_RESULT=HERE.parent/'completed_live_readback.json'
LOCK=HERE/'development_execution.json'
RUNS=HERE/'live'
FIT_JOB=7592859


def source_receipts():
    originals = {}
    for f in live.RUNS.glob('GPU_*/*/router/verified.json'):
        row = read(f)
        cid = row['case']
        assert cid not in originals and row['execution']==sha(ORIGINAL) and row['fit_job']==FIT_JOB
        originals[cid]=(f,row)
    assert len(originals)==140
    return originals


def freeze():
    template=read(ORIGINAL)
    source=read(BASE_RESULT)
    assert source['lock']==sha(ORIGINAL) and source['scored_trials']==140
    receipts=source_receipts()
    assert set(template['cases'])==set(receipts)
    choices={}
    changed=[]
    for cid in template['cases']:
        path,row=receipts[cid]
        selected=row['decision']['choices']['uniform']
        choices[cid]=dict(source=str(path),source_sha256=sha(path),expected_actor=selected)
        if selected!=row['choice']:
            changed.append(cid)
    assert len(changed)==sum(source['groups'][g]['uniform_reroutes'] for g in ('Clean','OOD'))
    sources=[Path(__file__),HERE/'LIVE.sbatch',ORIGINAL,BASE_RESULT]
    write(LOCK,dict(template,checked_cases=choices,cases=changed,shards=[changed],
                    selection='All differences in frozen initial actor, regardless of success.',
                    sources={**template['sources'],**{str(p):sha(p) for p in sources}}))
    print('Frozen uniform route verification',len(changed),'new direct starts',sha(LOCK),flush=True)


class UniformPolicy(live.ContextPolicy):
    def action(self,current,seed):
        if self.calls:
            return super().action(current,seed)
        # The original transport writer stores the executed condition in its first slot.
        weights={k:self.context_weights[m] for k,m in [('static','uniform'),('uniform','static')]}
        thresholds={k:self.context_thresholds[m] for k,m in [('static','uniform'),('uniform','static')]}
        with patch.multiple(self,context_weights=weights,context_thresholds=thresholds):
            return super().action(current,seed)


def archive():
    lock=read(LOCK)
    source=read(BASE_RESULT)
    old, identity=live.baseline.inputs()
    assert identity==lock['parent']
    output=HERE/'results'
    output.mkdir()
    rows=[]
    with patch.multiple(live,LOCK=LOCK,RUNS=RUNS):
        for cid,contract in lock['checked_cases'].items():
            path=Path(contract['source'])
            assert sha(path)==contract['source_sha256']
            old_receipt=read(path)
            case=old['records'][cid]['case']
            direct=cid in lock['cases']
            result=live.existing(case,sha(LOCK)) if direct else old_receipt
            assert result['choice']==contract['expected_actor'] and result['success']==old_receipt['uniform_success']
            rows.append(dict(case=cid,task=case['task_index'],category=case['category'],
                             original=int(old_receipt['original_success']), uniform=int(result['success']),
                             direct_uniform_rollout=direct,actor=result['choice'],
                             action_sha256=result['assets']['actions.npy'],
                             source=result['receipt'] if direct else str(path)))
    assert len(rows)==len({r['case'] for r in rows})==140
    outcomes={}
    for category in sorted({r['category'] for r in rows}|{'OOD'}):
        values=[r for r in rows if r['category']==category or category=='OOD' and r['category']!='Clean']
        assert sum(r['uniform'] for r in values)==source['groups'][category]['uniform_cf']
        outcomes[category]=dict(cases=len(values),uniform=sum(r['uniform'] for r in values),
                                original=sum(r['original'] for r in values),paired=paired(values,'uniform','original'))
    receipt=output/'verified.json'
    direct=sum(r['direct_uniform_rollout'] for r in rows)
    write(receipt,dict(lock=sha(LOCK),direct_rollouts=direct,exact_old_actor_reuse=140-direct,
                       plus_training_inputs=0,outcomes=outcomes,rows=rows))
    publish(output,{str(receipt):sha(receipt)},'uniform_context_route_dev','shared_receipt.json',
            reserved_bytes=512_000_000)
    print(outcomes,flush=True)


def run():
    alias=HERE/f'GPU_{FIT_JOB}'
    target=HERE.parent/f'GPU_{FIT_JOB}'
    if not alias.exists():
        alias.symlink_to(target,target_is_directory=True)
    assert alias.samefile(target)
    with patch.multiple(live,HERE=HERE,LOCK=LOCK,RUNS=RUNS,ContextPolicy=UniformPolicy):
        live.run(FIT_JOB,0)
    archive()


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run','report'))
    {'freeze':freeze,'run':run,'report':archive}[cli.parse_args().mode]()
