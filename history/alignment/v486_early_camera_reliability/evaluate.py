"""Direct closed-loop test of three early, fixed camera reliability interventions."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import cv2
import numpy as np
import torch

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v473_joint_geometric_closedloop import evaluate as harness
from v484_camera_reliability_attention import study as reliability
from v485_later_camera_reliability import study as later


ROOT=Path(__file__).resolve().parent
OUT=ROOT/'development'
PLAN=ROOT/'plan.json'
prior, runner, read=harness.prior,harness.RUNNER,harness.read
anchor=harness.previous.baseline
ARMS=('early_exterior','early_wrist')
ACTIVE_STEPS=(16,24,32)
NODES=('compute-node','compute-node','compute-node')


def freeze():
    assert not PLAN.exists()
    early=read(reliability.ROOT/'verified.json')
    late_file=later.ROOT/'verified.json'
    middle=read(late_file)
    assert early['plan']==reliability.checked()['identity_sha256']
    assert middle['plan']==later.checked()['identity_sha256']
    assert not early['eligible_for_clean_rollout'] and not middle['eligible_for_clean_rollout']
    assert early['metrics']['less_external']['xyz_rot'][0]<early['metrics']['native']['xyz_rot'][0]
    assert middle['stats']['64']['less_external']['xyz_rot'][0]>=middle['stats']['64']['native']['xyz_rot'][0]
    old=harness.checked()
    common={key:old[key] for key in ('point','cases','protocol','replan_steps','renderer','clean_fixture')}
    assert len(common['cases'])==140 and list(anchor.anchor())==common['cases']
    assert common['replan_steps']==8
    inputs=(Path(__file__),ROOT/'GPU.sbatch',ROOT/'CPU.sbatch',harness.PLAN,Path(harness.__file__),
            reliability.PLAN,Path(reliability.__file__),reliability.ROOT/'verified.json',later.PLAN,late_file,
            reliability.edges.CAL,anchor.ANCHOR,anchor.V398)
    plan=dict(**common,arms=ARMS,scheduled_steps=ACTIVE_STEPS,
              sources={str(path):sha(path) for path in inputs},primary='Original exposed 120-case Plus. Primary category is all 40 sensor cases.',
              design='Stage-gated development hypothesis motivated by v484 early/ v485 later matched-state results. '
                     'No use of success outcomes to select starts. Same three replans and reliability coefficient for both arms.',
              clean_gate='Each arm must independently preserve all 20 clean successes before being dispatched to Plus.',
              optimizer_updates=0, plus_fit_inputs=0, shared_writes=0,formal_holdout_accessed=False)
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)
    for arm in ARMS:
        entry=dict(**common,arm=arm,direct_policy=True,development_only=True,sources={str(PLAN):sha(PLAN)})
        entry['identity_sha256']=digest(entry)
        folder=OUT/arm
        folder.mkdir(parents=True,exist_ok=True)
        write(folder/'plan.json',entry)
    print('EARLY_CAMERA_CLOSEDLOOP_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in p['sources'].items())
    return p


class Policy(harness.previous.BASE_POLICY):
    def __init__(self,runtime,name):
        super().__init__(runtime,name)
        assert name in ARMS
        self.discount_wrist=name==ARMS[1]
        self.rules=read(reliability.edges.CAL)['rules']
        cv2.setNumThreads(1)

    @torch.no_grad()
    def action(self,current,seed):
        if getattr(self,'ipc_preflight_active',False):
            return super().action(current,seed)
        original=self.runtime.predict_action
        chunk=self.calls
        active_step=8*chunk in ACTIVE_STEPS
        seen=[]
        def corrected(observation,key):
            assert observation is current and key==seed+chunk
            before,gpu=torch.random.get_rng_state(),torch.cuda.get_rng_state()
            gain=0.
            if active_step:
                score=reliability.edges.detail(observation.image)
                rule=self.rules[observation.instruction]
                low=np.asarray(rule['lower'])
                scale=np.maximum(np.asarray(rule['median'])-low,.08)
                gain=float(np.clip((low-score)/scale,0.,.8).max())
            if gain:
                bias=reliability.offsets('cuda',gain,self.discount_wrist)
                with reliability.apply(self.runtime,bias) as routes:
                    actions=original(observation,key)
                assert routes==list(range(8))*4
            else:
                actions=original(observation,key)
            assert torch.equal(before,torch.random.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
            seen.append(key)
            trace=dict(chunk=chunk,seed=key,gain=gain,scheduled=active_step,action_sha256=harness.array_hash(actions),
                       issued=actions.tolist())
            with (self.dest/'early_camera_trace.jsonl').open('a') as f:
                f.write(json.dumps(trace)+'\n')
            return actions
        with patch.object(self.runtime,'predict_action',corrected):
            result=super().action(current,seed)
        assert self.calls==chunk+1 and seen==[seed+chunk]
        return result


def run(arm,stage,shard,job=None):
    checked()
    assert arm in ARMS and 0<=shard<=6
    if shard:
        eligibility=read(OUT/arm/'verified_clean.json')
        assert eligibility['plan']==checked()['identity_sha256'] and eligibility['successes']==20
    with patch.multiple(prior,BASE=ROOT,OUT=OUT,ARMS=ARMS,Policy=Policy):
        if stage=='score':
            prior.score(arm,shard)
        else:
            slurm_done(job)
            with prior.evaluator(arm):
                contract,protocol=runner.checked()
                runner.audit(shard,job,contract,protocol)


def verified_shard(arm,shard):
    p=checked()
    folder=OUT/arm
    ref=anchor.anchor()
    proof_path=folder/f'verified_shard{shard}.json'
    proof=read(proof_path)
    slurm_done(proof['job'])
    assert proof['eval_plan_sha256']==read(folder/'plan.json')['identity_sha256']
    assert [r['case_id'] for r in proof['rows']]==p['cases'][20*shard:20*(shard+1)]
    output=[]
    for row in proof['rows']:
        baseline=ref[row['case_id']]
        for field in ('checkpoint_sha256','protocol_sha256','task_index','init_state_id','policy_seed'):
            assert row[field]==baseline[field]
        dst,old=(Path(x['metadata']).parent for x in (row,baseline))
        a,b=(read(path/'canonical_start_guard.json') for path in (dst,old))
        assert a['passed'] and b['passed'] and a['actual']==b['actual']
        path=dst/'actions.npy'
        assert sha(path)==row['executed_action_array_sha256']
        actions=np.load(path,allow_pickle=False)
        original=np.load(old/'actions.npy',allow_pickle=False)
        trace,service=([json.loads(line) for line in (dst/file).read_text().splitlines()]
                       for file in ('early_camera_trace.jsonl','action_trace.jsonl'))
        assert len(trace)==len(service)==(len(actions)+7)//8
        active=[]
        for i,(call,ipc) in enumerate(zip(trace,service,strict=True)):
            assert call['chunk']==ipc['chunk']==i and call['seed']==ipc['video_seed']==row['policy_seed']+i
            assert call['scheduled']==(8*i in ACTIVE_STEPS) and (call['scheduled'] or not call['gain'])
            assert 0<=call['gain']<=.8
            issued=np.asarray(call['issued'],dtype=actions.dtype)
            assert harness.array_hash(issued)==call['action_sha256']==ipc['action_sha256']
            sent=actions[i*8:(i+1)*8].copy()
            sent[:,6]=sent[:,6]<0
            np.testing.assert_array_equal(sent,issued[:len(sent)])
            if call['gain']:
                active.append(8*i)
        prefix=min(active) if active else len(actions)
        np.testing.assert_array_equal(actions[:prefix],original[:prefix])
        if not active:
            np.testing.assert_array_equal(actions,original)
            assert row['success']==baseline['success']
        output.append(dict(case=row['case_id'],success=bool(row['success']),native=bool(baseline['success']),
                           category=row['category'],metadata=row['metadata'],active=active,steps=len(actions)))
    return output,proof_path


def launch(arm,job):
    run(arm,'audit',0,job)
    rows,path=verified_shard(arm,0)
    passed=sum(r['success'] for r in rows)
    write(OUT/arm/'verified_clean.json',dict(plan=checked()['identity_sha256'],successes=passed,
                                            source_sha256=sha(path),rows=rows))
    if passed!=20:
        print('EARLY_CAMERA_CLEAN_REJECTED',arm,passed,flush=True)
        return
    jobs=[]
    for shard in range(1,7):
        node=NODES[(shard+ARMS.index(arm))%len(NODES)]
        request=['sbatch','--parsable',f'--nodelist={node}',str(ROOT/'GPU.sbatch'),arm,str(shard)]
        jid=subprocess.check_output(request,text=True).strip()
        jobs.append(jid)
        with (OUT/arm/'plus_submission.tsv').open('a') as f:
            f.write(f'{shard}\t{jid}\n')
    after='afterok:'+':'.join(jobs)
    audit=subprocess.check_output(['sbatch','--parsable',f'--dependency={after}',str(ROOT/'CPU.sbatch'),
                                   'finish',arm,*jobs],text=True).strip()
    write(OUT/arm/'plus_jobs.json',dict(jobs=jobs,audit=audit))
    print('EARLY_CAMERA_PLUS_DISPATCHED',arm,jobs,audit,flush=True)


def finish(arm,jobs):
    rows,sources=[],{}
    for i,job in enumerate(jobs,1):
        run(arm,'audit',i,job)
        cohort,src=verified_shard(arm,i)
        rows.extend(cohort)
        sources[str(src)]=sha(src)
    assert len(rows)==120
    best={r['case']:r['success'] for r in read(anchor.V398)['rows']}
    statistics={}
    for label in ('all','Light Conditions','Background Textures','Sensor Noise'):
        group=[r for r in rows if label=='all' or r['category']==label]
        statistics[label]=dict(cases=len(group),candidate=sum(r['success'] for r in group),
             native=sum(r['native'] for r in group),v398=sum(best[r['case']] for r in group),
             gains=[r['case'] for r in group if r['success'] and not r['native']],
             losses=[r['case'] for r in group if r['native'] and not r['success']])
    write(OUT/arm/'direct_plus.json',dict(plan=checked()['identity_sha256'],sources=sources,metrics=statistics,rows=rows))
    print('EARLY_CAMERA_PLUS_VERIFIED',arm,statistics,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('freeze')
    a=sub.add_parser('score')
    a.add_argument('arm',choices=ARMS)
    a.add_argument('shard',type=int,choices=range(7))
    b=sub.add_parser('launch')
    b.add_argument('arm',choices=ARMS)
    b.add_argument('job')
    c=sub.add_parser('finish')
    c.add_argument('arm',choices=ARMS)
    c.add_argument('jobs',nargs=6)
    args=vars(cli.parse_args())
    stage=args.pop('stage')
    if stage=='score':
        run(stage=stage,**args)
    else:
        {'freeze':freeze,'launch':launch,'finish':finish}[stage](**args)
