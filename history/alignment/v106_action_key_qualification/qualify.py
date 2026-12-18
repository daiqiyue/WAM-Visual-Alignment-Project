"""Full-C0 nonzero optimizer and exact next-update replay; no simulator."""
import argparse,json,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,SHARED,sha,digest,write,now,allocation
from v6.data import Windows
from v6.checkpoint import rng
from v34.verify_training import same_values
from v67_arps.utils import fingerprint,snapshot
from v83_policy_head_integration.checkpoint import named_trainables
from v84_head_fit.checkpoint import cpu_copy
from v92_checkpoint_io.checkpoint import save,load
from v104_action_key_runtime.runtime import Runtime
from v98_native_relation_qualification.runtime import optimizer,update

BASE=Path(__file__).parent
ASSETS=SHARED/'assets/cosmos_visual_alignment/v106_action_key_qualification'


def state(rt,opt):
    return dict(parameters={n:p.detach().cpu().clone() for n,p in named_trainables(rt).items()},optimizer=cpu_copy(opt.state_dict()),rng=cpu_copy(rng()))


def main():
    arg=argparse.ArgumentParser();arg.add_argument('--arm',choices=['none','current','future'],required=True);arm=arg.parse_args().arm
    resources=allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'plan.json').read_text());assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    out=ASSETS/arm/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    write(BASE/(arm+'_status.json'),dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],step=0,phase='loadingfreshC0'))
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt=Runtime(out/'runtime',arm,0);opt=optimizer(rt);data=Windows('train')
    initial=fingerprint(rt.model);assert initial==p['expected_initial_trainables_sha256'];snapshot(out,p);rows=[];timings=[]
    for index in range(16):
        tick=time.perf_counter();row=update(rt,data,index,opt,p['alignment_weight'],diagnostic=index==0);timings.append(time.perf_counter()-tick);assert rt._action_key_outputs is None;rows.append(row)
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        write(BASE/(arm+'_status.json'),dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],step=index+1))
    assert fingerprint(rt.model)!=initial
    retained_coverage=data.coverage_report()
    receipt=save(out/'checkpoint_00016.pt.gz',rt,opt,16,retained_coverage,p,include_optimizer=True)
    assert receipt['bytes']<=p['maximum_one_checkpoint_bytes']
    first=update(rt,data,16,opt,p['alignment_weight']);expected=state(rt,opt)
    load(receipt,rt,p,opt);second=update(rt,data,16,opt,p['alignment_weight']);actual=state(rt,opt)
    assert same_values(expected,actual) and first==second
    load(receipt,rt,p,opt);checkpoint_fingerprint=fingerprint(rt.model)
    rt.model.eval();current=Windows('validation').get(0)['current']
    original=rt.predict_action(current,81);teacher=rt.teacher;rt.teacher=None
    try:removed=rt.predict_action(current,81)
    finally:rt.teacher=teacher
    assert np.array_equal(original,removed) and original.shape==(8,7) and np.isfinite(original).all()
    assert rt.model.action_model.routing_trace==list(range(8))*4
    assert fingerprint(rt.model)==checkpoint_fingerprint
    result=dict(status='completed_action_key16_GPU_pending_CPU',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],resources=resources,
        arm=arm,common_initial_trainables_sha256=initial,plan_sha256=p['identity_sha256'],retained_updates=16,actual_step_calls=18,retained_update_seconds=timings,
        checkpoint=receipt,optimizer_RNG_parameters_next_update_exact=True,teacher_removed_actions_exact=True,
        native8routes_4samplingsteps=True,physical_action_shape=list(original.shape),coverage=retained_coverage,
        coverage_including_two_rolledback17th_update_probes=data.coverage_report(),
        first_update=rows[0],last_update=rows[-1],checkpoint_parameter_sha256=checkpoint_fingerprint,
        teacher_cost=rt.teacher.cost() if rt.teacher is not None else None,main_training_admitted=False,new_rollouts=0)
    write(out/'completed.json',result);write(BASE/(arm+'_completed.json'),dict(status=result['status'],result=str(out/'completed.json'),sha256=sha(out/'completed.json')))
    write(BASE/(arm+'_status.json'),dict(status='GPU_completed_CPU_pending',GPU_job=os.environ['SLURM_JOB_ID'],step=16))
    print('QUALIFIED_ACTION_KEY_REAL16',arm,flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/('failed_'+os.environ.get('SLURM_JOB_ID','unknown')+'.json'),dict(status='failed',traceback=traceback.format_exc()))
        raise
