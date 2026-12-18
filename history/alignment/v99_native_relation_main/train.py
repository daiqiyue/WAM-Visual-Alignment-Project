"""Independent C05000-step comparison, or exact verified old no-alignment reuse."""
import argparse,json,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,SHARED,write,sha,digest,now,allocation
from v34 import safe_storage
from v34.verify_training import same_values
from v6.data import Windows
from v67_arps.utils import fingerprint,snapshot
from v92_checkpoint_io.checkpoint import save,load
from v98_native_relation_qualification.runtime import Runtime,optimizer,update
from v98_native_relation_qualification.qualify import state
from .validation import validate
from .reuse import load_old

BASE=Path(__file__).parent
ASSETS=SHARED/'assets/cosmos_visual_alignment/v99_native_relation_main'


def status(arm,phase,step):
    write(BASE/(arm+'_status.json'),dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],phase=phase,step=step))


def save_validation(out,rt,val,indices,step,scope):
    measured=validate(rt,val,indices);write(out/f'validation_{scope}_{step:05d}.json',measured)
    return measured


def roundtrip(receipt,rt,opt,p,current,full):
    expected=state(rt,opt) if full else fingerprint(rt.model)
    before=rt.predict_action(current,81)
    parameter=next(p for p in rt.model.parameters() if p.requires_grad)
    with torch.no_grad():parameter.add_(.01)
    if full:
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        torch.rand(3,device='cuda')
    load(receipt,rt,p,opt if full else None)
    assert same_values(expected,state(rt,opt)) if full else fingerprint(rt.model)==expected
    after=rt.predict_action(current,81);assert np.array_equal(before,after)
    return dict(passed=True,parameters_exact=True,optimizer_RNG_exact=full,physical_actions_exact=True)


def reused_none(rt,p,out,val,initial):
    records=[];checkpoints=p['baseline_reuse']['checkpoints'];last=None
    for cp in checkpoints:
        status('none','GPU_cold_restore_of_exact_reused_baseline',cp['step'])
        x=load_old(rt,cp);retained=x['coverage'];del x
        measured=save_validation(out,rt,val,p['full_validation_indices'],cp['step'],'full')
        assert sha(cp['original_validation'])==cp['original_validation_sha256']
        old=json.loads(Path(cp['original_validation']).read_text())
        assert measured['mean_action_loss']==old['mean_action_loss'],('reused baseline full142 FM changed',cp['step'])
        assert len(measured['samples'])==len(old['samples'])==142
        assert all(a['sample']==z['sample'] and a['action_FM']==z['action_loss'] for a,z in zip(measured['samples'],old['samples']))
        records.append(dict(step=cp['step'],original_full142_action_loss_bitwise_reproduced=True,
            mean_action_loss=measured['mean_action_loss'],mean_auxiliary_loss=measured['mean_auxiliary_loss']))
        last=cp
    current=val.get(0)['current'];before=rt.predict_action(current,81)
    parameter=next(q for q in rt.model.parameters() if q.requires_grad)
    with torch.no_grad():parameter.add_(.01)
    load_old(rt,last);after=rt.predict_action(current,81);assert np.array_equal(before,after)
    return dict(status='completed_native_relation5000_reused_none_GPU_pending_CPU',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        arm='none',plan_sha256=p['identity_sha256'],updates=5000,new_training_updates=0,
        common_initial_trainables_sha256=initial,coverage=retained,checkpoint_source='unchanged old v72 none2500/5000 weights; no copied or overwritten checkpoint',
        reused_checkpoints=checkpoints,validation_points=records,real_parameter_copy_exact=True,
        checkpoint_restore_physical_actions_exact=True,teacher_removed_actions_exact=True,
        selected_evaluation_step=5000,online_teacher=False,new_rollouts=0,
        validation_only_teacher_cost=rt.validation_teacher.cost(),control_or_OOD_gain='unmeasured')


def train(rt,opt,p,out,arm,qualification,train_data,val,initial):
    rows=[json.loads(s) for s in (Path(qualification['checkpoint']['path']).parent/'updates.jsonl').read_text().splitlines()]
    assert len(rows)==16
    fields=['sample','action_loss','auxiliary_KL','video_loss','gradient_norm','weight']
    points=[];checkpoints=[];prefix=None;started=time.perf_counter()
    for index in range(5000):
        torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
        row=update(rt,train_data,index,opt,p['alignment_weight'],diagnostic=index==0)
        if index<16:assert all(row[k]==rows[index][k] for k in fields),(arm,index)
        row.update(seconds=time.perf_counter()-tick,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        step=index+1
        if step==16:
            # Actual cold Runtime was constructed fromC0, and all own first16
            # updates independently reproduced qualification before this load.
            expected=state(rt,opt)
            qp=json.loads((ROOT/p['qualification_plan']).read_text())
            load(qualification['checkpoint'],rt,qp,opt)
            assert same_values(expected,state(rt,opt))
            prefix=dict(passed=True,fresh_C0_first16_all_parameters_optimizer_RNG_exact=True,
                actual_qualified16_checkpoint_load_exact=True)
            write(out/'first16_exact.json',prefix)
        if step%100==0 or step==16:
            status(arm,'training',step);print('PROGRESS',arm,step,row['action_loss'],row['auxiliary_KL'],flush=True)
        if step in p['full_validation_steps'] or step in p['short_validation_steps']:
            full=step in p['full_validation_steps'];scope='full' if full else 'short'
            measured=save_validation(out,rt,val,p['full_validation_indices'] if full else p['short_validation_indices'],step,scope)
            points.append(dict(step=step,scope=scope,mean_action_loss=measured['mean_action_loss'],mean_auxiliary_loss=measured['mean_auxiliary_loss']))
            if full:
                original=json.loads((out/'validation_full_00000.json').read_text())['mean_action_loss']
                assert measured['mean_action_loss']<=p['maximum_validation_degradation_ratio']*original,'Predeclared catastrophic cleanFM guard'
        if step in p['save_steps']:
            safe_storage.BASE=BASE;safe_storage.storage_check(p['maximum_all_arms_checkpoint_raw_bound'])
            full=step==5000
            receipt=save(out/f'checkpoint_{step:05d}.pt.gz',rt,opt,step,train_data.coverage_report(),p,include_optimizer=full)
            restored=roundtrip(receipt,rt,opt,p,val.get(0)['current'],full)
            checkpoints.append(dict(step=step,receipt=receipt,roundtrip=restored));write(out/f'checkpoint_{step:05d}_receipt.json',checkpoints[-1])
    assert prefix and train_data.coverage_report()['unique_episodes']==308
    rt.model.eval();before=rt.predict_action(val.get(0)['current'],81);teacher=rt.teacher;rt.teacher=None
    try:after=rt.predict_action(val.get(0)['current'],81)
    finally:rt.teacher=teacher
    assert np.array_equal(before,after)
    return dict(status='completed_native_relation5000_training_GPU_pending_CPU',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],arm=arm,
        plan_sha256=p['identity_sha256'],updates=5000,new_training_updates=5000,common_initial_trainables_sha256=initial,
        coverage=train_data.coverage_report(),validation_points=points,checkpoints=checkpoints,cold_prefix16=prefix,
        teacher_removed_actions_exact=True,selected_evaluation_step=5000,online_teacher=False,new_rollouts=0,
        teacher_cost=rt.teacher.cost() if rt.teacher is not None else None,
        validation_only_teacher_cost=rt.validation_teacher.cost() if hasattr(rt,'validation_teacher') else None,
        elapsed_training_and_validation_seconds=time.perf_counter()-started,control_or_OOD_gain='unmeasured')


def main():
    a=argparse.ArgumentParser();a.add_argument('--arm',choices=['none','current','future'],required=True);arm=a.parse_args().arm
    resources=allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'plan.json').read_text());assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    q=json.loads((ROOT/p['qualification_completed']).read_text());qualification=next(r for r in q['results'] if r['arm']==arm)
    out=ASSETS/arm/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True);snapshot(out,p)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    status(arm,'fresh_C0_loading',0);rt=Runtime(out/'runtime',arm,0);initial=fingerprint(rt.model)
    assert initial==qualification['common_initial_trainables_sha256']
    opt=optimizer(rt);train_data,val=Windows('train'),Windows('validation')
    save_validation(out,rt,val,p['full_validation_indices'],0,'full')
    if arm=='none' and p['baseline_reuse']['admitted']:result=reused_none(rt,p,out,val,initial)
    else:result=train(rt,opt,p,out,arm,qualification,train_data,val,initial)
    result['resources']=resources
    write(out/'completed.json',result);write(BASE/(arm+'_completed.json'),dict(status=result['status'],result=str(out/'completed.json'),sha256=sha(out/'completed.json')))
    write(BASE/(arm+'_status.json'),dict(status='GPU_completed_CPU_pending',GPU_job=os.environ['SLURM_JOB_ID'],step=5000))
    print('NATIVE_RELATION5000_COMPLETE',arm,flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/('failed_'+os.environ.get('SLURM_JOB_ID','unknown')+'.json'),dict(status='failed',traceback=traceback.format_exc()))
        raise
