"""Independent-C0 native parity, train-only gradient calibration and 16 updates/arm."""
import gc,json,os,random,time,traceback
import numpy as np
import torch
from v33.common import allocation,write,now,sha
from v6.data import Windows
from v6.checkpoint import rng,restore_rng,save
from v6.readout import tensor_digest
from v67_arps.utils import fingerprint,restore_test,snapshot
from v34 import safe_storage
from .core import BASE,ARMS,Runtime,optimizer,plan
from .update import gradnorm,update,validate

def seed():
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)

@torch.no_grad()
def native_parity(runtime,item):
    runtime.model.eval();f,_=runtime.action_conditioning_pass(item['current'],81)
    memory=runtime.memories(f,item['current']);head=runtime.model.action_model
    assert all(torch.equal(m,f[17]) for m in memory)
    state=torch.from_numpy(item['state'])[None].cuda().to(head.native.dtype)
    torch.manual_seed(82);torch.cuda.manual_seed_all(82)
    with head.routed([f[17]]*8):expected=head.native.predict_action(f[17],state)
    torch.manual_seed(82);torch.cuda.manual_seed_all(82)
    actual=head.predict_action(memory,state)
    assert torch.equal(expected,actual)
    return dict(passed=True,native_memory_all_eight_exact=True,normalized_actions_bitexact=True,
        native_routes_and_sampler=True,representation_shape=[1,784,2048])

@torch.no_grad()
def deployed_parity(runtime,current):
    runtime.model.eval();before=runtime.predict_action(current,81)
    teacher=runtime.teacher;readout=runtime.model.anchor_readout
    runtime.teacher=None;del runtime.model.anchor_readout
    try:after=runtime.predict_action(current,81)
    finally:runtime.teacher=teacher;runtime.model.anchor_readout=readout
    assert np.array_equal(before,after) and before.shape==(8,7) and np.isfinite(before).all()
    assert runtime.model.action_model.routing_trace==list(range(8))*4
    return dict(passed=True,teacher_and_frozen_readout_removed_actions_exact=True,physical_shape=[8,7],routes_four_steps=True)

def calibrate(runtime,data,p):
    before=fingerprint(runtime.model);anchor=tensor_digest(runtime.model.anchor_readout);state=rng();rows=[]
    selected=[v for n,v in runtime.model.named_parameters() if v.requires_grad and
        ('video' in n or 'lora_' in n or 'bridge' in n) and not n.startswith('action_model.native.')]
    assert selected
    try:
        for i in p['calibration_train_indices']:
            item=data.get(i);runtime.train_mode();targets=runtime.teacher.targets(item,data)
            features,_=runtime.action_conditioning_pass(item['current'],100000+i)
            torch.manual_seed(500000+i);torch.cuda.manual_seed_all(500000+i)
            action,rep,_,_=runtime.action_and_representation(features,item,targets)
            ga,gr=gradnorm(action,selected),gradnorm(rep,selected)
            assert ga>0 and gr>0
            rows.append(dict(index=i,sample=item['key'],action_shared_gradient=ga,representation_shared_gradient=gr,
                ratio=p['calibration_gradient_ratio']*ga/gr))
    finally:restore_rng(state)
    weight=float(np.clip(np.median([r['ratio'] for r in rows]),*p['calibration_weight_bounds']))
    assert before==fingerprint(runtime.model) and anchor==tensor_digest(runtime.model.anchor_readout)
    return dict(status='completed',utc=now(),alignment_weight=weight,rule='clip(median(0.1*action_grad/rep_grad),1e-5,0.1) shared videoLoRA+bridge; future arm only; clean train only',
        measurements=rows,optimizer_updates=0,policy_weights_unchanged=True)

def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=plan();safe_storage.BASE=BASE;safe_storage.storage_check(1_000_000_000)
    out=BASE/'qualification_attempt0';assert not out.exists();out.mkdir()
    started=time.monotonic();snapshot(out,p)
    seed();runtime=Runtime(out/'calibration','future');initial=fingerprint(runtime.model)
    calibration=calibrate(runtime,Windows('train'),p);write(BASE/'calibration_completed.json',calibration)
    del runtime;gc.collect();torch.cuda.empty_cache();results={}
    for arm in ARMS:
        seed();directory=out/arm;directory.mkdir();runtime=Runtime(directory,arm)
        assert fingerprint(runtime.model)==initial
        train,val=Windows('train'),Windows('validation');opt=optimizer(runtime)
        anchor=tensor_digest(runtime.model.anchor_readout)
        parity=native_parity(runtime,train.get(0))
        before=validate(runtime,val,p['qualification_validation_indices'])
        write(directory/'validation_00000.json',before)
        for i in range(16):
            row=update(runtime,train,train.get(i),i,opt,calibration['alignment_weight'],diagnostic=i==0)
            with (directory/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            write(directory/'status.json',dict(status='running',arm=arm,updates=i+1,job_id=os.environ['SLURM_JOB_ID']))
            print(arm,'actual_update',i+1,flush=True)
        after=validate(runtime,val,p['qualification_validation_indices']);write(directory/'validation_00016.json',after)
        assert anchor==tensor_digest(runtime.model.anchor_readout)
        assert fingerprint(runtime.model)!=initial
        safe_storage.storage_check(500_000_000)
        save(directory/'latest.pt',runtime,opt,16,train.coverage_report())
        restored=restore_test(runtime,train,train.get(16),16,opt,calibration['alignment_weight'],directory/'latest.pt',update)
        sampled=deployed_parity(runtime,val.get(0)['current'])
        assert anchor==tensor_digest(runtime.model.anchor_readout)
        result=dict(status='completed',arm=arm,retained_optimizer_updates=16,verification_lookahead_updates_executed=2,
            checkpoint=str((directory/'latest.pt').resolve()),checkpoint_sha256=sha(directory/'latest.pt'),
            native_C0_parity=parity,restoration=restored,deployment=sampled,
            initial_trainables_sha256=initial,frozen_readout_unchanged=True,
            validation_before=before['mean_action_loss'],validation_after=after['mean_action_loss'],
            teacher_cost=runtime.teacher.cost() if runtime.teacher else None,coverage=train.coverage_report())
        write(directory/'GPU_completed.json',result);write(directory/'status.json',dict(status='completed',updates=16));results[arm]=result
        del runtime,opt;gc.collect();torch.cuda.empty_cache()
    write(BASE/'qualification_completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=p['identity_sha256'],arms=results,common_initial_trainables_sha256=initial,
        alignment_weight=calibration['alignment_weight'],new_rollouts=0,elapsed_seconds=time.monotonic()-started,
        main_training='not automatically launched; independent C0 after qualification review'))

if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/'qualification_failed.json',dict(status='failed',utc=now(),job_id=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()));raise
