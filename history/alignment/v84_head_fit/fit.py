"""Fixed 512-step clean-window fitting per independent C0 condition."""
from argparse import ArgumentParser
import json
import os
import time
import traceback
import numpy as np
import torch
from v33.common import allocation,write,now,sha
from v6.data import Windows
from v67_arps.utils import fingerprint,snapshot
from .core import BASE,ASSETS,build,plan,non_head_fingerprint
from .checkpoint import save,load
from .update import update,evaluate,coverage


def main():
    parser=ArgumentParser();parser.add_argument('--interface',required=True);parser.add_argument('--scope',required=True);args=parser.parse_args()
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=plan();gate=json.loads((BASE/'qualification_completed.json').read_text())
    assert gate['status']=='completed_GPU_CPU_verified' and gate['plan_sha256']==p['identity_sha256']
    assert gate['fresh_Runtime_nonzero_optimizer_replay_exact']
    assert json.loads((BASE/'pilot_admission.json').read_text())['plan_sha256']==p['identity_sha256'],'Explicit diagnostic pilot review required'
    condition=args.interface+'__'+args.scope
    assert condition in p['pilot_conditions']
    out=ASSETS/'pilot'/condition/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    local=BASE/'pilot_outputs'/(condition+'_'+os.environ['SLURM_JOB_ID']);local.mkdir(parents=True);snapshot(local,p)
    rt,opt=build(local,args.interface,args.scope,p)
    assert rt.teacher is None
    video0=fingerprint(rt.e.transformer);nonhead0=non_head_fingerprint(rt)
    assert video0==gate['initial_video_LoRA_sha256']
    if args.interface=='learned32':assert nonhead0==gate['initial_non_head_trainables_sha256']
    start=fingerprint(rt.model);head0=fingerprint(rt.model.action_model.native)
    train,val=Windows('train'),Windows('validation');rows=[];measurements=[];began=time.perf_counter()
    for count in range(p['pilot_updates']+1):
        if count in p['offline_checkpoints']:
            record=dict(step=count,train=evaluate(rt,train,p['train_indices'],args.interface),
                        validation=evaluate(rt,val,p['validation_indices'],args.interface))
            write(out/f'offline_{count:05d}.json',record);measurements.append(record)
        if count==p['pilot_updates']:break
        index=p['train_indices'][count%len(p['train_indices'])];item=train.get(index)
        assert item['key']==p['train_samples'][str(index)]['key']
        row=update(rt,item,count,opt,args.interface);rows.append(row)
        with (out/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if (count+1)%16==0:
            write(local/'status.json',dict(status='running',condition=condition,GPU_job=os.environ['SLURM_JOB_ID'],retained_updates=count+1))
            print(condition,'actual retained update',count+1,flush=True)
    assert start!=fingerprint(rt.model) and head0!=fingerprint(rt.model.action_model.native)
    # A terminal fitting diagnostic, not a main-training continuation checkpoint.
    # Preserve exact final FP32 trainables, but don't duplicate GBs of unused
    # optimizer moments for six terminal policies. Qualification stores moments.
    checkpoint=save(out/f'policy_{p["pilot_updates"]:05d}.pt',rt,opt,p['pilot_updates'],coverage(rows),p,include_optimizer=False)
    current=val.get(p['validation_indices'][0])['current'];a=rt.predict_action(current,901)
    expected_final=fingerprint(rt.model)
    stored=load(checkpoint['path'],rt,p,opt=None);assert stored['step']==p['pilot_updates'];del stored
    b=rt.predict_action(current,901)
    assert expected_final==fingerprint(rt.model) and np.array_equal(a,b)
    result=dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],GPU_name=torch.cuda.get_device_name(),
                plan_sha256=p['identity_sha256'],condition=condition,interface=args.interface,scope=args.scope,
                retained_updates=p['pilot_updates'],checkpoint=checkpoint,coverage=coverage(rows),
                initial_trainables_sha256=start,initial_head_sha256=head0,initial_video_LoRA_sha256=video0,
                initial_non_head_trainables_sha256=nonhead0,optimizer_group_settings=rt.initialization['optimizer_groups'],
                final_trainables_sha256=expected_final,terminal_restore_actions_exact=True,optimizer_exact_resume_available=False,
                offline_measurements=measurements,new_rollouts=0,auxiliary_alignment=False,
                original_video_objective_retained=True,old_trained_checkpoint_loaded=False,
                elapsed_seconds=time.perf_counter()-began,peak_allocated_bytes=torch.cuda.max_memory_allocated())
    write(out/'completed.json',result)
    write(BASE/('pilot_'+condition+'_GPU_completed.json'),dict(status='completed',results=str(out),source_sha256=sha(out/'completed.json'),plan_sha256=p['identity_sha256']))

if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/('pilot_failed_'+os.environ.get('SLURM_JOB_ID','unknown')+'.json'),dict(status='failed',utc=now(),GPU_job=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()));raise
