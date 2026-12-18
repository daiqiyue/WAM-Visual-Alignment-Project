"""Check the real six-task video gradient records independently."""
from statistics import median
import sys

from v33.common import now,sha,write
from v166_clean_object_motion_readout.probe import slurm_done
from .qualify import BASE,PLAN,read


def check(job):
    slurm_done(job);p=read(PLAN);f=BASE/f'GPU_{job}'/'completed.json';r=read(f)
    assert all(sha(f)==h for f,h in p['source_sha256'].items()) and r['plan']==p['identity_sha256'] and r['job']==job
    assert r['weights_unchanged'] and r['training_updates']==r['new_rollouts']==0
    grads=r['gradients']; assert len(grads)==6 and [x['window'] for x in grads]==[x['window'] for x in p['gradient_windows']]
    assert all(x['direct_wrist_only'] and x['video_lora_norm']>0 for x in grads)
    assert r['calibration']==.15*median(x['action_to_aux_ratio'] for x in grads)
    write(BASE/'verified.json',dict(utc=now(),job=job,audit_source_sha256=sha(f),samples=len(grads),calibration=r['calibration'],
          direct_wrist_only=True,video_lora_range=[min(x['video_lora_norm'] for x in grads),max(x['video_lora_norm'] for x in grads)],
          training_updates=0,new_rollouts=0))


if __name__=='__main__':check(sys.argv[1])
