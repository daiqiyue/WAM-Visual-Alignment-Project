"""Verify frozen-parameters motion supervisor and phase coverage after GPU allocation."""
from collections import Counter
from statistics import median
import sys

from v33.common import now,sha,write
from v166_clean_object_motion_readout.probe import slurm_done
from .preflight import BASE,PLAN,read


def audit(job):
    slurm_done(job); plan=read(PLAN);path=BASE/f'GPU_{job}'/'completed.json';r=read(path)
    assert r['plan']==plan['identity_sha256'] and r['job']==job and all(sha(p)==h for p,h in plan['sources'].items())
    assert r['validation_windows']==876 and r['max_prediction_delta']<=2e-6
    assert sha(r['frozen_readout'])==r['frozen_readout_sha256'] and r['weights_unchanged'] and r['training_updates']==r['rollouts']==0
    found=r['gradients']; assert len(found)==20 and Counter(v['moves'] for v in found)=={False:10,True:10}
    for g,ref in zip(found,plan['gradient_samples'],strict=True):
        assert g['window']==ref['window'] and g['window']['split']=='train' and g['moves']==ref['moves']
        assert g['direct_future_zero'] and min(g[k] for k in ('auxiliary_norm','video_lora_norm','action_to_aux_ratio'))>0
    assert r['calibration']==.15*median(v['action_to_aux_ratio'] for v in found)
    output=BASE/'verified.json';assert not output.exists()
    write(output,dict(utc=now(),job=job,source_sha256=sha(path),max_prediction_delta=r['max_prediction_delta'],
         calibration=r['calibration'],auxiliary_video_gradient_range=[min(g['video_lora_norm'] for g in found),max(g['video_lora_norm'] for g in found)],
         frozen_readout_sha256=r['frozen_readout_sha256'],n=len(found),training_updates=0,rollouts=0))


if __name__=='__main__':audit(sys.argv[1])
