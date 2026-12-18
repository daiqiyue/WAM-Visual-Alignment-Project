"""Execute the locked short-phase experiment with the same FP32 teacher on CPU."""

import os
from pathlib import Path
from statistics import median
import subprocess
import time

import numpy as np

from v33.common import now, sha, write
from v513_short_phase_teacher import probe as prior


HERE = Path(__file__).resolve().parent
V100_JOB = '7257943'


def run():
    import torch
    from transformers import VJEPA2Model, VJEPA2VideoProcessor
    from v6.data import Windows
    from v66_arps.teacher_fields import pool_video_tokens
    from v97_temporal_correspondence.objective import centered_unit
    from v506_paired_visual_readout.objective import readout_relation

    start = time.monotonic()
    job = os.environ['SLURM_JOB_ID']
    raw = subprocess.check_output(['scontrol','show','job','-o',job],text=True)
    fields = dict(field.split('=',1) for field in raw.split() if '=' in field)
    assert fields['JobState']=='RUNNING' and fields['Account']=='ece' and fields['Partition']=='ice-cpu'
    assert 'gres/gpu' not in fields['AllocTRES'] and not torch.cuda.is_available()
    hold = subprocess.check_output(['squeue','-h','-j',V100_JOB,'-o','%T %R'],text=True).strip()
    assert hold=='PENDING (JobHeldUser)',hold
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    torch.use_deterministic_algorithms(True)
    p = prior.checked()
    teacher_root = prior.ASSETS/'teacher'
    for f in prior.read(prior.TEACHER_RECEIPT)['files']:
        assert sha(teacher_root/f['name'])==f['sha256']
    model,info = VJEPA2Model.from_pretrained(teacher_root,local_files_only=True,torch_dtype=torch.float32,
                                            output_loading_info=True)
    assert all(not info.get(key) for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    model.eval().requires_grad_(False)
    assert all(v.device.type=='cpu' and v.dtype==torch.float32 for v in model.parameters())
    processor = VJEPA2VideoProcessor.from_pretrained(teacher_root,local_files_only=True)
    stats = prior.read(prior.ASSETS/'teacher_stats.json')
    assert stats['fitted_split']=='train'
    mean,std = (torch.tensor(stats[k],dtype=torch.float32) for k in ('mean','std'))
    archive = prior.read(prior.ARCHIVE)
    assert sha(archive['GPU_result'])==archive['GPU_result_sha256']
    refs = {r['index']:r for r in prior.read(archive['GPU_result'])['samples'] if r['split']=='validation'}
    data = Windows('validation')

    @torch.inference_mode()
    def feature(images,indices):
        clips = [images[cam][list(indices)] for cam in ('image','wrist_image')]
        x = processor(videos=clips,return_tensors='pt')['pixel_values_videos'].float()
        assert x.shape==(2,4,3,256,256) and x.device.type=='cpu'
        f = pool_video_tokens(model.get_vision_features(x),4,16,8).reshape(1,2,64,1024)
        return (f-mean)/std

    rows = []
    for item in p['samples']:
        episode = item['episode']
        _,images = data.episode(episode)
        assert data.spec(item['old_reference'])['episode_index']==episode
        ref = refs[item['old_reference']]
        assert ref['episode_index']==episode and sha(ref['relation_file'])==ref['relation_sha256']
        with np.load(ref['relation_file'],allow_pickle=False) as packet:
            expected = packet['teacher_repeat']
        t = item['old_frame']
        field = centered_unit(feature(images,[max(0,t+offset) for offset in p['cadence']]))
        error = float(np.abs((field@field.mT).numpy()-expected).max())
        assert np.isfinite(error) and error<=5e-4,error
        metrics = None
        if item['endpoints'] is not None:
            options = []
            for cadence in (p['cadence'],p['alternative']):
                targets = []
                for endpoint in item['endpoints']:
                    indices = [endpoint+offset for offset in cadence]
                    assert min(indices)>=0 and max(indices)==endpoint<item['close']
                    f = feature(images,indices)
                    targets.append(readout_relation(f,f)[0].numpy().astype(np.float64))
                options.append(np.stack(targets))
            base,offset = options
            delta = np.sqrt(np.square(base[1]-base[0]).mean(axis=(1,2)))
            jitter = np.sqrt(np.square(base-offset).mean(axis=(2,3))).max(axis=0)
            assert np.isfinite(delta).all() and np.isfinite(jitter).all()
            metrics = [dict(between=float(a),same_current_cadence_change=float(b),gap=float(a-b),
                            ratio=float(a/b) if b>1e-10 else None) for a,b in zip(delta,jitter,strict=True)]
        rows.append(dict(episode=episode,task=item['task'],endpoints=item['endpoints'],gram_max_error=error,views=metrics))
        print('SHORT_PHASE_TEACHER_CPU',episode,error,metrics,flush=True)
    scored = [row for row in rows if row['views'] is not None]
    assert len(scored)==sum(a['endpoints'] is not None for a in p['samples'])==8 and len(rows)==10
    summary = {}
    for n,camera in enumerate(('external','wrist')):
        scores = [r['views'][n] for r in scored]
        summary[camera] = dict(separated=sum(s['gap']>0 for s in scores),median_gap=median(s['gap'] for s in scores),
                               median_ratio=median(s['ratio'] for s in scores if s['ratio'] is not None))
    output = HERE/'verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),job=job,disposition='CPU fallback completed the original locked frozen-teacher contrast',
                      original_plan=p['identity_sha256'],source_sha256=sha(__file__),torch_version=torch.__version__,
                      summary=summary,rows=rows,duration_wall_seconds=time.monotonic()-start,optimizer_updates=0,
                      new_rollouts=0,plus_inputs=0,reference_gram_max_error=max(r['gram_max_error'] for r in rows)))
    print('SHORT_PHASE_TEACHER_CPU_VERIFIED',summary,flush=True)


if __name__=='__main__':
    run()
