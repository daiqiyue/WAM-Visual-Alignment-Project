"""Resolve a frozen-teacher reference mismatch using one original clean window."""

import os
from pathlib import Path
import time

import numpy as np

from v33.common import now, sha, write
from v513_short_phase_teacher.probe import ARCHIVE, ASSETS, TEACHER_RECEIPT, checked, read


HERE = Path(__file__).resolve().parent


def run():
    import torch
    from transformers import VJEPA2Model, VJEPA2VideoProcessor
    from v6.data import Windows
    from v66_arps.teacher_fields import pool_video_tokens
    from v66_arps.temporal import TargetTimeline
    from v97_temporal_correspondence.objective import centered_unit

    assert os.environ['SLURM_JOB_PARTITION']=='ice-cpu' and not torch.cuda.is_available()
    started = time.monotonic()
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    torch.use_deterministic_algorithms(True)
    plan = checked()
    item = plan['samples'][0]
    assert item['episode']==33 and item['old_frame']==64
    for f in read(TEACHER_RECEIPT)['files']:
        assert sha(ASSETS/'teacher'/f['name'])==f['sha256']
    model,info = VJEPA2Model.from_pretrained(ASSETS/'teacher',local_files_only=True,torch_dtype=torch.float32,output_loading_info=True)
    assert all(not info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    model.eval().requires_grad_(False)
    processor = VJEPA2VideoProcessor.from_pretrained(ASSETS/'teacher',local_files_only=True)
    stats = read(ASSETS/'teacher_stats.json')
    mean,std = (torch.tensor(stats[k],dtype=torch.float32) for k in ('mean','std'))
    data = Windows('validation')
    table,images = data.episode(item['episode'])
    timeline = TargetTimeline()
    p = read(ARCHIVE)
    assert sha(p['GPU_result'])==p['GPU_result_sha256']
    reference = next(r for r in read(p['GPU_result'])['samples'] if r['split']=='validation' and r['index']==0)
    assert sha(reference['relation_file'])==reference['relation_sha256']
    assert reference['teacher_metadata']['current_clip']==[52,56,60,64]
    with np.load(reference['relation_file'],allow_pickle=False) as d:
        target = torch.from_numpy(d['teacher_repeat'])
    schedule = timeline.targets(64,len(table))
    ends = [64]+[e for group in schedule['horizons'] for e in group['endpoints']]
    assert ends==reference['teacher_metadata']['endpoints']
    clips = [images[c][list(timeline.causal_clip(t,len(table)))] for t in ends for c in ('image','wrist_image')]
    batch = processor(videos=clips,return_tensors='pt')['pixel_values_videos'].float()
    single = processor(videos=clips[:2],return_tensors='pt')['pixel_values_videos'].float()
    assert single.shape==(2,4,3,256,256) and batch.shape==(18,4,3,256,256)
    print('TEACHER_REFERENCE_PREPARED',float((single-batch[:2]).abs().max()),model.config._attn_implementation,flush=True)

    def gram(f):
        u = centered_unit(f)
        return u@u.mT

    measures,grams = {},{}

    @torch.inference_mode()
    def evaluate(name,pixels):
        begin = time.monotonic()
        out = model.get_vision_features(pixels)
        raw = pool_video_tokens(out,4,16,8).reshape(-1,2,64,1024)[0:1]
        fields = {'standard':(raw-mean)/std,'raw':raw,'double_standard':((raw-mean)/std-mean)/std}
        values = {}
        for kind,value in fields.items():
            g = gram(value)
            values[kind] = dict(max_error=float((g-target).abs().max()),rms_error=float((g-target).square().mean().sqrt()))
        g = gram(fields['standard'])
        grams[name] = g
        measures[name] = dict(reference=values,seconds=time.monotonic()-begin,
                              tensor_shape=list(out.shape),encoder_dtype=str(out.dtype),attention=model.config._attn_implementation)
        print('TEACHER_REFERENCE_VARIANT',name,measures[name],flush=True)

    evaluate('separate_current_default',single)
    evaluate('original_batch18_default',batch)
    model.set_attn_implementation('eager')
    evaluate('separate_current_eager',single)
    paired = {name:float((g-grams['separate_current_default']).abs().max()) for name,g in grams.items()}
    result = HERE/f"result_{os.environ['SLURM_JOB_ID']}.json"
    assert not result.exists()
    write(result,dict(utc=now(),job=os.environ['SLURM_JOB_ID'],original_plan=plan['identity_sha256'],
                      reference=reference['relation_file'],reference_sha256=reference['relation_sha256'],
                      preprocessing_current_max_error=float((single-batch[:2]).abs().max()),
                      batch_and_attention_change=paired,measurements=measures,wall_seconds=time.monotonic()-started,
                      optimizer_updates=0,new_rollouts=0,plus_inputs=0))


if __name__=='__main__':
    run()
