"""Real frozen sample list and pixel-exact official preprocessing comparison."""
import json,os,time,hashlib
from pathlib import Path
import numpy as np
import torch
from transformers import VJEPA2VideoProcessor
from v33.common import ROOT,write,sha,now
from v6.data import Windows
from v66_arps.temporal import TargetTimeline
from v67_arps.common import ASSETS
from .preprocess import reconstruct_unique

BASE=Path(__file__).parent


def ah(x):return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');torch.set_num_threads(4)
    lock=ROOT/'alignment/v97_temporal_correspondence/plan.json';p=json.loads(lock.read_text())
    processor=VJEPA2VideoProcessor.from_pretrained(ASSETS/'teacher',local_files_only=True)
    timeline=TargetTimeline();rows=[]
    for split in ['train','validation']:
        data=Windows(split)
        for sample in p['samples'][split]:
            item=data.get(sample['index']);table,frames=data.episode(item['episode_index']);t=item['current_index']
            schedule=timeline.targets(t,len(table));endpoints=[t]
            for group in schedule['horizons']:endpoints.extend(group['endpoints'])
            clips=[frames[camera][list(timeline.causal_clip(end,len(table)))] for end in endpoints for camera in ['image','wrist_image']]
            state=torch.get_rng_state().clone()
            # Alternate order to avoid always favoring a warm second call.
            if len(rows)%2==0:
                tick=time.perf_counter();official=processor(videos=clips,return_tensors='pt')['pixel_values_videos'];oldsec=time.perf_counter()-tick
                tick=time.perf_counter();deduplicated,meta=reconstruct_unique(processor,frames,endpoints,timeline,len(table));newsec=time.perf_counter()-tick
            else:
                tick=time.perf_counter();deduplicated,meta=reconstruct_unique(processor,frames,endpoints,timeline,len(table));newsec=time.perf_counter()-tick
                tick=time.perf_counter();official=processor(videos=clips,return_tensors='pt')['pixel_values_videos'];oldsec=time.perf_counter()-tick
            assert torch.equal(state,torch.get_rng_state())
            exact=torch.equal(official,deduplicated)
            row=dict(split=split,index=sample['index'],sample=item['key'],episode=item['episode_index'],
                shape=list(official.shape),official_stride=list(official.stride()),new_stride=list(deduplicated.stride()),
                official_dtype=str(official.dtype),new_dtype=str(deduplicated.dtype),pixels_exact=exact,
                official_pixel_sha256=ah(official),new_pixel_sha256=ah(deduplicated),
                official_seconds=oldsec,deduplicated_seconds=newsec,metadata=meta)
            rows.append(row);write(BASE/'progress.json',dict(status='running',completed_windows=len(rows),rows=rows))
            assert exact and row['official_dtype']==row['new_dtype'] and row['official_stride']==row['new_stride'],row
            del official,deduplicated,clips
    result=dict(status='completed_CPU_preprocessing_pixel_exact_only',utc=now(),CPU_job=os.environ.get('SLURM_JOB_ID'),
        source_sample_lock_sha256=sha(lock),sources={str(p.relative_to(ROOT)):sha(p) for p in [BASE/'preprocess.py',BASE/'probe_cpu.py',ROOT/'alignment/v67_arps/teacher.py']},
        rows=rows,windows=len(rows),independent_train_episodes=20,independent_validation_episodes=10,
        official_total_preprocess_seconds=sum(r['official_seconds'] for r in rows),deduplicated_total_preprocess_seconds=sum(r['deduplicated_seconds'] for r in rows),
        scope='Only deterministic CPU target-preprocessing equivalence/timing; same official processor and same real frames. No teacher encoder/GPU/optimizer/rollout executed. Not a measured whole-training acceleration.',
        current_training_files_changed=False,adopted_in_current_training=False,teacher_encoder_equivalence='not run',new_training_updates=0,new_rollouts=0)
    write(BASE/'completed.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['rows','sources']},indent=2),flush=True)


if __name__=='__main__':main()
