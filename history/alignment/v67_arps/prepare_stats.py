"""Actual pretrained four-frame teacher check and train-only streaming channel moments."""
import json,os
import torch
from v6.data import Windows
from v6.checkpoint import rng
from v34.verify_training import same_values
from v66_arps.teacher_fields import pool_video_tokens
from v34 import safe_storage
from .teacher import Teacher
from .common import BASE,ASSETS,ROOT,allocation,digest,now,sha,write

def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    identity=json.loads((BASE/'stats_plan.json').read_text())
    for name,h in identity['sources'].items():assert sha(ROOT/name)==h,name
    safe_storage.BASE=BASE;safe_storage.storage_check(200_000_000)
    teacher=Teacher(standardized=False);train=Windows('train');sums=torch.zeros(1024,dtype=torch.float64);squares=sums.clone();count=0;episodes=set();windows=[]
    for index in identity['indices']:
        item=train.get(index);saved=rng();current,future,valid,meta=teacher.raw(item,train);assert same_values(saved,rng())
        if index==0:
            pixels=teacher.last_pixels
            gpu=teacher.encode(pixels.cuda()).detach().cpu()
            teacher.model.encoder.cpu()
            with torch.no_grad():cpu=teacher.model.get_vision_features(pixels)
            relative=float((gpu-cpu).square().mean().sqrt()/cpu.square().mean().sqrt().clamp_min(1e-8))
            assert relative<1e-3,relative
            teacher.model.encoder.cuda()
            write(BASE/'pretrained_teacher_interface.json',dict(status='completed',GPU_job=os.environ['SLURM_JOB_ID'],
                native_teacher_shape=list(gpu.shape),real_frames_per_clip=4,CPU_GPU_relative_RMS=relative,
                strict_learned_weights=True,load_info=teacher.load_info,teacher_RNG_unchanged=True,
                current_clip=meta['current_clip'],source='firstfixedcleantrainwindow, bothcameras',new_policy_updates=0))
        fields=[current]+[future[:,h] for h in range(2) if bool(valid[0,h])]
        for field in fields:
            x=field.double().reshape(-1,1024);sums+=x.sum(0);squares+=x.square().sum(0);count+=len(x)
        episodes.add(item['episode_index']);windows.append(item['key'])
        if (index+1)%32==0:write(BASE/'stats_status.json',dict(status='running',windows=index+1,episodes=len(episodes),cost=teacher.cost()))
    assert len(episodes)==308
    mean=sums/count;std=(squares/count-mean.square()).clamp_min(0).sqrt().clamp_min(1e-3)
    value=dict(fitted_split='train',indices=identity['indices'],windows=windows,unique_episodes=len(episodes),
        feature_positions=count,independent_demonstrations=len(episodes),mean=mean.tolist(),std=std.tolist(),floor=1e-3,
        current_and_complete_future_groups=True,teacher_revision='b3c1679b7c34d3255ef3547f27c7b226aefab26f')
    target=ASSETS/'teacher_stats.json';assert not target.exists();write(target,value)
    write(BASE/'stats_completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        stats_sha256=sha(target),stats=str(target),train_windows=len(windows),train_episodes=len(episodes),
        teacher_cost=teacher.cost(),new_policy_updates=0,new_rollouts=0))
    print('Verified actual pretrained teacher and train-only statistics',len(windows),len(episodes),flush=True)
if __name__=='__main__':main()
