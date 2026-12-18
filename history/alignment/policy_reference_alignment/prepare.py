"""Freeze both training contracts and check fresh capacity on a CPU allocation."""
import ast
import copy
import os
from pathlib import Path
from .common import BASE, ROOT, ARMS, read, write, sha, digest, done, storage_room


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE/'admission.json').exists()
    config=read(BASE/'CONFIG_LOCK.json')
    assert sha(BASE/'CONFIG_LOCK.json')=='4cea17fec64c3d6260f91395e035e81ad678f34e15d2ac75c483a125bb8c7965'
    done(read(BASE/'CPU_verified.json')['actual_CPU_job'])
    done('7286476')
    from native_kv_weight_followup.segments import checked
    original=checked()
    assert sha(config['original_schedule_plan'])==config['original_schedule_plan_sha256']
    assert len(original['schedule'])==5000
    assert [r['index'] for r in original['schedule']]==list(range(10000,15000))
    assert len({r['window']['episode_index'] for r in original['schedule']})==308
    assert len({r['reference']['key'] for r in original['schedule']})==4880
    # Compile actual source syntax without importing/initializing CUDA on login.
    for path in BASE.glob('*.py'):ast.parse(path.read_text())
    high=read(ROOT/'alignment/native_kv_weight_followup/training_gpu_completed.json')
    done(high['job']);point=read(high['path']);assert sha(high['path'])==high['sha256']
    assert point['step']==15000
    files=list(BASE.glob('*.py'))+list(BASE.glob('*.sbatch'))
    files += [BASE/'CONFIG_LOCK.json',BASE/'CPU_verified.json',
      ROOT/'alignment/c0_reference_primitive/reference.py',ROOT/'alignment/c0_reference_primitive/gpu_check/run.py',
      ROOT/'alignment/c0_reference_primitive/gpu_check/GPU_7286476/independently_verified.json']
    sources=dict(original['sources'])
    sources.update({str(path.relative_to(ROOT)):sha(path) for path in files})
    plans={}
    for arm in ARMS:
        p=copy.deepcopy(original);p.pop('identity_sha256');p.pop('segmentation',None)
        p.update(condition=arm,arms=list(ARMS),sources=sources,
          alignment_weight=config['conditions'][arm]['KV_alignment_weight'],reference_weight=1.,
          locked_config_sha256=sha(BASE/'CONFIG_LOCK.json'),
          anchor_gradient_probe_checkpoint=dict(checkpoint=point['checkpoint'],fingerprint=point['fingerprint'],
            checkpoint_plan=str(ROOT/'alignment/native_kv_weight_followup/segmented_plan.json')),
          first10_clean_train_windows_predeclared_for_gradient_probe=True)
        p['identity_sha256']=digest(p);write(BASE/'plans'/f'{arm}.json',p);plans[arm]=p['identity_sha256']
    with storage_room() as capacity:
        write(BASE/'admission.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],status='completed',plans=plans,
          capacity=capacity,configuration_locked_before_training=True,policy_updates=0,new_rollouts=0))
    print('PAIRED_REFERENCE_ALIGNMENT_ADMITTED',plans,flush=True)


if __name__=='__main__':main()
