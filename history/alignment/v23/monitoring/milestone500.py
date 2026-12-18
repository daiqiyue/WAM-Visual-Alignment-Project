"""CPU raw first500 coverage and fixed validation point; no checkpoint selection."""
import datetime
import hashlib
import json
from pathlib import Path
from v23.common import HERE,ROOT,MODE,read,sha

def main():
    plan=read(HERE/'plan.json');out=HERE/'outputs'/plan['labels']['full']/MODE/'seed0'
    point=out/'validation_00500.json';checkpoint=out/'step_00500_locked.pt'
    assert point.is_file() and checkpoint.is_file(), 'Wait on original GPU job; never rerun'
    raw=(out/'updates.jsonl').read_bytes();end=raw.rfind(b'\n')+1;lines=raw[:end].splitlines(keepends=True)
    assert len(lines)>=500
    rows=[json.loads(s) for s in lines[:500]]
    parent=read(ROOT/'alignment/v21/training_plan.json')
    assert [r['sample'] for r in rows]==parent['training_sequence'][:500]
    val_root=ROOT/'alignment/v21/validation71'
    result=read(val_root/'outputs/new_memory/attempt0/GPU_result.json')
    assert read(val_root/'new_memory_admission.json')['passed']
    assert sha(result['metrics_path'])==result['metrics_sha256']
    val=read(result['metrics_path']);assert val['windows']==142 and val['episodes']==71
    validation={r['sample'].split(':')[0] for r in val['samples']}
    episodes={r['sample'].split(':')[0] for r in rows};assert not episodes & validation
    comparisons=[]
    for control,path in [('v21_uniform',ROOT/'alignment/v21/outputs/optical_background5000_attempt0'/MODE/'seed0'),
                         ('v22_global',ROOT/'alignment/v22/outputs/action_gradient_weighted5000_attempt0'/MODE/'seed0')]:
        previous=[json.loads(s) for s in (path/'updates.jsonl').read_text().splitlines()[:500]]
        fields=['sample','task_index','episode_index','augmentation']
        assert all(a[k]==b[k] for a,b in zip(rows,previous) for k in fields)
        assert all((a['video_loss'] is None)==(b['video_loss'] is None) for a,b in zip(rows,previous))
        old=read(path/'validation_00500.json');new=read(point)
        for metric,value in new.items():
            if metric.startswith('mean_'):
                comparisons.append(dict(control=control,metric=metric,control_value=old[metric],balanced_value=value,
                    difference_percent=100*(value/old[metric]-1) if old[metric] else None))
    weights=[w for row in rows for w in row['action_gradient_weights']]
    for w in weights:
        assert abs((w['current_external']+w['current_wrist'])/2-1)<3e-6
        assert abs((w['future_latent_external']+w['future_latent_wrist'])/2-1)<3e-6
    record=dict(kind='actual_first500_updates_and_fixed20_validation',checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        actual_logged_updates_at_capture=len(lines),prefix_updates=500,training_completed=False,
        unique_training_episodes=len(episodes),unique_training_windows=len({r['sample'] for r in rows}),
        validation_episodes=len(validation),validation_windows=142,train_validation_episode_overlap=False,
        actual_update_sequence_exact=True,matched_uniform_and_global_sample_augmentation_video_availability_exact=True,
        all4000_memory_weight_group_pairs_nominal_time_mass50_50=True,
        mean_groups={k:sum(w[k] for w in weights)/len(weights) for k in ['current_external','current_wrist','future_latent_external','future_latent_wrist']},
        actual_video_FM_updates=sum(r['video_loss'] is not None for r in rows),
        actual_complete_first500_bytes_sha256=hashlib.sha256(b''.join(lines[:500])).hexdigest(),
        validation500_path=str(point),validation500_sha256=sha(point),checkpoint500_exists=True,
        checkpoint500_restore='not separately measured; final5000 full restoration still required',
        contrasts=comparisons,
        scope='Fixed20 training-curve validation only;142 heldout data used here only to verify episode disjointness, not new model metrics. C0 pretraining includedlibero_all.',
        interpretation='500updates insufficient for convergence or control claims; moving teacher targets differ; training continues fixed5000 unchanged. No checkpoint selection or extension.',
        new_GPU_jobs=0,new_rollouts=0,goal_achieved=False)
    with (HERE/'monitoring/milestone00500.json').open('x') as f:f.write(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k!='contrasts'},indent=2))

if __name__=='__main__':main()
