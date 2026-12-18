"""CPU-only prefix audit after the first retained500 and raw validation exist."""
import csv
import datetime
import json
import math
from pathlib import Path
from v24.common import HERE, ROOT, MODE, read, sha


def main():
    plan=read(HERE/'plan.json');step=500
    out=HERE/'outputs'/plan['labels']['full']/MODE/'seed0'
    validation=read(out/'validation_00500.json')
    checkpoint=out/'step_00500_locked.pt';assert checkpoint.is_file()
    prefix=(out/'updates.jsonl').read_text().splitlines()[:step]
    rows=[json.loads(x) for x in prefix]
    assert len(rows)==step and [r['step'] for r in rows]==list(range(1,step+1))
    controls=ROOT/'alignment/v21/outputs/optical_background5000_attempt0'
    fields=['sample','augmentation']
    for mode in ['native_official_aug','native_official_memory']:
        reference=[json.loads(x) for x in (controls/mode/'seed0/updates.jsonl').read_text().splitlines()[:step]]
        assert len(reference)==step
        assert all(a[k]==b[k] for a,b in zip(rows,reference) for k in fields)
        assert all((a['video_loss'] is None)==(b['video_loss'] is None) for a,b in zip(rows,reference))
    assert all(r['alignment_weight']==.1 and r['velocity_weight']==.5 for r in rows)
    for row in rows:
        for key in ['action_loss','alignment_loss','velocity_consistency_loss','grad_norm','video_loss']:
            assert row[key] is None or (math.isfinite(row[key]) and row[key]>=0),(row['step'],key)
    branches={b:sum(r['augmentation']['branch']==b for r in rows) for b in sorted({r['augmentation']['branch'] for r in rows})}
    values={}
    for mode,label in [('native_official_aug','Background augmentation'),('native_official_memory','Uniform Memory')]:
        value=read(controls/mode/'seed0/validation_00500.json')
        values[label]={k:value[k] for k in ['mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss','mean_video_loss']}
    values['Velocity + Memory']={k:validation[k] for k in ['mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss','mean_video_loss']}
    result=dict(state='actual_first500_prefix_CPU_audited_not_full_admission',checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        actual_step=500,training_plan_sha256=plan['identity_sha256'],
        analysis_source_sha256=sha(Path(__file__).resolve()),
        actual500_prefix_sha256=__import__('hashlib').sha256(('\n'.join(prefix)+'\n').encode()).hexdigest(),
        all500_samples_augmentation_and_video_availability_exact_vs_both_controls=True,
        observed_training_episodes=len({(r['task_index'],r['episode_index']) for r in rows}),
        observed_training_windows=len({r['sample'] for r in rows}),task_count=len({r['task_index'] for r in rows}),
        branches=branches,video_FM_updates=sum(r['video_loss'] is not None for r in rows),
        clipped_updates=sum(r['grad_norm']>1 for r in rows),
        checkpoint=str(checkpoint),shared_checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),
        checkpoint_restoration_at500='not separately tested; full restoration pending,16-step smoke passed',
        validation_fixed20_comparison=values,
        new_model_velocity_validation={k:v for k,v in validation.items() if k.startswith('mean_') and k.endswith('_velocity_consistency')},
        new_valid_rollouts=0,OOD_benefit=None,goal_achieved=False,
        next='Continue unchanged to prelocked5000; this intermediate point is not used for checkpoint or coefficient selection')
    target=HERE/'monitoring/first500.json';assert not target.exists()
    with target.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    with (HERE/'monitoring/first500_validation.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['setting']+list(values['Velocity + Memory']))
        writer.writeheader();writer.writerows(dict(setting=k,**v) for k,v in values.items())
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
