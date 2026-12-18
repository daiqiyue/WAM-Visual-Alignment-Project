"""Read the actual 5000 milestone without training, inference, or selection."""
import datetime
import hashlib
import json
from pathlib import Path

from v23.common import HERE, MODE, ROOT, read, sha
from v21.training_common import completed


def main():
    step = 5000
    plan = read(HERE / 'plan.json')
    admission = read(HERE / 'full_admission.json')
    assert admission['passed'] and admission['actual_all336_optimizer_RNG_next_update_weights_restore_exact']
    CPU_elapsed = completed(admission['CPU_job'])
    directory = HERE / 'outputs' / plan['labels']['full'] / MODE / 'seed0'
    point_path = directory / 'validation_05000.json'
    checkpoint = directory / 'step_05000_locked.pt'
    assert point_path.is_file() and checkpoint.is_file()
    raw = (directory / 'updates.jsonl').read_bytes()
    lines = raw[:raw.rfind(b'\n') + 1].splitlines(keepends=True)
    assert len(lines) >= step
    rows = [json.loads(line) for line in lines[:step]]
    assert [r['sample'] for r in rows] == read(ROOT / 'alignment/v21/training_plan.json')['training_sequence'][:step]
    old_coverage = read(HERE / 'monitoring/milestone02000.json')
    assert old_coverage['all_qualified_training_windows_observed']
    val_result = read(ROOT / 'alignment/v21/validation71/outputs/new_memory/attempt0/GPU_result.json')
    assert read(ROOT / 'alignment/v21/validation71/new_memory_admission.json')['passed']
    assert sha(val_result['metrics_path']) == val_result['metrics_sha256']
    val = read(val_result['metrics_path'])
    val_episodes = {r['sample'].split(':')[0] for r in val['samples']}
    episodes = {r['sample'].split(':')[0] for r in rows}
    assert len(val_episodes) == 71 and not episodes & val_episodes
    new = read(point_path)
    assert new['windows'] == 20 and new['episodes'] == 10
    comparisons = []
    controls = [
        ('uniform', ROOT / 'alignment/v21/outputs/optical_background5000_attempt0' / MODE / 'seed0'),
        ('global', ROOT / 'alignment/v22/outputs/action_gradient_weighted5000_attempt0' / MODE / 'seed0'),
    ]
    for label, path in controls:
        old_rows = [json.loads(line) for line in (path / 'updates.jsonl').read_text().splitlines()[:step]]
        assert len(old_rows) == step
        assert all(a[k] == b[k] for a, b in zip(rows, old_rows) for k in ['sample', 'task_index', 'episode_index', 'augmentation'])
        assert all((a['video_loss'] is None) == (b['video_loss'] is None) for a, b in zip(rows, old_rows))
        old = read(path / 'validation_05000.json')
        assert [r['sample'] for r in new['samples']] == [r['sample'] for r in old['samples']]
        for metric, value in new.items():
            if metric.startswith('mean_'):
                comparisons.append(dict(control=label, metric=metric, value=value, control_value=old[metric],
                                        difference_percent=100 * (value / old[metric] - 1) if old[metric] else None))
    weights = [w for row in rows for w in row['action_gradient_weights']]
    assert len(weights) == step * 8
    for w in weights:
        assert abs((w['current_external'] + w['current_wrist']) / 2 - 1) < 3e-6
        assert abs((w['future_latent_external'] + w['future_latent_wrist']) / 2 - 1) < 3e-6
    result = dict(
        kind='actual5000_fixed20_validation_and_prefix_audit',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        actual_logged_updates_at_capture=len(lines), audited_prefix_updates=step,
        unique_training_episodes=len(episodes), unique_training_windows=len({r['sample'] for r in rows}),
        all_qualified_training_windows_observed=True, coverage_source=str(HERE / 'monitoring/milestone02000.json'),
        validation_episodes=71, validation_windows=142, episode_overlap=False,
        actual_sample_augmentation_and_video_availability_match_controls=True,
        actual_video_FM_updates=sum(r['video_loss'] is not None for r in rows),
        all40000_memory_time_group_pairs_mean1=True,
        source_first5000_bytes_sha256=hashlib.sha256(b''.join(lines[:step])).hexdigest(),
        validation_point_sha256=sha(point_path), contrasts=comparisons,
        checkpoint5000_exists=True, checkpoint5000_restore='GPU exact restoration and independent CPU terminal admission passed',
        full_admission=str(HERE / 'full_admission.json'), full_admission_sha256=sha(HERE / 'full_admission.json'),
        admission_CPU_completed_seconds=CPU_elapsed,
        validation_scope='Existing fixed20/10-episode measurements; old142 used only for disjointness, not new endpoint metrics',
        moving_teacher_MSE_cross_model_comparability=False,
        training_completed=True, new_GPU_jobs=0, new_rollouts=0, goal_achieved=False,
    )
    with (HERE / 'monitoring/milestone05000.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'contrasts'}, indent=2))
    for row in comparisons:
        if row['metric'] in ['mean_action_loss', 'mean_official_optical_action_loss', 'mean_background_action_loss', 'mean_photometric_action_loss', 'mean_video_loss', 'mean_alignment_loss']:
            print(json.dumps(row))


if __name__ == '__main__':
    main()
