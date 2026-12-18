import datetime
import os
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .common import HERE, SETTINGS, read, sha, completed, write_new
from .full_common import full_gate


def csv_file(path, rows):
    import csv
    with path.open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    result = dict(passed=False, state='running_CPU_phase_report', CPU_job=os.environ['SLURM_JOB_ID'])
    try:
        plan, full, qualification = full_gate()
        submitted = read(HERE / 'evidence/full_submission.json')
        seconds = {setting: completed(job) for setting, job in submitted['jobs'].items()}
        for setting in SETTINGS:
            proof = read(HERE / 'evidence' / (setting + '_job.json'))
            assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
            assert proof['completed_case_ids'] == [c['id'] for c in plan['cases'] if c['setting'] == setting]
        outputs = {}; goals = []; objects = []; files = {}
        for case in plan['cases']:
            path = HERE / 'outputs' / case['setting'] / case['case_id'] / 'result.json'
            s = read(path)
            assert s['state'] == 'completed_CPU_saved_command_replay' and s['plan_sha256'] == plan['identity_sha256']
            assert s['original_outcome_exact'] and s['initial_physics_and_proprio_exact']
            assert s['all_metric_captures_cached_physics_and_RNG_unchanged']
            assert not s['camera_render_context_created'] and not s['CUDA_initialized']
            assert sha(s['arrays']) == s['arrays_sha256']
            if case['reference']:
                assert s['reference_states_checked'] == 521 and s['all_reference_states_exact']
            outputs[case['id']] = s; files[str(path)] = sha(path)
            for i, goal in enumerate(s['goals']):
                goals.append(dict(setting=case['setting'], task_index=case['task_index'], case_id=case['case_id'],
                    category=case['category'], source_success=case['success'], goal_index=i,
                    goal=str(goal['goal']), initial=goal['initial'], final=goal['final'], ever=goal['ever'],
                    first_true_step=goal['first_true_step'], last_true_step=goal['last_true_step'],
                    false_to_true_steps=str(goal['false_to_true_steps']), true_to_false_steps=str(goal['true_to_false_steps'])))
            for obj in s['objects']:
                objects.append(dict(setting=case['setting'], task_index=case['task_index'], case_id=case['case_id'],
                    category=case['category'], source_success=case['success'], **obj))
        assert len(outputs) == 24
        csv_file(HERE / 'evidence/all_original_goal_predicates.csv', goals)
        csv_file(HERE / 'evidence/all_contact_distance_lift_proxies.csv', objects)
        figures = []
        for task in plan['tasks']:
            selected = [c for c in plan['cases'] if c['task_index'] == task]
            prototype = next(outputs[c['id']] for c in selected)
            definitions = [x['goal'] for x in prototype['goals']]
            fig, axes = plt.subplots(len(definitions), 1, figsize=(11, 1.8 * len(definitions) + 1.5), squeeze=False)
            row_order = [(s, domain) for s in SETTINGS for domain in ['clean', 'plus']]
            for index, definition in enumerate(definitions):
                image = np.full((8, 521), np.nan)
                stop = []
                for row, (setting, domain) in enumerate(row_order):
                    case = next(c for c in selected if c['setting'] == setting and c['suite'] == domain)
                    s = outputs[case['id']]
                    assert [x['goal'] for x in s['goals']] == definitions
                    with np.load(s['arrays'], allow_pickle=False) as f:
                        values = f['goals'][:, index].astype(float)
                    image[row, :len(values)] = values
                    stop.append(len(values) - 1)
                ax = axes[index, 0]
                cmap = plt.get_cmap('RdYlGn', 2).copy(); cmap.set_bad('#e5e5e5')
                ax.imshow(image, interpolation='nearest', aspect='auto', cmap=cmap, vmin=0, vmax=1,
                          extent=[-.5, 520.5, 7.5, -.5])
                ax.scatter(stop, range(8), marker='|', color='black', s=35)
                ax.set_yticks(range(8), [s.replace('_', ' ') + (' clean' if d == 'clean' else ' BG') for s, d in row_order], fontsize=8)
                ax.set_title(str(definition), fontsize=9); ax.set_xlim(0, 520)
                ax.set_xticks([0, 64, 128, 192, 256, 384, 520]); ax.set_xlabel('Executed step (0 = post-warmup initial state)')
            fig.suptitle(f'Task{task}: original goal predicates in saved-command CPU replay\nGreen=true, red=false, gray=after recorded termination; no new policy trial', fontsize=11)
            fig.tight_layout(rect=(0, 0, 1, .93))
            for suffix in ['png', 'pdf']:
                path = HERE / 'evidence' / f'task{task:02d}_goal_timeline.{suffix}'
                fig.savefig(path, dpi=160, bbox_inches='tight')
                figures.append(dict(path=str(path.resolve()), sha256=sha(path)))
            plt.close(fig)
        full_gate()
        result.update(passed=True, state='completed_CPU_saved_command_phase_diagnostic',
            completed_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            replay_plan_sha256=plan['identity_sha256'], full_source_plan_sha256=full['identity_sha256'],
            unique_existing_command_replays=24, qualification_reused=3, remaining_replays=21,
            exact_historical_reference_states=1563, exact_initial_and_terminal_cases=24,
            all_metrics_physics_cache_and_RNG_unchanged=True, new_policy_calls=0,
            new_policy_trials=0, new_training_updates=0, new_GPU_jobs=0, new_success_rate=None,
            allocated_main_CPU_core_seconds=sum(seconds.values()), per_setting_CPU_seconds=seconds,
            qualification_CPU_seconds=qualification['replay_allocated_seconds'],
            source_result_sha256=files, figures=figures, actual_AI_views=0, human_reviews=0,
            goal_achieved=False, formal_or_reserved=False,
            limits='Only three exposed-development background tasks and matching clean sequences. Goal booleans are original task predicates; contact/distance/lift are proxies. No new policy is run or scored. Original intermediate states unavailable except three old Memory BG references; only applicable exact checks claimed.')
        print({k: v for k, v in result.items() if k not in ['source_result_sha256', 'figures']}, flush=True)
    except Exception:
        result.update(state='failed_CPU_phase_report', error=traceback.format_exc())
        raise
    finally:
        write_new(HERE / 'evidence/full_admission.json', result)


if __name__ == '__main__':
    main()
