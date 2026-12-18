"""Compare existing fixed validation windows at equal committed update counts."""
import csv
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
PARENT = BASE.parent
MODES = ['augmentation_only', 'memory_consistency']
METRICS = ['action_loss', 'augmented_action_loss', 'alignment_loss']


def main():
    mapping = {int(r['dataset_task_index']): r for r in
               csv.DictReader((PARENT.parent / 'v8' / 'task_index_mapping.csv').open())}
    summary, tasks, availability, sources = [], [], [], {}
    for step in [0, 1000, 2000]:
        label = 'full_data2000_attempt0' if step <= 2000 else 'continuation4000_attempt0'
        paths = [PARENT / 'outputs' / label / mode / 'seed0' /
                 f'validation_{step:05d}.json' for mode in MODES]
        present = [p.exists() for p in paths]
        availability.append(dict(step=step, paired=all(present),
                                 present=dict(zip(MODES, present))))
        if not all(present):
            continue
        data = []
        for path in paths:
            blob = path.read_bytes()
            sources[str(path)] = hashlib.sha256(blob).hexdigest()
            item = json.loads(blob)
            assert item['windows'] == 20 and item['episodes'] == 10
            assert len(item['samples']) == 20
            assert all(math.isfinite(r[k]) for r in item['samples'] for k in METRICS)
            assert len({r['sample'] for r in item['samples']}) == 20
            for metric in METRICS:
                mean = sum(r[metric] for r in item['samples']) / 20
                assert math.isclose(mean, item['mean_' + metric], rel_tol=1e-12)
            data.append(item)
        assert [(r['sample'], r['task_index']) for r in data[0]['samples']] == [
            (r['sample'], r['task_index']) for r in data[1]['samples']]
        assert [r['augmentation'] for r in data[0]['samples']] == [r['augmentation'] for r in data[1]['samples']]
        for metric in METRICS:
            count = 0
            for task in range(10):
                values = []
                for item in data:
                    selected = [r for r in item['samples'] if r['task_index'] == task]
                    assert len(selected) == 2
                    assert len({r['sample'].split(':')[0] for r in selected}) == 1
                    values.append(sum(r[metric] for r in selected) / 2)
                count += values[1] < values[0]
                tasks.append(dict(step=step, metric=metric, dataset_task_index=task,
                    benchmark_task_index=int(mapping[task]['benchmark_task_index']),
                    instruction=mapping[task]['instruction'], control=values[0],
                    consistency=values[1], difference=values[1] - values[0]))
            a, b = [item['mean_' + metric] for item in data]
            summary.append(dict(step=step, metric=metric, control=a, consistency=b,
                difference=b-a, difference_percent=100*(b/a-1),
                lower_loss_task_episodes=count, task_episodes=10, windows=20))
    assert summary
    for name, rows in [('paired_validation_summary.csv', summary),
                       ('paired_validation_by_task.csv', tasks)]:
        with (BASE / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    evidence = dict(status='partial' if not all(r['paired'] for r in availability)
                    else 'completed_all_predeclared_points',
                    availability=availability, source_sha256=sources,
                    sample_identity_and_order_matched=True,
                    no_interpolation=True, new_training=0, new_rollouts=0)
    (BASE / 'evidence/paired_validation.json').write_text(json.dumps(evidence, indent=2)+'\n')
    lines = ['# Equal-budget validation comparisons', '',
        'CPU arithmetic on existing raw measurements. Same20 windows/10 episode-disjoint episodes;',
        'sample identities and order are checked for each matched step. Missing steps are not ranked.', '',
        '|Step|Metric|Control|Consistency|Difference|Lower-loss task episodes|',
        '|---:|---|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"|{r['step']}|{r['metric']}|{r['control']:.8f}|{r['consistency']:.8f}|"
                     f"{r['difference_percent']:+.2f}%|{r['lower_loss_task_episodes']}/10|")
    lines += ['', 'Availability of predeclared points:', '']
    for r in availability:
        lines.append(f"- {r['step']}: " + ('paired measurements available' if r['paired']
                      else 'matching pair unavailable; no imputation'))
    lines += ['', 'Memory relativeMSE uses each model\'s own detached clean-student target;',
        'these are not common frozen semantic targets. A lower discrepancy alone establishes neither',
        'better semantics nor useful control. No cross-teacher ranking, significance claim, plateau,',
        'or closed-loop benefit is inferred. Checkpoints and case lists are not selected by this analysis.',
        'Dataset task indices are explicitly mapped to benchmark indices in the companion CSV.']
    (BASE / 'paired_validation.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=evidence['status'], paired_steps=[r['step'] for r in
                     availability if r['paired']], new_training=0, new_rollouts=0)))


if __name__ == '__main__':
    main()
