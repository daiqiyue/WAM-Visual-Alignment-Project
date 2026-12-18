"""CPU-only paired4000-vs2000 comparison, keeping budgets and cohorts distinct."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
PARENT = BASE.parent
MODES = ['augmentation_only', 'memory_consistency']


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return list(csv.DictReader(path.open()))


def write_csv(path, data):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def main():
    old_plan = read(PARENT / 'evidence/control2000_plan.json')
    new_plan = read(BASE / 'evidence/control4000_plan.json')
    assert old_plan['cases'] == new_plan['cases']
    groups = [(2000, PARENT, 'control2000_attempt0'), (4000, BASE, 'control4000_attempt0')]
    records = []
    observations = {}
    sources = {}
    for step, base, label in groups:
        source = base / 'closedloop_by_case.csv'
        sources[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        data = rows(source)
        assert len(data) == 80
        for r in data:
            assert r['mode'] in MODES and int(r['checkpoint_step']) == step
            valid = r['status'] == 'completed'
            if valid:
                assert r['reset_RNG_action_trace_verified'] == 'True'
                folder = base / 'outputs' / label / r['mode'] / 'seed0' / r['suite'] / r['case_id']
                observations[step, r['mode'], r['case_id']] = dict(inputs=read(folder / 'first_input.json'),
                    state=np.load(folder / 'initial_sim_state.npy'), actions=np.load(folder / 'actions.npy')[:8])
            records.append(dict(step=step, mode=r['mode'], case_id=r['case_id'], task_index=r['task_index'],
                suite=r['suite'], category=r['category'], status=r['status'],
                success=r['success'] == 'True' if valid else None,
                checkpoint_sha256=r['checkpoint_sha256'], video=r['video'],
                source='reused completed2000' if step == 2000 else 'new4000 development'))
    lookup = {(r['step'], r['mode'], r['case_id']): r for r in records}
    pairs = []
    for mode in MODES:
        for case in new_plan['cases']:
            key = case['case_id']
            old = observations.get((2000, mode, key))
            new = observations.get((4000, mode, key))
            row = dict(mode=mode, case_id=key, task_index=case['task_index'], suite=case['suite'],
                category=case['category'], old2000_success=lookup[2000, mode, key]['success'],
                new4000_success=lookup[4000, mode, key]['success'], initial_physics_exact=None,
                initial_inputs_exact=None, first_chunk_action_RMS_difference=None, comparison=None)
            if old and new:
                row['initial_physics_exact'] = np.array_equal(old['state'], new['state'])
                row['initial_inputs_exact'] = old['inputs'] == new['inputs']
                assert row['initial_physics_exact'] and row['initial_inputs_exact']
                row['first_chunk_action_RMS_difference'] = float(np.sqrt(np.mean((old['actions'] - new['actions']) ** 2)))
                a, b = row['old2000_success'], row['new4000_success']
                row['comparison'] = 'gain' if b and not a else 'loss' if a and not b else 'both_success' if a else 'both_failure'
            pairs.append(row)
    summaries = []
    for step, _, _ in groups:
        for mode in MODES:
            for group in ['clean', 'plus', 'Light Conditions', 'Background Textures', 'Sensor Noise']:
                chosen = [r for r in records if r['step'] == step and r['mode'] == mode
                          and (r['suite'] == group if group in ['clean', 'plus'] else r['category'] == group)]
                valid = [r for r in chosen if r['status'] == 'completed']
                successes = sum(r['success'] for r in valid) if valid else None
                summaries.append(dict(step=step, mode=mode, group=group, completed=len(valid), planned=len(chosen),
                    successes=successes, success_rate=successes / len(valid) if valid else None))
    write_csv(BASE / 'stage_comparison_by_case.csv', records)
    write_csv(BASE / 'stage_comparison_pairs.csv', pairs)
    write_csv(BASE / 'stage_success_summary.csv', summaries)
    complete = all(r['status'] == 'completed' for r in records)
    result = dict(status='completed' if complete else 'partial', reused2000_trials=80,
                  new4000_trials=sum(r['step'] == 4000 and r['status'] == 'completed' for r in records),
                  verified_cross_stage_pairs=sum(r['initial_physics_exact'] is True for r in pairs), expected_pairs=80,
                  no_new_rollouts_from_analysis=True, source_hashes=sources,
                  interpretation='Within4000 compares added alignment at matched budget.2000-vs4000 changes training budget; do not attribute its effect to alignment alone.')
    (BASE / 'evidence/stage_comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Paired2000-vs4000 development comparison', '', f'State:{result["status"]}. Reuses80 old trials; no policy rerun from this analysis.', '',
             'Within4000 isolates the added loss. Cross-budget changes include extra training; not fullLIBERO-Plus or independent final evaluation.', '',
             '|Step|Model|Clean|OOD|Lighting|Background|Sensor|', '|---:|---|---:|---:|---:|---:|---:|']
    for step, _, _ in groups:
        for mode in MODES:
            values = []
            for group in ['clean', 'plus', 'Light Conditions', 'Background Textures', 'Sensor Noise']:
                r = next(x for x in summaries if x['step'] == step and x['mode'] == mode and x['group'] == group)
                values.append('unavailable' if r['successes'] is None else f'{r["successes"]}/{r["completed"]}')
            lines.append(f'|{step}|{mode}|' + '|'.join(values) + '|')
    lines += ['', 'All cross-budget outcome flips (both directions):', '']
    for r in pairs:
        if r['comparison'] in ['gain', 'loss']:
            lines.append(f'- {r["mode"]}: {r["case_id"]}, {r["comparison"]}.')
    lines += ['', 'Only starting states/inputs and RNG rules are paired; later trajectories may diverge. No human failure annotation is fabricated.']
    (BASE / 'stage_comparison.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(status=result['status'], new4000_trials=result['new4000_trials'], verified_cross_stage_pairs=result['verified_cross_stage_pairs'])))


if __name__ == '__main__':
    main()
