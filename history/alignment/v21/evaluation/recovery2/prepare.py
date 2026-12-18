"""All80 start audit, select ALL input mismatches without consulting success."""
import ast
import datetime
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from v21.training_common import completed
from .common import HERE, ROOT, read, sha, digest, source_gate, selected_plan, shard_out


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    training, evaluation = source_gate()
    selected = selected_plan()
    r1 = read(HERE.parent / 'recovery1/plan.json')
    jobs = read(HERE.parent / 'recovery1/jobs.json')['jobs']
    for mode, shard in [('native_official_aug', 3), ('native_official_memory', 0)]:
        job = jobs[mode][str(shard)]['GPU']
        text = (HERE.parent / f'recovery1/jobs/control-{job}.log').read_text()
        assert 'first_input_snapshot' in text and 'AssertionError' in text
        status = read(shard_out(mode, shard) / 'status.json')
        assert status['status'] == 'completed' and status['completed_trials'] == 10
    rows, mismatches, preserved = [], [], []
    for mode in ['native_official_aug', 'native_official_memory']:
        for case in selected['cases']:
            shard = next(i for i, s in enumerate(evaluation['shards']) if case['case_id'] in s['case_ids'])
            folder = shard_out(mode, shard) / case['suite'] / case['case_id']
            reference = ROOT / 'alignment/v16/outputs/native_eval5000_attempt0' / mode / 'seed0' / case['suite'] / case['case_id']
            assert read(folder / 'metadata.json')['status'] == 'completed'
            first, expected = read(folder / 'first_input.json'), read(reference / 'first_input.json')
            assert first['proprio_sha256'] == expected['proprio_sha256'] and first['instruction'] == expected['instruction']
            assert np.array_equal(np.load(folder / 'initial_sim_state.npy'), np.load(reference / 'initial_sim_state.npy'))
            row = dict(mode=mode, shard=shard, case_id=case['case_id'], suite=case['suite'],
                original_case_directory=str(folder), reference_case_directory=str(reference),
                initial_physics_exact=True, input_exact=first == expected,
                mismatching_fields=[k for k in first if first[k] != expected[k]])
            rows.append(row)
            if not row['input_exact']:
                mismatches.append(row)
            for name in ['metadata.json', 'first_input.json', 'initial_sim_state.npy', 'reset.json',
                         'actions.npy', 'action_trace.jsonl', 'simulator_rollout.mp4']:
                f = folder / name
                preserved.append(dict(path=str(f), sha256=sha(f)))
    assert len(rows) == 80 and len(mismatches) == 2
    assert {(r['mode'], r['case_id']) for r in mismatches} == {
        ('native_official_aug', 'clean_case003'), ('native_official_memory', 'clean_case000')}
    assert all(set(r['mismatching_fields']) == {'image_sha256', 'wrist_sha256'} for r in mismatches)
    for slot in r1['slots']:
        for item in slot['incomplete_cases']:
            case = next(c for c in selected['cases'] if c['case_id'] == item['case_id'])
            actual = shard_out(slot['mode'], slot['shard']) / case['suite'] / case['case_id']
            reference = ROOT / 'alignment/v16/outputs/native_eval5000_attempt0' / slot['mode'] / 'seed0' / case['suite'] / case['case_id']
            assert read(actual / 'first_input.json') == read(reference / 'first_input.json')
    sources = {}
    paths = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch'))
    paths += [HERE.parent / 'source_plan.json', HERE.parent / 'binding.json', HERE.parent / 'jobs.json',
              HERE.parent / 'recovery1/plan.json', HERE.parent / 'recovery1/jobs.json',
              ROOT / 'alignment/v21/diagnostics/all_case_videos/plan.json',
              ROOT / 'alignment/v21/diagnostics/all_case_videos/extract.py',
              HERE.parent / 'recovery1/decoded_frame_diagnosis.json']
    for slot in r1['slots']:
        job = jobs[slot['mode']][str(slot['shard'])]['GPU']
        paths.append(HERE.parent / f'recovery1/jobs/control-{job}.log')
        paths.append(shard_out(slot['mode'], slot['shard']) / 'status.json')
    for path in paths:
        if path.suffix == '.py': ast.parse(path.read_text(), filename=str(path))
        if path.suffix == '.sbatch': subprocess.run(['bash', '-n', str(path)], check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    plan = dict(state='frozen_all_mismatches_only_canonical_start_correction',
        created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'], evaluation_source_sha256=evaluation['identity_sha256'],
        original80_completed_start_audit=rows, original_canonical_starts=78, noncanonical_completed_starts=2,
        selection='ALL first-RGB mismatches vs locked original v16 references, independent of success; no outcome field consulted',
        slots=mismatches, preserved_artifacts=preserved, new_trials=2, maximum_attempts_per_case=1,
        old_noncanonical_records='Preserved byte-exact; reported separately, never silently overwritten or called policy failures',
        two_R1_failed_jobs='Native trials completed, but correct strict postcheck rejected differing original partial RGB; no training/policy error inferred',
        original_partial_replay='Same physical state and proprio, RGB differed; zero equal action prefixes. Cannot claim identical RGB/noise trajectory replay.',
        rendering_cause='Unresolved, possibly renderer/driver numeric variation; decoded MP4 differences small but lossy, no raw RGB residual available. No proven hardware or policy fault.',
        policy_change=False, training=False, checkpoint_selection=False, source_case_horizon_sampler_norm_RNG_change=False,
        GPU='One H1008CPU96G45min on node011-28 already observed to produce canonical inputs; two fixed models sequentially',
        original_failed_GPU_jobs=['6920460','6920461','6921360','6921361'],
        accounting='All four failed allocation segments counted once, including postcheck-failed valid-data segments; add one two-case correction job;142 separate',
        formal_or_reserved=False, goal_achieved=False, sources=sources)
    plan['identity_sha256'] = digest(plan)
    with (HERE / 'plan.json').open('x') as f: f.write(json.dumps(plan, indent=2) + '\n')
    from .common import gate
    assert gate()['identity_sha256'] == plan['identity_sha256']
    proof = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
        completed_cases_checked=80, all_physical_starts_exact=True, RGB_exact=78, selected_all_mismatches=2,
        selection_uses_success=False, preserved_records=80, new_GPU_jobs=0, new_rollouts=0)
    with (HERE / 'CPU_qualification.json').open('x') as f: f.write(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__': main()
