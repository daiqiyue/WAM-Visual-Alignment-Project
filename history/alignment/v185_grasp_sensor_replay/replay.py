"""Compare the clean and both fixed sensor settings for the moka-pot task."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v121_adapter_interpolation import evaluation
from v159_carried_region_alignment import readback
from v160_control_change_replay import replay_pairs as engine
from v160_control_change_replay.readback import milestones


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
SUBJECT = 'moka_pot_1'


def freeze():
    assert not PLAN.exists()
    original = readback.OUT
    evidence = original / 'plus_prefix40_paired_readback.json'
    settled = engine.read(evidence)
    assert all(sha(p) == h for p, h in settled['sources_sha256'].items())
    sensor = [r for r in settled['rows'] if r['task_index'] == 2 and r['category'] == 'Sensor Noise']
    assert len(sensor) == 4 and sum(r['direction'] == 'gain' for r in sensor) == 2
    _, protocol = evaluation.checked()
    plus = {r['case_id'] for r in sensor}
    cases = {r['case_id']: r for r in protocol['cases'] if r['case_id'] in plus or (r['suite'] == 'clean' and r['task_index'] == 2)}
    assert len(cases) == 6
    matched_clean = {k: f"clean_t02_i{cases[k]['spec']['init_state_id']:02d}" for k in sorted(plus)}
    for k, clean in matched_clean.items():
        a, b = [engine.read(cases[case]['canonical_start_reference']) for case in (k, clean)]
        assert all(a[field] == b[field] for field in ('instruction', 'proprio_sha256', 'post_warmup_simulator_state_sha256'))
    files = [Path(__file__), BASE / 'REPLAY_GPU.sbatch', BASE / 'VERIFY_CPU.sbatch', evidence,
             evaluation.MANIFEST, Path(engine.__file__), Path(engine.meter.__file__)]
    records = {}
    for arm in readback.ARMS:
        shard_paths = [original / arm / f'verified_shard{i}.json' for i in (0, 1, 2)]
        files.extend(shard_paths)
        results = {r['case_id']: r for f in shard_paths for r in engine.read(f)['rows']}
        records[arm] = {k: engine.record(results[k], case, protocol['identity_sha256']) for k, case in cases.items()}
    plan = dict(utc=now(), protocol=protocol['identity_sha256'], records=records, paired_clean=matched_clean,
                task_index=2, subject=SUBJECT, selected_scope='all four fixed sensor cases for task 2 plus both paired clean starts',
                existing_rollouts_only=True, policy_inference=False, movement_threshold_metres=.02,
                sources={str(path): sha(path) for path in files})
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)


def summarize():
    evidence = BASE / 'verified.json'
    original = engine.read(evidence)
    assert original['new_scored_rollouts'] == original['training_updates'] == 0
    left, right = [original['results'][arm]['results'] for arm in readback.ARMS]
    assert len(left) == len(right) == 6 and left.keys() == right.keys()
    rows = []
    for key, a in left.items():
        b = right[key]
        x, y = [r['telemetry'] for r in (a, b)]
        assert x['goals'] == y['goals'] and x['initial_goals'] == y['initial_goals']
        assert x['subject_bodies'] == y['subject_bodies'] and np.array_equal(x['initial_subject_xyz'], y['initial_subject_xyz'])
        rows.append(dict(case=key, matched_clean=original['paired_clean'].get(key),
                         detached=milestones(a, SUBJECT), aligned=milestones(b, SUBJECT)))
    out = BASE / 'paired_mechanics.json'
    assert not out.exists()
    write(out, dict(utc=now(), scope='one selected task, all two sensor settings and both clean cases',
                    rows=rows, source_sha256=sha(evidence), new_scored_rollouts=0, training_updates=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--verify')
    args = parser.parse_args()
    if args.freeze:
        freeze()
    else:
        with patch.multiple(engine, BASE=BASE, PLAN=PLAN):
            if args.verify:
                engine.verify(args.verify)
                summarize()
            else:
                engine.run()
