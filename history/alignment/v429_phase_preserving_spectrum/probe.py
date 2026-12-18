"""Use existing matched-state replay to test coarse spectrum correction."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v415_visual_recovery_bound import probe as replay
from v418_two_view_clean_atlas import probe as paired
from v426_periodic_context_guard import screen

from . import spectrum


BASE = spectrum.BASE
PLAN = BASE / 'plan.json'
PIXELS = BASE / 'start_pixels.json'
read = replay.read
ARMS = paired.ARMS
CANDIDATE = 'dual'


class Correction:
    def __init__(self, plan):
        assert plan['calibration'] == sha(spectrum.FIT)
        self.operator = spectrum.Operator()

    def views(self, current):
        image, _ = self.operator.corrected(current.instruction, 'image', current.image)
        wrist, _ = self.operator.corrected(current.instruction, 'wrist_image', current.wrist_image)
        exterior = current if image is current.image else type(current)(image, current.wrist_image, current.proprio, current.instruction)
        hand = current if wrist is current.wrist_image else type(current)(current.image, wrist, current.proprio, current.instruction)
        return exterior, hand, paired.combine(current, exterior, hand)


def freeze():
    spectrum.fixture()
    fit = spectrum.Operator().fit
    assert fit['split_sha256'] == sha(spectrum.periodic.SPLIT)
    parts = [set(e for t in fit['task_bank'].values() for e in t[k]) for k in ('fit_ids', 'calibration_ids', 'held_ids')]
    assert len(parts[0] | parts[1]) == 308 and len(parts[2]) == 71 and sum(map(len, parts)) == len(set.union(*parts))
    old = replay.checked()
    reference = read(paired.REFERENCE)
    assert reference['plan'] == old['identity_sha256'] and reference['actual_continuations'] == 72
    assert reference['privileged_diagnostic'] and len(old['cases']) == 24
    paths = (Path(__file__), Path(spectrum.__file__), Path(spectrum.periodic.__file__), Path(paired.__file__), Path(screen.__file__),
             spectrum.periodic.SPLIT, spectrum.FIT, replay.PLAN, paired.REFERENCE, *sorted(BASE.glob('*.sbatch')),
             *(screen.ANCHOR / f'verified_shard{i}.json' for i in range(7)))
    p = dict(utc=now(), calibration=sha(spectrum.FIT), replay=old['identity_sha256'], cases=old['shards'],
             steps=paired.STEPS, arms=ARMS, preregistered_main='dual', direct_scored_rollouts=0, optimizer_updates=0,
             primary_metric='equal-case first-four XYZ RMS at step 64 from exact matched clean action reference',
             gate_to_direct_eval='early dual mean XYZ improves at least 5%; early rotation RMS grows at most 5%; at least 8 early cases edited',
             sources={str(path): sha(path) for path in paths})
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('COARSE_AMPLITUDE_ACTION_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


def pixels():
    plan = checked()
    operator = spectrum.Operator()
    cohort = screen.cohort()
    clean = {(r['task_index'], r['init_state_id']): screen.archive(r) for r in cohort if r['suite'] == 'clean'}
    rows, totals = [], Counter()
    for case in cohort:
        source, g = screen.archive(case)
        reference, g0 = clean[case['task_index'], case['init_state_id']]
        assert all(g[k] == g0[k] for k in ('instruction', 'proprio_sha256', 'post_warmup_simulator_state_sha256'))
        result = {}
        for cam in spectrum.CAMERAS:
            raw = source[cam]
            changed, distance = operator.corrected(source['instruction'], cam, raw)
            pixels_changed = int(np.count_nonzero(np.any(changed != raw, axis=-1)))
            assert (changed is raw) == (pixels_changed == 0)
            result[cam] = dict(score=distance, changed_pixels=pixels_changed, rmse_native=screen.rmse(raw, reference[cam]),
                               rmse_candidate=screen.rmse(changed, reference[cam]))
        totals[case['category']] += any(x['changed_pixels'] for x in result.values())
        rows.append(dict(case=case['case_id'], category=case['category'], task=case['task_index'], results=result))
    assert len(rows) == 140 and not PIXELS.exists()
    write(PIXELS, dict(plan=plan['identity_sha256'], rows=rows, changed=totals))
    print('COARSE_AMPLITUDE_START_PIXELS', dict(totals), flush=True)


def run(shard):
    with patch.multiple(paired, BASE=BASE, checked=checked, Correction=Correction):
        paired.run(shard)


def errors(candidate, clean):
    delta = candidate[:4, :6] - clean[:4, :6]
    return [float(v) for v in np.sqrt(np.mean(delta.reshape(4, 2, 3) ** 2, axis=(0, 2)))]


def audit(jobs):
    plan = checked()
    old = replay.checked()
    historic = paired.history()
    assert len(jobs) == len(set(jobs)) == len(plan['cases']) == 4
    rows, sources = [], {}
    for shard, job in enumerate(jobs):
        receipt = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode'], text=True).strip()
        assert receipt == f'{job}|COMPLETED|0:0'
        path = BASE / f'GPU_{job}/completed.json'
        data = read(path)
        assert data['plan'] == plan['identity_sha256'] and data['shard'] == shard and data['optimizer_updates'] == data['scored_rollouts'] == 0
        assert data['checkpoint'] == old['source_checkpoint']['receipt']['sha256']
        assert [(r['case'], r['step']) for r in data['rows']] == [(k, s) for k in plan['cases'][str(shard)] for s in plan['steps']]
        sources[str(path)] = sha(path)
        for r in data['rows']:
            case, step = r['case'], r['step']
            prior = historic[case, step]
            record = old['cases'][case]
            assert r['physics'] == prior['branch_physics_sha256'] and r['seed'] == 7 + step // 8
            assert sha(record['actions']) == record['actions_sha256'] and sha(prior['actions']) == prior['actions_sha256']
            archive, clean = (np.load(obj['actions'], allow_pickle=False) for obj in (record, prior))
            value = {k: np.array(r['actions'][k]) for k in ARMS}
            np.testing.assert_array_equal(value['native'], archive[step:step+8])
            np.testing.assert_array_equal(value['matched_clean'], clean[:8])
            for k in ('exterior', 'wrist', 'dual'):
                if not sum(r['edits'][k]):
                    np.testing.assert_array_equal(value[k], value['native'])
            rows.append(dict(case=case, task=record['case']['task_index'], step=step, edits=r['edits'],
                            xyz_rotation_rms={k: errors(value[k], clean[:8]) for k in ARMS[:-1]}))
    assert len(rows) == 48
    groups = {}
    for step in plan['steps']:
        group = [r for r in rows if r['step'] == step]
        groups[step] = {arm: dict(pixels_changed_cases=sum(bool(sum(r['edits'][arm])) for r in group),
                                 mean=np.mean([r['xyz_rotation_rms'][arm] for r in group], axis=0).tolist(),
                                 xyz_improved=sum(r['xyz_rotation_rms'][arm][0] < r['xyz_rotation_rms']['native'][0] for r in group),
                                 rotation_improved=sum(r['xyz_rotation_rms'][arm][1] < r['xyz_rotation_rms']['native'][1] for r in group))
                        for arm in ARMS[:-1]}
    ref, dual = (groups[64][k] for k in ('native', CANDIDATE))
    ready = dual['pixels_changed_cases'] >= 8 and dual['mean'][0] <= .95 * ref['mean'][0] and dual['mean'][1] <= 1.05 * ref['mean'][1]
    target = BASE / 'verified.json'
    assert not target.exists()
    write(target, dict(plan=plan['identity_sha256'], on_policy_candidate_promising=ready, direct_scored_rollouts=0,
                       summaries=groups, sources=sources, rows=rows))
    print('COARSE_AMPLITUDE_ACTION_VERIFIED', groups, 'direct_candidate', ready, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest='stage', required=True)
    phases.add_parser('freeze')
    phases.add_parser('pixels')
    phases.add_parser('run').add_argument('shard', type=int)
    phases.add_parser('audit').add_argument('jobs', nargs=4)
    args = vars(cli.parse_args())
    {'freeze': freeze, 'pixels': pixels, 'run': run, 'audit': audit}[args.pop('stage')](**args)
