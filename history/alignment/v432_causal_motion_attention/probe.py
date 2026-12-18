"""Compare a causal motion cue and its spatially shifted control on saved backgrounds."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v415_visual_recovery_bound import probe as replay
from v418_two_view_clean_atlas import probe as paired
from v429_phase_preserving_spectrum import probe as prior_probe

from . import motion, reader


BASE = motion.BASE
PLAN = BASE / 'plan.json'
ARCHIVE = prior_probe.BASE / 'verified.json'
STEPS = (64, 192)
ARMS = ('native', 'motion', 'shifted', 'matched_clean')
read = replay.read


def freeze():
    reader.fixture()
    bank = motion.Motion().bank
    assert bank['split_sha256'] == sha(motion.periodic.SPLIT)
    assert sum(len(t['train_ids']) for t in bank['tasks'].values()) == 308
    assert sum(len(t['held']) for t in bank['tasks'].values()) == 284
    original = prior_probe.checked()
    scores = read(ARCHIVE)
    assert scores['plan'] == original['identity_sha256'] and len(scores['rows']) == 48
    paths = (Path(__file__), Path(motion.__file__), Path(reader.__file__), motion.BANK, motion.periodic.SPLIT,
             Path(motion.periodic.__file__), replay.PLAN, paired.REFERENCE, Path(paired.__file__), ARCHIVE, prior_probe.PLAN,
             BASE.parent/'v263_wrist_mass_preserving/attention.py', *map(Path,scores['sources']), *sorted(BASE.glob('*.sbatch')))
    p = dict(utc=now(), replay=original['replay'], cases=original['cases'], steps=STEPS, arms=ARMS,
             held_checkpoint=replay.checked()['source_checkpoint']['receipt']['sha256'], odds_cap=1.5,
             mask_lag=motion.BLOCK, training_use='original clean only; no weight update', plus_fit_inputs=0,
             new_optimizer_updates=0, direct_rollouts=0, formal_cases=0, shared_writes=0,
             primary_control='roll the same spatial offsets by seven rows and columns', sources={str(f): sha(f) for f in paths})
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('CAUSAL_MOTION_ACTION_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


def action(runtime, current, seed, weights):
    import torch

    t = torch.from_numpy(weights.ravel().copy()).to(device='cuda')
    with reader.applied(runtime, t) as calls:
        value = replay.predict(runtime, current, seed)
    assert len(calls) == (32 if weights.any() else 0)
    return value


def measure(runtime, env_class, record, archived, initial, tracker, historical, previous):
    start = read(record['case']['canonical_start_reference'])
    instruction = start['instruction']
    case = record['case']['case_id']
    rows, history = [], {}
    needed = {i - motion.BLOCK for i in STEPS}
    with ExitStack() as stack:
        def create(bddl):
            env = env_class(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            stack.callback(env.close)
            return env, replay.initialize(env, initial)

        plus, raw = create(record['plus_bddl'])
        clean, pristine = create(record['clean_bddl'])
        ah = replay.array_hash
        first = replay.observe(raw, instruction)
        initial_state = replay.physics(plus)
        assert start == dict(image_sha256=ah(first.image), wrist_sha256=ah(first.wrist_image), proprio_sha256=ah(first.proprio),
                             instruction=instruction, post_warmup_simulator_state_sha256=ah(initial_state))
        np.testing.assert_array_equal(initial_state, np.load(record['initial'], allow_pickle=False))
        replay.same_physics(plus, clean)
        for step, command in enumerate(archived[:max(STEPS)], 1):
            raw, pristine, done, success = replay.step_pair(plus, clean, command)
            assert not done and not success
            if step in needed:
                history[step] = replay.observe(raw, instruction).image.copy()
            if step not in STEPS:
                continue
            current, twin = (replay.observe(x, instruction) for x in (raw, pristine))
            np.testing.assert_array_equal(current.proprio, twin.proprio)
            old = historical[case, step]
            witnesses = {v: [ah(getattr(x,v)) for x in (current,twin)] for v in ('image','wrist_image')}
            assert witnesses == old['raw_and_reference_rgb'] and ah(replay.physics(plus)) == old['branch_physics_sha256']
            past = history.pop(step - motion.BLOCK)
            weights, veto = tracker.compute(instruction, past, current.image)
            wrong = motion.shifted(weights)
            assert np.array_equal(np.sort(weights.ravel()), np.sort(wrong.ravel()))
            seed = replay.BASE_SEED + step // replay.BLOCK
            results = dict(native=replay.predict(runtime, current, seed), matched_clean=replay.predict(runtime, twin, seed))
            for k in results:
                np.testing.assert_array_equal(results[k], np.asarray(previous[case, step]['actions'][k]), err_msg=f'{case}:{step}:{k}')
            results['motion'] = action(runtime, current, seed, weights) if weights.any() else results['native']
            results['shifted'] = action(runtime, current, seed, wrong) if weights.any() else results['native']
            rows.append(dict(case=case, step=step, seed=seed, physics=old['branch_physics_sha256'],
                             past_step=step-motion.BLOCK, past_image_sha256=ah(past), active_cells=int(np.count_nonzero(weights)),
                             veto=bool(veto), weights=weights.tolist(), actions={k:v.tolist() for k,v in results.items()}))
    assert not history
    return rows


def run(shard):
    p = checked()
    history = {(r['case'], r['step']): r for f in read(ARCHIVE)['sources'] for r in read(f)['rows']}
    assert len(history) == 48

    def measured(*args):
        return measure(*args, previous=history)

    with patch.multiple(paired, BASE=BASE, checked=lambda: p, Correction=lambda _: motion.Motion(), measure=measured):
        paired.run(shard)


def audit(jobs):
    p = checked()
    assert len(jobs) == len(set(jobs)) == 4
    prior = {(r['case'], r['step']): r for f in read(ARCHIVE)['sources'] for r in read(f)['rows']}
    rows, sources = [], {}
    for index, job in enumerate(jobs):
        state = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode'],text=True).strip()
        assert state == f'{job}|COMPLETED|0:0'
        path = BASE / f'GPU_{job}/completed.json'
        item = read(path)
        assert item['shard'] == index and item['plan'] == p['identity_sha256']
        assert item['optimizer_updates'] == item['scored_rollouts'] == 0 and item['checkpoint'] == p['held_checkpoint']
        assert [(r['case'],r['step']) for r in item['rows']] == [(r,s) for r in p['cases'][str(index)] for s in STEPS]
        sources[str(path)] = sha(path)
        for row in item['rows']:
            key = row['case'],row['step']
            before = prior[key]
            assert row['past_step'] == row['step'] - motion.BLOCK and len(row['past_image_sha256']) == 64
            assert row['seed'] == before['seed'] and row['physics'] == before['physics']
            values = {k:np.asarray(v) for k,v in row['actions'].items()}
            assert set(values) == set(ARMS)
            for k in ('native','matched_clean'):
                np.testing.assert_array_equal(values[k],np.asarray(before['actions'][k]))
            weights = np.asarray(row['weights'])
            assert weights.shape == (14,14) and np.count_nonzero(weights) == row['active_cells']
            assert (weights>=0).all() and weights.max() <= motion.LOG_ODDS + 1e-7
            if row['veto']:
                assert row['active_cells']==0
            if not row['active_cells']:
                np.testing.assert_array_equal(values['native'],values['motion'])
                np.testing.assert_array_equal(values['native'],values['shifted'])
            rows.append({**{k:row[k] for k in ('case','step','active_cells','veto')},
                         'errors':{k:prior_probe.errors(v,values['matched_clean']) for k,v in values.items() if k!='matched_clean'}})
    assert len(rows)==48
    summary = {step:{'cases':len(g),'motion_active':sum(bool(r['active_cells']) for r in g),'veto':sum(r['veto'] for r in g),
                    'means':{arm:np.mean([r['errors'][arm] for r in g],axis=0).tolist() for arm in ARMS[:-1]},
                    'motion_beats_shift_xyz':sum(r['errors']['motion'][0] < r['errors']['shifted'][0] for r in g)}
               for step in STEPS for g in ([r for r in rows if r['step']==step],)}
    out = BASE / 'verified.json'
    assert not out.exists()
    write(out, dict(plan=p['identity_sha256'], rows=rows, summary=summary, sources=sources, new_rollouts=0))
    print('CAUSAL_MOTION_ACTION_VERIFIED',summary,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    phase = cli.add_subparsers(dest='stage',required=True)
    phase.add_parser('freeze')
    phase.add_parser('run').add_argument('shard',type=int)
    phase.add_parser('audit').add_argument('jobs',nargs=4)
    args=vars(cli.parse_args())
    {'freeze':freeze,'run':run,'audit':audit}[args.pop('stage')](**args)
