"""Execute the frozen placement residual on paired exposed development starts."""

from argparse import ArgumentParser
import fcntl
from pathlib import Path

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.clean_appearance_router import expanded_panel as prior
from research_week_20261204.placement_pose_retrieval import expanded as placement
from research_week_20261204.placement_pose_retrieval import experiment as release

from .fit import HERE, PLAN, apply, inputs


LOCK = HERE / 'deployment_execution.json'
RUNS = HERE / 'live'
ARMS = ('proprio', 'visual')
SHARDS = 4


def freeze():
    _, plan, cases, witnesses = prior.locked_inputs()
    lock_id, _ = prior.checked_execution(cases)
    matching = ['Clean', 'Background Textures']
    sample = sorted((case for case in cases.values() if case['category'] in matching),
                    key=lambda c: (c['task_index'], c['category'], c['case_id']))
    assert len(sample) == 40 and all(sum(c['category'] == name for c in sample) == 20 for name in matching)
    assert all(sum(c['category'] == name and c['task_index'] == i for c in sample) == 2
               for i in range(10) for name in matching)
    baseline = {}
    for case in sample:
        records = prior.checked_arms(case, lock_id)
        assert set(records) == {'native', 'retrieval', 'router'}
        assert all(records['native']['first'][name] == witnesses[case['case_id']][name]
                   for name in witnesses[case['case_id']] if name not in prior.CAMERAS)
        baseline[case['case_id']] = {arm: row['receipt'] for arm, row in records.items() if arm in ('native', 'router')}
    files = [Path(__file__), HERE / 'deployment.md', HERE / 'DEPLOY.sbatch', PLAN,
             prior.EXECUTION, placement.LOCK, placement.TERMINAL]
    for task in range(10):
        files.append(release.LIBRARY / f'task_{task}/verified.json')
    write(LOCK, dict(fit=sha(PLAN), sources={str(p): sha(p) for p in files}, parent=lock_id,
                     checkpoint=plan['checkpoint'], baseline=baseline, cases=sample, shards=SHARDS,
                     arms=list(ARMS), plus_training_inputs=0))
    print('Locked cases', len(sample), 'deployment', sha(LOCK), flush=True)


def admission(job):
    base = HERE / f'GPU_{job}'
    proof = read(base / 'verified.json')
    decision = HERE / f'fit_admission_{job}.json'
    locked = read(LOCK)
    assert proof['plan'] == sha(PLAN) == locked['fit'] and proof['plus_training_inputs'] == 0
    assert proof['model_sha256'] == sha(base / 'models.json')
    score = proof['scores']['all']
    assert score['current']['n'] == read(PLAN)['eligible_events']['validation']
    controls = [score[arm] for arm in ('nominal', 'proprio')]
    eligible = [
        a for a in ('current', 'temporal')
        if all(score[a]['mean_cm'] + .10 <= c['mean_cm'] and score[a]['within_2cm'] >= c['within_2cm'] for c in controls)
    ]
    selected = min(eligible, key=lambda a: score[a]['mean_cm']) if eligible else None
    write(decision, dict(fit_job=job, fit_result=sha(base / 'verified.json'), fit_model=proof['model_sha256'],
                         plan=sha(LOCK), selected=selected, scores=score, plus_training_inputs=0))
    print('Deployment head', selected, flush=True)
    return selected


def nudge(packet, before_release, residual):
    assert 1 <= before_release < 8 and before_release < len(packet)
    assert np.all(packet[:before_release, 6] == 0) and packet[before_release, 6] == 1
    xy = np.asarray(residual, dtype=float)
    assert xy.shape == (2,) and np.isfinite(xy).all()
    offset = np.clip(-.25 * xy / .05, -.25, .25)
    altered = packet.copy()
    altered[:before_release, :2] = np.clip(altered[:before_release, :2] + offset, -1., 1.)
    return altered, offset


def wrap(base, weights, selected, windows):
    import torch
    from PIL import Image
    from wrappers.models import CurrentObservation
    from research_week_20261204.clean_appearance_router.expanded_transport import TransportPolicy
    from v315_raw_camera_probe_recovery.extract import teacher_grid

    class PlacementPolicy(TransportPolicy):
        def reset(self):
            self.previous = None
            self.interventions = []
            return super().reset()

        def grid(self, current):
            frames = [np.asarray(Image.fromarray(x).resize((128, 128), Image.Resampling.BOX))
                      for x in (current.image, current.wrist_image)]
            obs = CurrentObservation(*frames, current.proprio, current.instruction)
            return (teacher_grid(self.ext.teacher, obs, self.ext.dino_proj) @ self.ext.dino_out).reshape(2, 14, 14, 32).cpu().numpy()

        def action(self, current, seed):
            packet = super().action(current, seed)
            past, self.previous = self.previous, current
            if self.choice != 'retrieval' or past is None:
                return packet
            k = 8 * (self.calls - 1)
            task = self.names[current.instruction]
            donor_windows, names = windows[task]
            total = len(self.selected['cmd'])
            items = [(frame, item) for frame, item in donor_windows.get(self.selected['e'], {}).items()
                     if k < frame < min(k + 8, total)]
            if len(items) != 1:
                return packet
            slot, item = items[0]
            role = '/'.join((str(task), *item['goal']))
            before = slot - k
            if role not in weights['roles'] or not np.all(packet[:before, 6] == 0) or packet[before, 6] != 1:
                return packet
            model = selected if self.mode_under_test == 'visual' else 'proprio'
            zero = np.zeros((2, 14, 14, 32))
            from time import monotonic
            clock = monotonic()
            current_grid = self.grid(current) if model != 'proprio' else zero
            past_grid = self.grid(past) if model == 'temporal' else zero
            vector = inputs(role, weights['roles'], np.asarray(weights['grasp_offsets'][role]),
                            self.target[names.index(item['goal'][2])], current.proprio, past.proprio,
                            current_grid, past_grid, self.cal[current.instruction]['geometry'], before + 1)
            features = vector['state'] if model == 'proprio' else np.r_[vector['state'], vector[model]]
            residual = apply(weights['heads'][model], features)
            altered, offset = nudge(packet, before, residual)
            self.interventions.append(dict(step=k, before_open=before, enabled_role=role, source=self.selected['e'],
                                           correction_xy=offset.tolist(), extra_seconds=monotonic()-clock,
                                           original_hash=prior.old.array_hash(packet), emitted_hash=prior.old.array_hash(altered),
                                           first_changed=next((i for i in range(8) if not np.array_equal(packet[i], altered[i])), None)))
            return altered

    actor = PlacementPolicy(base.ext, base.coeff, base.cal, base.bank, base.names)
    actor.arm = 'base'
    actor.arm_under_test = 'router'
    actor.threshold, actor.params = base.threshold, base.params
    return actor


def run(job, shard):
    import torch
    from research_week_20261204.camera_geometry_gate import camera_closedloop as camera

    contract = read(LOCK)
    assert all(sha(Path(p)) == h for p, h in contract['sources'].items())
    decision = read(HERE / f'fit_admission_{job}.json')
    base = HERE / f'GPU_{job}'
    assert decision['plan'] == sha(LOCK) and decision['fit_model'] == sha(base / 'models.json')
    weights = read(base / 'models.json')
    assert decision['selected'] in ('current', 'temporal') and weights['plan'] == sha(PLAN)
    weights['heads'] = {a: {k: np.asarray(v) for k,v in record.items()} for a,record in weights['heads'].items()}
    _, plan, _, _ = prior.locked_inputs()
    assert plan['checkpoint'] == contract['checkpoint']
    allocation = prior.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"GPU_{allocation['JobId']}"
    out.mkdir()
    all_windows = {}
    for task in range(10):
        split = read(release.LIBRARY / f'task_{task}/verified.json')
        windows, _ = placement.expanded_exemplars(task, split)
        all_windows[task] = windows, split['names']
    threshold = read(Path(plan['weights']))['threshold']
    with (
        torch.no_grad(),
        (RUNS / f'shard_{shard}.lock').open('a') as guard,
        camera.policy_for(plan, threshold) as base_actor,
        prior.renderer(out / 'renderer', base_actor.ext.rt.mode) as (process, pipe),
    ):
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        policy = wrap(base_actor, weights, decision['selected'], all_windows)
        outcomes = {}
        for case in contract['cases'][shard::SHARDS]:
            cid = case['case_id']
            record = contract['baseline'][cid]
            baseline = prior.checked_arm(Path(record['router']), case, contract['parent'])
            native = prior.checked_arm(Path(record['native']), case, contract['parent'])
            pipe.send(('qualify', case, baseline['first']))
            assert pipe.poll(180), cid
            signal, evidence = pipe.recv()
            assert signal == 'qualified', evidence
            first = evidence['first']
            assert first == evidence['second'] == baseline['first']
            policy.case = case
            policy.expected_start = dict(observation={k: first[k] for k in prior.OBSERVATION},
                                         physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
            policy.first_native = native['first_packet']
            expected = np.load(Path(record['router']).with_name('actions.npy'), allow_pickle=False)
            outcomes[cid] = {}
            for arm in ARMS if case['task_index'] % 2 == 0 else ARMS[::-1]:
                job_folder = out / cid / arm / 'router'
                job_folder.mkdir(parents=True)
                policy.dest, policy.mode_under_test = job_folder, arm
                result = prior.old.run_trial(policy, process, pipe, dict(case=case, first=first), job_folder)
                trace = [policy_event['step'] + policy_event['first_changed'] for policy_event in policy.interventions
                         if policy_event['first_changed'] is not None and policy_event['step'] + policy_event['first_changed'] < result['steps']]
                actual = np.load(job_folder / 'actions.npy', allow_pickle=False)
                prefix = trace[0] if trace else len(expected)
                np.testing.assert_array_equal(actual[:prefix], expected[:prefix])
                if not trace:
                    np.testing.assert_array_equal(actual, expected)
                    assert result['success'] == baseline['success']
                receipt = dict(execution=sha(LOCK), case=cid, arm='router', treatment=arm, first=first,
                               first_packet=prior.packet_trace(job_folder / 'action_trace.jsonl', result['steps']),
                               choice=policy.choice, steps=result['steps'], success=result['success'],
                               reason=result['termination_reason'], baseline=bool(baseline['success']), first_changed=trace[0] if trace else None,
                               controls=policy.interventions, assets={name: sha(job_folder / name) for name in prior.ARTIFACTS})
                assert receipt['choice'] == baseline['choice']
                write(job_folder / 'verified.json', receipt)
                prior.checked_arm(job_folder / 'verified.json', case, sha(LOCK))
                outcomes[cid][arm] = str(job_folder / 'verified.json')
                print(cid, arm, receipt['success'], receipt['first_changed'], flush=True)
    assert len(outcomes) == 10 and all(len(arms) == 2 for arms in outcomes.values())
    write(out / 'verified.json', dict(lock=sha(LOCK), job=allocation['JobId'], fit_job=job,
                                     shard=shard, cases=outcomes, plus_training_inputs=0))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze', 'admit', 'run'))
    cli.add_argument('fit_job', type=int, nargs='?')
    cli.add_argument('shard', type=int, nargs='?', choices=range(SHARDS))
    args = cli.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'admit':
        admission(args.fit_job)
    else:
        run(args.fit_job, args.shard)
