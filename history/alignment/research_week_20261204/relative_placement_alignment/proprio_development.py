"""Run the learned clean proprioceptive placement residual on all paired development starts."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.clean_appearance_router import certified_replica_renderer, expanded_panel as runner
from research_week_20261204.independent_registration import run as prior
from research_week_20261204.placement_pose_retrieval import expanded as placement, experiment as release

from .deploy import wrap
from .fit import HERE, PLAN


LOCK = HERE / 'proprio_development_lock.json'
SCOPE = ('Clean', 'Background Textures')


def freeze(fit_job):
    lock, identity = prior.inputs()
    certified = certified_replica_renderer.CERTIFICATE
    original = prior.HERE / 'results_0/verified.json'
    baseline = read(original)
    assert baseline['lock'] == identity and baseline['plus_training_inputs'] == 0 and baseline['scored_rollouts'] == 560
    folder = HERE / f'GPU_{fit_job}'
    fit = read(folder / 'verified.json')
    assert fit['plan'] == sha(PLAN) and fit['model_sha256'] == sha(folder / 'models.json')
    assert fit['plus_training_inputs'] == 0 and fit['scores']['all']['proprio']['mean_cm'] < fit['scores']['all']['nominal']['mean_cm']
    cases = [r['case'] for r in baseline['rows'] if r['category'] in SCOPE]
    assert len(cases) == len(set(cases)) == 40
    witness = {r['case']: r for r in baseline['rows'] if r['case'] in cases}
    pilot = [min((c for c in cases if witness[c]['category'] == cat),
                 key=lambda c: (witness[c]['task'], c)) for cat in SCOPE]
    cases = pilot + sorted(set(cases)-set(pilot))
    sources = [Path(__file__), HERE / 'proprio_development.md', HERE / 'PROPRIO.sbatch',
               HERE / 'deploy.py', PLAN, original, folder / 'verified.json', folder / 'models.json',
               placement.LOCK, placement.TERMINAL, Path(prior.__file__), certified]
    write(LOCK, dict(execution=identity, sources={str(p): sha(p) for p in sources}, fit_job=fit_job,
                     cases=cases, pilot=pilot, order=0, plus_training_inputs=0))
    print('Locked', len(cases), 'paired starts; same seed pilot', pilot, flush=True)


def run():
    import torch

    protocol = read(LOCK)
    assert all(sha(Path(p)) == h for p,h in protocol['sources'].items())
    experiment, identity = prior.inputs()
    assert protocol['execution'] == identity and protocol['plus_training_inputs'] == protocol['order'] == 0
    frozen = experiment['checkpoints']['0']
    allocation = runner.old.live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    participant = read(HERE / f"GPU_{protocol['fit_job']}/models.json")
    participant['heads'] = {a: {k: np.asarray(v) for k,v in data.items()} for a,data in participant['heads'].items()}
    original = runner.checked_lock()
    certificate = certified_replica_renderer.CERTIFICATE
    renderer_worker = partial(certified_replica_renderer.worker, certificate=str(certificate),
                              digest=experiment['sources'][str(certificate)])
    output = HERE / f"proprio_GPU_{allocation['JobId']}"
    output.mkdir()
    windows = {}
    for task in range(10):
        split = read(release.LIBRARY / f'task_{task}/verified.json')
        events, _ = placement.expanded_exemplars(task, split)
        windows[task] = events, split['names']
    rows = []
    with torch.no_grad(), prior.live_policy(frozen, original) as baseline, patch.object(runner, 'render_worker', renderer_worker):
        policy = wrap(baseline, participant, 'proprio', windows)
        with runner.renderer(output / 'renderer', baseline.ext.rt.mode) as (process, pipe):
            for cid in protocol['cases']:
                meta = experiment['records'][cid]
                case = meta['case']
                archived = prior.checked_group(prior.RUNS / 'order_0', case, identity, 0, frozen['digest'])
                assert set(archived) == set(experiment['arms'])
                control, native = (archived[a] for a in ('router','native'))
                pipe.send(('qualify', case, meta['witness']))
                assert pipe.poll(180), cid
                state, evidence = pipe.recv()
                assert state == 'qualified', evidence
                first = evidence['first']
                assert first == evidence['second'] == control['first']
                policy.case = case
                policy.expected_start = dict(observation={k: first[k] for k in runner.OBSERVATION},
                                             physics=case['CPU_warm_physics_sha256'], raw=case['raw_float64_sha256'])
                policy.first_native = native['first_packet']
                dest = output / cid / 'router'
                dest.mkdir(parents=True)
                policy.dest, policy.mode_under_test = dest, 'proprio'
                actual = runner.old.run_trial(policy, process, pipe, dict(case=case, first=first), dest)
                observed = np.load(dest / 'actions.npy', allow_pickle=False)
                original_cmd = np.load(Path(control['receipt']).with_name('actions.npy'), allow_pickle=False)
                changed = [r['step'] + r['first_changed'] for r in policy.interventions if r['first_changed'] is not None
                           and r['step'] + r['first_changed'] < actual['steps']]
                prefix = changed[0] if changed else len(original_cmd)
                np.testing.assert_array_equal(observed[:prefix], original_cmd[:prefix])
                if not changed:
                    np.testing.assert_array_equal(observed, original_cmd)
                    assert actual['success'] == control['success']
                assert policy.choice == control['choice']
                row = dict(execution=sha(LOCK), case=cid, category=case['category'], arm='router',
                           choice=policy.choice, first=first, expected_original=control['receipt'],
                           first_packet=runner.packet_trace(dest / 'action_trace.jsonl', actual['steps']),
                           steps=actual['steps'], reason=actual['termination_reason'], success=actual['success'],
                           original_success=control['success'], first_changed=changed[0] if changed else None,
                           interventions=policy.interventions, assets={name: sha(dest / name) for name in runner.ARTIFACTS})
                receipt = dest / 'verified.json'
                write(receipt, row)
                runner.checked_arm(receipt, case, sha(LOCK))
                rows.append(dict(case=cid, arm=str(receipt), sha256=sha(receipt)))
                print(cid, row['original_success'], row['success'], row['first_changed'], flush=True)
                if len(rows) == 2:
                    write(output / 'pilot_verified.json', dict(lock=sha(LOCK), cases=rows.copy()))
    assert len(rows) == len({r['case'] for r in rows}) == 40
    summary = {k: Counter() for k in SCOPE}
    for item in rows:
        r = read(Path(item['arm']))
        counter = summary[r['category']]
        counter.update(cases=1, original_successes=r['original_success'], proprio_successes=r['success'],
                       gained=r['success'] and not r['original_success'], lost=r['original_success'] and not r['success'],
                       changed=r['first_changed'] is not None)
    write(output / 'verified.json', dict(lock=sha(LOCK), summary=summary, cases=rows,
                                         scored_rollouts=40, plus_training_inputs=0, fit_job=protocol['fit_job']))
    print(summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze','run'))
    cli.add_argument('fit_job', type=int, nargs='?')
    args = cli.parse_args()
    if args.mode == 'freeze':
        freeze(args.fit_job)
    else:
        run()
