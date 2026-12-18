"""Restrict the frozen wrist correction to replans before the first closed phase."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v390_directional_camera_attention import readback
from v410_gripper_phase_atlas import development as prior


BASE = Path(__file__).resolve().parent
OUT = BASE / 'development'
PLAN = BASE / 'plan.json'
REGISTRY = OUT / 'registry.json'
ARM = 'first_close_wrist_atlas'
ENGINE = prior.engine
READBACK = BASE.parent / 'v412_phase_physical_replay/first_close_latch_readback.json'
PRIOR_BASE, PRIOR_OUT, PRIOR_ARM = prior.BASE, prior.OUT, prior.ARM
RULE = 'After the first replan whose previously issued commands indicate a sustained closed phase, use native images through episode termination.'
read = prior.read


class FirstClose(prior.Phase):
    def advance(self, closed_commands):
        if not self.closed:
            super().advance(closed_commands)


def command_flags(physical_gripper):
    """Read the state at a replan from actual executed eight-step command blocks."""
    closed = physical_gripper > 0
    windows = np.lib.stride_tricks.sliding_window_view(closed, prior.SUSTAIN) if len(closed) >= prior.SUSTAIN else ()
    runs = iter((prior.SUSTAIN + i, bool(w[0])) for i, w in enumerate(windows) if np.all(w == w[0]))
    boundary = next(runs, None)
    phase_closed = False
    latched = False
    for step in range(0, len(closed), prior.BLOCK):
        while boundary is not None and boundary[0] <= step:
            phase_closed = boundary[1]
            boundary = next(runs, None)
        latched = latched or phase_closed
        yield latched


def fixture():
    latch = FirstClose()
    latch.advance([False] * 6 + [True] * 2)
    assert not latch.closed
    latch.advance([True] * 8)
    assert latch.closed
    latch.advance([False] * 8)
    assert latch.closed and not FirstClose().closed
    # A complete close/open pair inside one chunk leaves the next phase open.
    interim = FirstClose()
    interim.advance([True] * 4 + [False] * 4)
    assert not interim.closed
    commands = np.array([-1] * 6 + [1] * 10 + [-1] * 10)
    assert list(command_flags(commands)) == [False, False, True, True]
    assert list(command_flags(np.array([1] * 4 + [-1] * 5))) == [False, False]


def validate_archived_rule():
    past = read(READBACK)
    assert past['archived_actions_only'] and past['new_evaluation_rollouts'] == 0
    assert all(sha(BASE.parents[1] / path) == expected for path, expected in past['sources'].items())
    assert len(past['rows']) == 40
    for row in past['rows']:
        directory = PRIOR_OUT / PRIOR_ARM / 'private_rollouts/rollouts/plus' / row['case']
        seed_log = directory / 'actual_video_noise_seed.jsonl'
        assert sha(seed_log) == row['trace_sha256']
        trace = [json.loads(line) for line in seed_log.read_text().splitlines()]
        actions = np.load(directory / 'actions.npy', allow_pickle=False)
        flags = list(command_flags(actions[:, 6]))
        assert len(flags) == len(trace)
        changed = [state['wrist_pixels_changed'] > 0 for state in trace]
        start = next((i * prior.BLOCK for i, flag in enumerate(flags) if flag), None)
        assert start == row['first_closed_step']
        assert sum(edited and not closed for edited, closed in zip(changed, flags, strict=True)) == row['kept_by_hypothetical_latch']
        move = row['physical_first_move']
        suppressed = sum(edited and closed and move is not None and i * prior.BLOCK >= move
                         for i, (edited, closed) in enumerate(zip(changed, flags, strict=True)))
        assert suppressed == row['suppressed_after_move']
    return len(past['rows'])


def freeze_screen(parent_audit):
    fixture()
    cases = validate_archived_rule()
    slurm_done(parent_audit)
    parent_plan = PRIOR_BASE / 'plan.json'
    parent_admission = PRIOR_BASE / 'verified.json'
    parent_proof = PRIOR_BASE / 'verified_phase.json'
    preceding, admission, proof = map(read, (parent_plan, parent_admission, parent_proof))
    assert preceding['identity_sha256'] == digest({key: value for key, value in preceding.items() if key != 'identity_sha256'})
    assert admission['plan'] == preceding['identity_sha256'] and admission['no_plus_inputs'] and admission['no_model_updates']
    assert admission['clean_windows'] == 142 and admission['clean_episodes'] == 71
    assert sha(admission['source']) == admission['source_sha256']
    assert proof['verified_cases'] == 140 and sha(proof['direct']) == proof['source_sha256']
    plan = {key: preceding[key] for key in ('checkpoint', 'fixture', 'input_hashes', 'validation',
                                            'required_clean_successes', 'clean_tolerance', 'readout',
                                            'alpha', 'rgb_delta', 'training_only_cutoff')}
    paths = (Path(__file__), Path(prior.__file__), *sorted(BASE.glob('*.sbatch')), parent_plan,
             parent_admission, parent_proof, Path(proof['direct']), READBACK, Path(admission['source']))
    plan.update(utc=now(), algorithm=RULE, command_run=prior.SUSTAIN, policy_updates=0, plus_examples_used_for_fit=0,
                fixed_archived_diagnostic_cases=cases, sources={str(path): sha(path) for path in paths})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    write(BASE / 'verified.json', dict(admission, plan=plan['identity_sha256'], job=os.environ['SLURM_JOB_ID'],
                                      selected={ARM: 1.}, original_clean_admission=sha(parent_admission)))
    print('FIRST_CLOSE_ATLAS_LOCKED', plan['identity_sha256'], cases, flush=True)


def freeze(job):
    ENGINE.freeze(job)
    registry = read(REGISTRY)
    entry = registry['arms'][ARM]
    target = Path(entry['path'])
    plan = read(target)
    plan['recipe'].update(training_only_cutoff=ENGINE.checked()['training_only_cutoff'],
                          sustained_gripper_command_count=prior.SUSTAIN, activation=RULE)
    plan['recipe_sha256'] = digest(plan['recipe'])
    plan['identity_sha256'] = digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    entry['identity_sha256'] = plan['identity_sha256']
    write(target, plan)
    registry['identity_sha256'] = digest({k: v for k, v in registry.items() if k != 'identity_sha256'})
    write(REGISTRY, registry)


def verify_commands(data):
    anchor = {r['case_id']: r for r in read(ENGINE.evaluator.endpoint.ANCHOR)['rows']}
    for row in data['rows']:
        source = anchor[row['case']]
        directory = OUT / ARM / 'private_rollouts/rollouts' / source['suite'] / row['case']
        actions = np.load(directory / 'actions.npy', allow_pickle=False)
        trace = [json.loads(x) for x in (directory / 'actual_video_noise_seed.jsonl').read_text().splitlines()]
        assert len(trace) == (len(actions) + prior.BLOCK - 1) // prior.BLOCK
        flags = list(command_flags(actions[:, 6]))
        for i, (flag, item) in enumerate(zip(flags, trace, strict=True)):
            assert item['actual_video_seed'] == source['policy_seed'] + i and item['chunk'] == i
            assert item['previous_sustained_closed'] == flag
            assert not flag or item['wrist_pixels_changed'] == 0
        row.update(actual_seeds_checked=len(trace), latched_replans=sum(flags),
                   edited_replans=sum(item['wrist_pixels_changed'] > 0 for item in trace))
        if not row['edited_replans']:
            assert not row['entire_action_array_changed']
    return data


def prefix():
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / 'result.json'
        with patch.multiple(readback, BASE=BASE, ARM=ARM):
            readback.run(path)
        data = verify_commands(read(path))
    out = BASE / f"verified_prefix_{data['actual_completed']:03d}.json"
    if not out.exists() and data['rows']:
        write(out, data)
    print('FIRST_CLOSE_ATLAS_PREFIX', data['actual_completed'], out, flush=True)


def audit():
    ENGINE.audit()
    direct = BASE / 'verified_direct.json'
    if direct.exists():
        data = verify_commands(read(direct))
        assert data['actual_completed'] == 140
        controls = {r['case']: r for r in read(PRIOR_BASE / 'verified_direct.json')['rows']}
        assert {r['case'] for r in data['rows']} == controls.keys()
        for row in data['rows']:
            before = controls[row['case']]
            assert row['native_success'] == before['native_success'] and row['category'] == before['category']
            row['reopening_gate_success'] = before['success']
        write(BASE / 'verified_latch.json', dict(data, direct_sha256=sha(direct), prior_sha256=sha(PRIOR_BASE / 'verified_direct.json')))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    sub.add_parser('fixture')
    sub.add_parser('freeze_screen').add_argument('parent_audit')
    sub.add_parser('dispatch').add_argument('job')
    sub.add_parser('prefix')
    sub.add_parser('audit')
    score = sub.add_parser('score')
    score.add_argument('arm', choices=(ARM,))
    score.add_argument('shard', type=int)
    args = vars(parser.parse_args())
    stage = args.pop('stage')
    with (patch.object(prior, 'Phase', FirstClose),
          patch.multiple(ENGINE, BASE=BASE, OUT=OUT, PLAN=PLAN, REGISTRY=REGISTRY, ARM=ARM),
          patch.object(ENGINE, 'RUN_ARMS', (ARM,), create=True),
          patch.object(ENGINE, 'FRACTIONS', (1.,), create=True),
          patch.multiple(ENGINE.evaluator, BASE=BASE, OUT=OUT, REGISTRY=REGISTRY, screen=ENGINE, Policy=prior.Policy, freeze=freeze),
          patch.object(ENGINE.core, 'AtlasCorrection', prior.activation.GatedCorrection)):
        {'fixture': fixture, 'freeze_screen': freeze_screen, 'prefix': prefix, 'audit': audit,
         'dispatch': ENGINE.evaluator.dispatch, 'score': ENGINE.evaluator.score}[stage](**args)
