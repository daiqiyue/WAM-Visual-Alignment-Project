"""Qualify and evaluate one episode route between two fully frozen policies."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v218_proprio_memory_projection.screen import losses
from v326_native_wrist_checkpoint_mix import mix
from v365_camera_isolation import development as evaluator
from v390_directional_camera_attention import screen as baseline, readback
from v393_camera_seed_contract.policy import TIMED_POLICY

from . import archive, gate


BASE = gate.BASE
OUT = BASE / 'development'
REGISTRY = OUT / 'registry.json'
PLAN = BASE / 'development_plan.json'
ARM = 'texture_rank_router'
RUN_ARMS, FRACTIONS = (ARM,), (1.,)
gallery = baseline.gallery
read = archive.read
ORIGINAL_FREEZE = evaluator.freeze


def freeze_screen():
    assert not PLAN.exists()
    gate_plan = gate.checked()
    calibration = read(gate.AUDIT)
    assert calibration['plan'] == gate_plan['identity_sha256'] and calibration['plus_inputs'] == 0
    state = mix.checked()
    reference = baseline.checked()
    assert state['native']['receipt']['sha256'] == reference['checkpoint']
    recorded = BASE / 'archived_routing_readback.json'
    assert read(recorded)['plan'] == gate_plan['identity_sha256']
    sources = (Path(__file__), mix.PLAN, baseline.PLAN, gate.PLAN, gate.BANK, gate.AUDIT, recorded,
               *sorted(BASE.glob('DEVELOPMENT_*.sbatch')), BASE / 'QUALIFY_GPU.sbatch')
    p = dict(utc=now(), checkpoint=reference['checkpoint'], donor=state['donor']['receipt']['sha256'],
             validation=state['validation'], optimizer_updates=0, teacher_inputs=0,
             clean_tolerance=1.03, clean_gate=19, fit_original_clean_only=True,
             sources={str(f): sha(f) for f in sources})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('DIRECT_TEXTURE_ROUTE_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['optimizer_updates'] == p['teacher_inputs'] == 0 and p['fit_original_clean_only']
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


def execute(runtime, weights, current, seed, mode, predict):
    prepare = runtime.prepare_current
    observed = []

    def actual(observation, key, *args, **kwargs):
        assert observation is current and key == seed
        result = prepare(observation, key, *args, **kwargs)
        assert result['seed'] == key
        observed.append(key)
        return result

    assert weights.mode == 'anchor'
    weights.set(mode)
    try:
        with patch.object(runtime, 'prepare_current', actual):
            actions = predict(current, seed)
    finally:
        weights.set('anchor')
    assert observed == [seed]
    return actions, observed[0]


class Policy(evaluator.Policy):
    def __init__(self, runtime, arm):
        super().__init__(runtime, arm)
        for name, parameter in runtime.model.named_parameters():
            if name in runtime.pair_names:
                parameter.requires_grad_(True)
        with torch.no_grad():
            self.weights = mix.PairedMemory(runtime, mix.checked())
        self.route = gate.Gate()

    def action(self, current, seed):
        chunk = self.calls
        record = self.dest is not None and not getattr(self, 'ipc_preflight_active', False)
        if chunk == 0:
            selected, score = self.route.decide(current.image, current.instruction)
            self.choice = 'donor' if selected else 'anchor'
            if record:
                write(self.dest / 'camera_recipe.json', self.recipe)
                write(self.dest / 'episode_route.json', dict(mode=self.choice, score=score, first_observation_only=True))
        prediction = self.runtime.predict_action
        observed = []

        def routed(obs, key):
            assert key == seed + chunk
            value, actual_seed = execute(self.runtime, self.weights, obs, key, self.choice, prediction)
            observed.append(actual_seed)
            return value

        with torch.no_grad(), patch.object(self.runtime, 'predict_action', routed):
            commands = TIMED_POLICY.action(self, current, seed)
        assert self.calls == chunk + 1 and observed == [seed + chunk]
        if record:
            with (self.dest / 'actual_video_noise_seed.jsonl').open('a') as file:
                file.write(json.dumps(dict(chunk=chunk, actual_video_seed=observed[0], mode=self.choice)) + '\n')
        return commands


@torch.no_grad()
def qualification():
    from v34.evaluate_repair import test_ipc_equivalence
    from v6.data import Windows

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, s, g = checked(), mix.checked(), gallery.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = mix.native.restored(out, p, s['native'], g)
    weights = mix.PairedMemory(rt, s)
    detector = gate.Gate()
    for name, fixture in s['fixture'].items():
        assert sha(fixture['obs']) == fixture['obs_sha256'] and sha(fixture['actions']) == fixture['action_sha256']
        with np.load(fixture['obs'], allow_pickle=False) as a:
            current = baseline.CurrentObservation(a['image'], a['wrist_image'], a['proprio'], str(a['instruction'].item()))
        expected = np.load(fixture['actions'], allow_pickle=False)[:8].copy()
        expected[:, 6] = expected[:, 6] < 0
        received, seed = execute(rt, weights, current, fixture['seed'], name, rt.predict_action)
        np.testing.assert_array_equal(received, expected)
        assert seed == fixture['seed']

    test = Policy.__new__(Policy)
    test.runtime, test.weights, test.route = rt, weights, detector
    test.calls, test.latencies = 0, []
    test.dest = test.case_id = None
    ipc = test_ipc_equivalence(test, out)
    assert ipc['bitwise_equal_physical_actions']
    data = Windows('validation')
    rows, episode = [], defaultdict(list)
    for index in p['validation']:
        item = data.get(index)
        assert item['split'] == 'validation'
        _, images = data.episode(item['episode_index'])
        original, updated = item['current'], None
        picked, score = detector.decide(images['image'][0], original.instruction)
        seed = 208000 + index
        result, _ = execute(rt, weights, original, seed, 'anchor', rt.predict_action)
        if picked:
            updated, _ = execute(rt, weights, original, seed, 'donor', rt.predict_action)
        measures = (losses(rt, result, item), losses(rt, updated, item) if picked else losses(rt, result, item))
        rows.append(dict(index=index, episode=item['episode_index'], donor=picked, score=score, losses=measures))
        episode[item['episode_index']].append(measures)
    assert len(episode) == 71 and len(rows) == 142 and weights.fingerprint(rt.model) == s['native']['fingerprint']
    summary = np.asarray([np.mean(group, axis=0) for group in episode.values()]).mean(0)
    write(out / 'qualification.json', dict(plan=p['identity_sha256'], original_endpoints_exact=True, ipc=ipc,
                                           rows=rows, held_episodes=71, summary=summary.tolist(),
                                           clean_within_tolerance=bool((summary[1] <= p['clean_tolerance'] * summary[0]).all()),
                                           optimizer_updates=0, plus_policy_inputs=0))
    print('TEXTURE_ROUTER_GPU_QUALIFIED', summary.tolist(), flush=True)


def verify(job):
    slurm_done(job)
    path = BASE / f'GPU_{job}/qualification.json'
    q, p = read(path), checked()
    assert q['plan'] == p['identity_sha256'] and q['original_endpoints_exact'] and q['ipc']['bitwise_equal_physical_actions']
    assert q['held_episodes'] == 71 and [item['index'] for item in q['rows']] == p['validation']
    assert q['optimizer_updates'] == q['plus_policy_inputs'] == 0
    write(BASE / 'verified.json', dict(job=job, plan=p['identity_sha256'], clean_windows=142, clean_episodes=71,
          no_plus_inputs=True, no_model_updates=True, source=str(path), source_sha256=sha(path),
          selected={ARM: 1.} if q['clean_within_tolerance'] else {}))


def freeze(job):
    ORIGINAL_FREEZE(job)
    registry = read(REGISTRY)
    registry['candidate_clean_minimum'] = checked()['clean_gate']
    entry = registry['arms'][ARM]
    target = Path(entry['path'])
    p = read(target)
    p['recipe'].update(donor=checked()['donor'], routing='ordinal pixel signature from original clean, first observation only',
                       video_seed_rule='same native base seed plus actual chunk index verified at prepare_current',
                       bank=sha(gate.BANK), calibration=sha(gate.AUDIT))
    files = (Path(__file__), Path(gate.__file__), gate.PLAN, gate.BANK, gate.AUDIT, mix.PLAN)
    p['sources'].update({str(f): sha(f) for f in files})
    p['recipe_sha256'] = digest(p['recipe'])
    p['identity_sha256'] = digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    entry['identity_sha256'] = p['identity_sha256']
    write(target, p)
    registry['identity_sha256'] = digest({k: v for k, v in registry.items() if k != 'identity_sha256'})
    write(REGISTRY, registry)


def audit():
    """Verify actual initial decisions and every action against the chosen full source policy."""
    registry = read(REGISTRY)
    dispatch = read(OUT / 'dispatch.json')
    if dispatch['status'] == 'candidate_clean_regression':
        write(BASE / 'not_run_plus.json', dict(clean_scores=dispatch['clean_successes'], new_plus_scores=0))
        return
    expected = {r['case']: r for r in read(BASE / 'archived_routing_readback.json')['rows']}
    w = mix.checked()
    sources = {
        'anchor': archive.cases(archive.ANCHOR, 'query_free_wrist_alignment', w['native']['receipt']['sha256']),
        'donor': archive.cases(archive.DONOR, 'change_weighted_wrist', w['donor']['receipt']['sha256']),
    }
    with TemporaryDirectory(prefix='researcher_texture_router_audit_') as dirpath:
        tmp = Path(dirpath) / 'validated.json'
        with patch.multiple(readback, BASE=BASE, ARM=ARM):
            readback.run(tmp)
        direct = read(tmp)
    assert direct['actual_completed'] == len(expected) == 140 and direct['final_summary_sha256']
    actual_seeds = 0
    for row in direct['rows']:
        case = row['case']
        suite = 'clean' if row['category'] == 'Clean' else 'plus'
        trial = OUT / ARM / 'private_rollouts/rollouts' / suite / case
        choice = read(trial / 'episode_route.json')
        original = sources[choice['mode']][case]
        assert choice['first_observation_only'] and choice['score'] == expected[case]['score']
        assert ('v119' if choice['mode'] == 'donor' else 'v184') == expected[case]['route']
        assert bool(original['success']) == row['success']
        assert row['actions_sha256'] == original['executed_action_array_sha256']
        trace = trial / 'actual_video_noise_seed.jsonl'
        samples = [json.loads(line) for line in trace.read_text().splitlines()]
        for index, item in enumerate(samples):
            assert item == dict(chunk=index, actual_video_seed=original['policy_seed'] + index, mode=choice['mode'])
        assert len(samples) == original['action_chunks']
        actual_seeds += len(samples)
        row.update(checkpoint_mode=choice['mode'], identical_source_commands=True, actual_video_seed_trace_sha256=sha(trace))
    write(BASE / 'verified_direct.json', dict(utc=now(), registry=registry['identity_sha256'],
          actual_video_seeds=actual_seeds, actual_direct_trials=140, rows=direct['rows'], matched=direct['matched'],
          no_new_optimizer_steps=True, fully_matches_routed_archives=True))
    print('DIRECT_TEXTURE_ROUTE_ACTUAL_VERIFIED', direct['matched'], flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='stage', required=True)
    for operation in ('freeze_screen', 'qualification', 'audit'):
        modes.add_parser(operation)
    for operation in ('verify', 'dispatch'):
        modes.add_parser(operation).add_argument('job')
    score = modes.add_parser('score')
    score.add_argument('arm', choices=(ARM,))
    score.add_argument('shard', type=int)
    args = vars(cli.parse_args())
    name = args.pop('stage')
    with patch.multiple(evaluator, BASE=BASE, OUT=OUT, REGISTRY=REGISTRY, screen=sys.modules[__name__],
                        Policy=Policy, freeze=freeze):
        {'freeze_screen': freeze_screen, 'qualification': qualification, 'verify': verify,
         'dispatch': evaluator.dispatch, 'score': evaluator.score, 'audit': audit}[name](**args)
