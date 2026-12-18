"""Direct paired closed-loop evaluation of the clean trajectory switch."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import digest, now
from v166_clean_object_motion_readout.probe import slurm_done
from v381_matched_reader_bands.compare import paired
from v398_texture_rank_routing import archive, development as texture

from . import gate


BASE = gate.HERE
ARM = 'clean_trajectory_switch'
OUT = BASE / 'development'
BRANCH = OUT / ARM
PLAN = BRANCH / 'plan.json'
FIT_JOB = '7246319'
evaluator = texture.evaluator
prior = evaluator.prior
endpoint = evaluator.endpoint
mix = texture.mix
TIMED_POLICY = texture.TIMED_POLICY
BEST = texture.BASE / 'verified_actual_prefix_140.json'
read, sha, write = gate.read, gate.sha, gate.write_new


def freeze():
    slurm_done(FIT_JOB)
    gate.fixture()
    gate.load_rules()
    fit = read(gate.FIT)
    assert fit['split_sha256'] == sha(gate.SPLIT)
    assert fit['plus_inputs'] == fit['optimizer_updates'] == 0
    manifest, protocol = endpoint.REFERENCE.checked()
    weights = mix.checked()
    native = read(endpoint.ANCHOR)
    arm = weights['native']
    assert native['complete_protocol'] and native['protocol'] == protocol['identity_sha256']
    assert native['checkpoints']['candidate'] == arm['receipt']['sha256']
    assert manifest['case_ids'] == [row['case_id'] for row in native['rows']]
    assert len(manifest['case_ids']) == 140
    quota = endpoint.quota()
    assert quota['hard_limit_bytes'] - quota['used_bytes'] >= endpoint.shared.hard.LOCAL_BYTES + 30_000_000
    sources = (Path(__file__), Path(gate.__file__), gate.BANK, gate.FIT, gate.SPLIT,
               *sorted(BASE.glob('*.sbatch')), mix.PLAN, Path(texture.__file__),
               endpoint.REFERENCE.MANIFEST, endpoint.ANCHOR, endpoint.RENDERER.CONTRACT,
               Path(endpoint.RUNNER.__file__), Path(TIMED_POLICY.action.__code__.co_filename),
               archive.ANCHOR, BEST)
    recipe = dict(anchor=arm['receipt']['sha256'], donor=weights['donor']['receipt']['sha256'],
                  fit_job=FIT_JOB, bank_sha256=fit['bank_sha256'], stride=gate.STRIDE,
                  first_possible_switch_chunk=3, switch_rule='two adjacent out-of-support scores, latch donor',
                  gate_input='current and past proprioception and task instruction')
    renderer = endpoint.RENDERER.checked(endpoint.RENDERER.CONTRACT)
    p = dict(utc=now(), arm=ARM, recipe=recipe, recipe_sha256=digest(recipe), point=arm,
             cases=manifest['case_ids'], protocol=protocol['identity_sha256'], replan_steps=8,
             clean_fixture=manifest['fixtures']['clean_t00_i07'], renderer=renderer['identity_sha256'],
             score_all_cases=True, development_only=True, original_clean_only=True,
             optimizer_updates=0, shared_writes=0, sources={str(f): sha(f) for f in sources})
    p['identity_sha256'] = digest(p)
    BRANCH.mkdir(parents=True, exist_ok=True)
    write(PLAN, p)
    print('FROZEN_TRAJECTORY_SWITCH_LOCKED', p['identity_sha256'], flush=True)


class Policy(TIMED_POLICY):
    def __init__(self, runtime, arm):
        super().__init__(runtime, arm)
        for name, parameter in runtime.model.named_parameters():
            if name in runtime.pair_names:
                parameter.requires_grad_(True)
        with torch.no_grad():
            self.weights = mix.PairedMemory(runtime, mix.checked())
        self.route = gate.Gate(gate.load_rules())

    def reset(self):
        self.route.reset()
        assert self.weights.mode == 'anchor'
        return super().reset()

    @torch.no_grad()
    def action(self, current, seed):
        if getattr(self, 'ipc_preflight_active', False):
            return TIMED_POLICY.action(self, current, seed)
        chunk = self.calls
        assert self.route.calls == chunk
        choice = self.route.observe(current.instruction, current.proprio)
        prediction = self.runtime.predict_action
        observed = []

        def routed(obs, key):
            assert key == seed + chunk
            value, actual_seed = texture.execute(self.runtime, self.weights, obs, key, choice['mode'], prediction)
            observed.append(actual_seed)
            return value

        with patch.object(self.runtime, 'predict_action', routed):
            commands = TIMED_POLICY.action(self, current, seed)
        assert self.calls == chunk + 1 and observed == [seed + chunk] and self.dest is not None
        row = dict(chunk=chunk, step=chunk * gate.STRIDE, actual_video_seed=observed[0],
                   proprio=current.proprio.tolist(), **choice)
        with (self.dest / 'trajectory_route.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        return commands


def score(shard):
    with patch.multiple(prior, BASE=BASE, OUT=OUT, ARMS=(ARM,), Policy=Policy):
        prior.score(ARM, shard)


def audit(shard, job):
    slurm_done(job)
    with patch.multiple(prior, BASE=BASE, OUT=OUT, ARMS=(ARM,)), prior.evaluator(ARM):
        p, protocol = endpoint.RUNNER.checked()
        endpoint.RUNNER.audit(shard, job, p, protocol)


def compare():
    points = mix.checked()
    native = archive.cases(archive.ANCHOR, 'query_free_wrist_alignment', points['native']['receipt']['sha256'])
    best = {row['case']: row['success'] for row in read(BEST)['rows']}
    plan = read(PLAN)
    assert set(plan['cases']) == set(native) == set(best)
    rules = gate.load_rules()
    rows, sources = [], {}
    for shard in range(7):
        proof = BRANCH / f'verified_shard{shard}.json'
        if not proof.exists():
            continue
        accepted = read(proof)
        sources[str(proof)] = sha(proof)
        assert accepted['eval_plan_sha256'] == plan['identity_sha256']
        assert [r['case_id'] for r in accepted['rows']] == plan['cases'][20 * shard:20 * (shard + 1)]
        for row in accepted['rows']:
            case = row['case_id']
            baseline = native[case]
            assert all(row[k] == baseline[k] for k in archive.KEYS)
            current, anchor = (Path(r['metadata']).parent for r in (row, baseline))
            start, reference = (read(p / 'canonical_start_guard.json') for p in (current, anchor))
            assert start['passed'] and reference['passed'] and start['actual'] == reference['actual']
            assert read(current / 'reset.json')['RNG_seed'] == row['policy_seed']
            trace = current / 'trajectory_route.jsonl'
            choices = [json.loads(line) for line in trace.read_text().splitlines()]
            actions, original = (np.load(p / 'actions.npy', allow_pickle=False) for p in (current, anchor))
            assert sha(current / 'actions.npy') == row['executed_action_array_sha256']
            assert sha(anchor / 'actions.npy') == baseline['executed_action_array_sha256']
            assert len(choices) == (len(actions) + 7) // 8
            with np.load(current / 'first_current_before_guard.npz', allow_pickle=False) as first:
                np.testing.assert_array_equal(first['proprio'], choices[0]['proprio'])
            route = gate.Gate(rules)
            for i, decision in enumerate(choices):
                actual = route.observe(reference['actual']['instruction'], np.array(decision['proprio'], dtype=np.float32))
                assert decision == dict(chunk=i, step=8 * i, actual_video_seed=row['policy_seed'] + i,
                                        proprio=decision['proprio'], **actual), case
            switch = next((x['step'] for x in choices if x['mode'] == 'donor'), None)
            if switch is None:
                np.testing.assert_array_equal(actions, original, err_msg=case)
                assert row['success'] == baseline['success']
            else:
                assert 24 <= switch <= min(len(original), len(actions)) - 1
                np.testing.assert_array_equal(actions[:switch], original[:switch], err_msg=case)
            rows.append(dict(case=case, category=row['category'], task=row['task_index'], switch_step=switch,
                             success=bool(row['success']), native=bool(baseline['success']), texture=bool(best[case]),
                             identical_native_prefix_steps=(len(actions) if switch is None else switch),
                             trace_sha256=sha(trace), metadata=row['metadata']))
    assert rows
    context = {r['case']: dict(category=r['category'], task=r['task']) for r in rows}
    outcomes = {r['case']: r['success'] for r in rows}
    comparisons = {key: paired({r['case']: r[key] for r in rows}, outcomes, context) for key in ('native', 'texture')}
    target = BASE / f"verified_{len(rows):03d}.json"
    write(target, dict(utc=now(), plan=plan['identity_sha256'], trials=len(rows), switches=sum(
        r['switch_step'] is not None for r in rows), sources=sources, comparisons=comparisons, rows=rows))
    print('VERIFIED_DIRECT_SWITCH', len(rows), comparisons, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='operation', required=True)
    for name in ('freeze', 'compare'):
        sub.add_parser(name)
    sub.add_parser('score').add_argument('shard', type=int)
    audit_cli = sub.add_parser('audit')
    audit_cli.add_argument('shard', type=int)
    audit_cli.add_argument('job')
    args = vars(cli.parse_args())
    {'freeze': freeze, 'score': score, 'audit': audit, 'compare': compare}[args.pop('operation')](**args)
