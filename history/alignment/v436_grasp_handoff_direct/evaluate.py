"""Evaluate the unchanged closed-grasp handoff on the fixed direct Plus cohort."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v398_texture_rank_routing import development as texture
from v426_periodic_context_guard.screen import array_hash
from v430_late_spectrum_routing import evaluate as baseline
from v435_frozen_grasp_agreement import screen


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'development'
ARM = 'grasp_handoff'
BRANCH = OUT / ARM
PLAN = BRANCH / 'plan.json'
ARMS = (ARM,)
read = baseline.read


def freeze():
    frozen = screen.checked()
    source = screen.ROOT / 'verified.json'
    held = read(source)
    assert held['plan'] == frozen['identity_sha256'] and held['only_original_clean']
    assert held['results']['regular']['windows'] == 142 and held['results']['event']['windows'] == 71
    assert held['results']['triggered']['windows'] == 0
    previous = read(baseline.REFERENCE / 'plan.json')
    archived = baseline.proof_rows()
    assert previous['cases'] == [row['case_id'] for row in archived] and len(archived) == 140
    files = (Path(__file__), Path(texture.__file__), texture.gate.PLAN, texture.gate.BANK, texture.gate.AUDIT,
             texture.mix.PLAN, baseline.REFERENCE / 'plan.json', screen.PLAN, source, Path(screen.__file__),
             *(baseline.REFERENCE / f'verified_shard{i}.json' for i in range(7)), *sorted(ROOT.glob('*.sbatch')))
    plan = {k: previous[k] for k in ('point', 'cases', 'protocol', 'replan_steps', 'renderer', 'clean_fixture')}
    plan.update(arm=ARM, frozen_clean_rule=frozen['rule'], eligible_route='anchor',
                initial_texture_route=True, new_optimizer_updates=0, plus_fit_inputs=0, shared_writes=0,
                sources={str(path): sha(path) for path in files})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    BRANCH.mkdir(parents=True, exist_ok=True)
    write(PLAN, plan)
    print('GRASP_HANDOFF_LOCKED', plan['identity_sha256'], flush=True)


def serve(shard, job=None):
    import torch

    prior = texture.evaluator.prior
    plan = read(PLAN)
    assert all(sha(path) == value for path, value in plan['sources'].items())

    class Policy(texture.TIMED_POLICY):
        def __init__(self, runtime, name):
            super().__init__(runtime, name)
            for key, parameter in runtime.model.named_parameters():
                if key in runtime.pair_names:
                    parameter.requires_grad_(True)
            with torch.no_grad():
                self.weights = texture.mix.PairedMemory(runtime, texture.mix.checked())
            self.route = texture.gate.Gate()

        @torch.no_grad()
        def action(self, current, seed):
            if getattr(self, 'ipc_preflight_active', False):
                return super().action(current, seed)
            chunk = self.calls
            if chunk == 0:
                chosen, score = self.route.decide(current.image, current.instruction)
                self.choice = 'donor' if chosen else 'anchor'
                write(self.dest / 'episode_route.json', dict(mode=self.choice, score=score, first_observation_only=True))
            predict = self.runtime.predict_action
            observed = []

            def directed(obs, key):
                assert obs is current and key == chunk + seed
                primary, primary_seed = texture.execute(self.runtime, self.weights, obs, key, self.choice, predict)
                taken, alternate = False, None
                result = primary
                if self.choice == 'anchor' and not (primary[:, 6] < .5).any():
                    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
                    alternate, alternate_seed = texture.execute(self.runtime, self.weights, obs, key, 'donor', predict)
                    assert alternate_seed == primary_seed
                    assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(gpu, torch.cuda.get_rng_state())
                    taken, _, result = screen.handoff(primary, alternate)
                observed.append(primary_seed)
                trace = dict(chunk=chunk, seed=key, taken=taken, route=self.choice, primary=primary.tolist(),
                             alternate=alternate.tolist() if alternate is not None else None, sent_sha256=array_hash(result))
                with (self.dest / 'grasp_handoff_trace.jsonl').open('a') as stream:
                    stream.write(json.dumps(trace) + '\n')
                return result

            with patch.object(self.runtime, 'predict_action', directed):
                result = texture.TIMED_POLICY.action(self, current, seed)
            assert self.calls == chunk + 1 and observed == [seed + chunk]
            return result

    with patch.multiple(prior, BASE=ROOT, OUT=OUT, ARMS=ARMS, Policy=Policy):
        if job is None:
            prior.score(ARM, shard)
        else:
            slurm_done(job)
            with prior.evaluator(ARM):
                runner = prior.endpoint.RUNNER
                p, protocol = runner.checked()
                runner.audit(shard, job, p, protocol)


def compare(clean_only):
    ref = {r['case_id']: r for r in baseline.proof_rows()}
    plan = read(PLAN)
    results = defaultdict(list)
    rows, blocks = [], 0
    for shard in range(1 if clean_only else 7):
        packet = read(BRANCH / f'verified_shard{shard}.json')
        assert packet['eval_plan_sha256'] == plan['identity_sha256']
        assert [r['case_id'] for r in packet['rows']] == plan['cases'][20 * shard:20 * (shard + 1)]
        for row in packet['rows']:
            case = row['case_id']
            old = ref[case]
            fields = ('checkpoint_sha256', 'protocol_sha256', 'task_index', 'category', 'policy_seed', 'init_state_id')
            assert all(row[key] == old[key] for key in fields)
            current, original = (Path(r['metadata']).parent for r in (row, old))
            start = [read(p / 'canonical_start_guard.json') for p in (current, original)]
            assert all(r['passed'] for r in start) and start[0]['actual'] == start[1]['actual']
            route = read(current / 'episode_route.json')
            assert route == read(original / 'episode_route.json')
            assert sha(current / 'actions.npy') == row['executed_action_array_sha256']
            assert sha(original / 'actions.npy') == old['executed_action_array_sha256']
            action, control = (np.load(p / 'actions.npy', allow_pickle=False) for p in (current, original))
            traces, original_plans = ([json.loads(line) for line in (current / name).read_text().splitlines()]
                                      for name in ('grasp_handoff_trace.jsonl', 'action_trace.jsonl'))
            assert len(traces) == len(original_plans) == (len(action) + 7) // 8
            for i, (r, reference) in enumerate(zip(traces, original_plans, strict=True)):
                assert r['chunk'] == reference['chunk'] == i and r['seed'] == reference['video_seed'] == row['policy_seed'] + i
                assert r['route'] == route['mode']
                a = np.array(r['primary'])
                eligible = r['route'] == 'anchor' and not (a[:, 6] < .5).any()
                assert (r['alternate'] is not None) == eligible
                if eligible:
                    decomposed, _, issued = screen.handoff(a, np.array(r['alternate']))
                    assert r['taken'] == decomposed
                else:
                    assert not r['taken']
                    issued = a
                assert array_hash(issued) == r['sent_sha256'] == reference['action_sha256']
                sent = action[8 * i:8 * (i + 1)].copy()
                sent[:, 6] = sent[:, 6] < 0
                np.testing.assert_array_equal(sent, issued[:len(sent)])
                blocks += len(sent) == 8
            handoffs = [r['chunk'] for r in traces if r['taken']]
            first = 8 * handoffs[0] if handoffs else None
            if first is None:
                np.testing.assert_array_equal(action, control)
                assert row['success'] == old['success']
            else:
                np.testing.assert_array_equal(action[:first], control[:first])
            reduced = dict(case=case, category=row['category'], task=row['task_index'], success=bool(row['success']),
                           v398=bool(old['success']), route=route['mode'], triggered=bool(handoffs), handoffs=handoffs,
                           shadow_plans=sum(r['alternate'] is not None for r in traces), metadata=row['metadata'])
            rows.append(reduced)
            results[row['category']].append(reduced)
            if row['suite'] == 'plus':
                results['Plus'].append(reduced)
    counts = {name: dict(cases=len(group), successes=sum(r['success'] for r in group),
                         v398=sum(r['v398'] for r in group), triggered=sum(r['triggered'] for r in group),
                         gains=[r['case'] for r in group if r['success'] and not r['v398']],
                         losses=[r['case'] for r in group if r['v398'] and not r['success']])
              for name, group in results.items()}
    count = 20 if clean_only else 140
    assert len(rows) == count
    path = ROOT / f'verified_{count:03d}.json'
    assert not path.exists()
    write(path, dict(results=counts, rows=rows, complete=False if clean_only else True,
                     complete_action_blocks_verified=blocks, new_model_updates=0))
    print('FROZEN_GRASP_DIRECT_VERIFIED', counts, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    children = parser.add_subparsers(dest='stage', required=True)
    children.add_parser('freeze')
    children.add_parser('compare').add_argument('--clean-only', action='store_true')
    for command in ('score', 'audit'):
        sub = children.add_parser(command)
        sub.add_argument('shard', type=int, choices=range(7))
        if command == 'audit':
            sub.add_argument('job')
    args = vars(parser.parse_args())
    {'freeze': freeze, 'score': serve, 'audit': serve, 'compare': compare}[args.pop('stage')](**args)
