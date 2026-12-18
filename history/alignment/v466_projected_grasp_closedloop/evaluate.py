"""Score the frozen clean-derived exterior attention cue in the original simulator."""

from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v363_shared_noise_flow import development as prior
from v426_periodic_context_guard.screen import array_hash
from v462_gripper_only_retrieval import evaluate as baseline
from v464_projected_grasp_attention import probe


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'development'
PLAN = ROOT / 'plan.json'
ARMS = probe.ARMS[1:]
BASE_POLICY = prior.locked.Policy
read = probe.read


def freeze():
    assert not PLAN.exists()
    evidence = probe.ROOT / 'verified.json'
    effects = probe.ROOT / 'effects.json'
    old = read(baseline.POINT)
    archived = baseline.anchor()
    assert old['cases'] == list(archived) and old['replan_steps'] == 8
    assert old['point']['receipt']['sha256'] == probe.checked()['checkpoint']
    assert read(effects)['source'] == sha(evidence)
    assert len(read(evidence)['rows']) == 80 and len(read(evidence)['held']) == 20
    fixture = ROOT / 'fixture.json'
    assert read(fixture)['evaluator_sha256'] == sha(__file__)
    sources = (Path(__file__), ROOT / 'GPU.sbatch', ROOT / 'CPU.sbatch', fixture, evidence, effects, probe.PLAN,
               Path(probe.cue.__file__), Path(probe.reader.__file__), probe.cue.CAMERA, probe.cue.SUPPORT,
               probe.cue.SPLIT, baseline.ANCHOR, baseline.POINT)
    protocol = {k:old[k] for k in ('point', 'cases', 'protocol', 'replan_steps', 'renderer', 'clean_fixture')}
    p = dict(arms=ARMS, qualification='All 20 fixed clean cases per arm before Plus.',
             direct_policy=True, development_only=True, shared_writes=0, plus_fit_inputs=0, optimizer_updates=0,
             odds=1.5, candidate_start='First policy observation, excluding IPC preflight.',
             anchors='Original archive v184, same checkpoint and matching initial state.',
             sources={str(f):sha(f) for f in sources}, **protocol)
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    for arm in ARMS:
        entry = dict(**protocol, arm=arm, direct_policy=True, development_only=True, sources={str(PLAN):sha(PLAN)})
        entry['identity_sha256'] = digest(entry)
        write(OUT / arm / 'plan.json', entry)
    print('PROJECTED_GRASP_DIRECT_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == value for f, value in p['sources'].items())
    return p


def action(runtime, field, observation, seed, original, arm, device):
    import torch

    weights = field.weights(observation.instruction, arm == 'shifted_region')
    offsets = torch.from_numpy(weights.ravel()).to(device)
    with probe.reader.applied(runtime, offsets) as applied:
        result = original(observation, seed)
    cells = int(np.count_nonzero(weights))
    assert len(applied) == (32 if cells else 0)
    return result, cells


def serve(arm, shard, job=None):
    import torch

    checked()
    assert arm in ARMS and shard == 0

    class Policy(BASE_POLICY):
        def __init__(self, runtime, name):
            super().__init__(runtime, name)
            self.field = probe.cue.CleanExternalCue()

        @torch.no_grad()
        def action(self, current, seed):
            if getattr(self, 'ipc_preflight_active', False):
                return super().action(current, seed)
            chunk = self.calls
            predict = self.runtime.predict_action
            used_seeds = []

            def corrected(obs, key):
                assert obs is current and key == seed + chunk
                cpu, gpu = torch.random.get_rng_state(), torch.cuda.get_rng_state()
                device = torch.device('cuda', torch.cuda.current_device())
                result, cells = action(self.runtime, self.field, obs, key, predict, arm, device)
                assert torch.equal(cpu, torch.random.get_rng_state()) and torch.equal(gpu, torch.cuda.get_rng_state())
                used_seeds.append(key)
                trace = dict(chunk=chunk, seed=key, cells=cells, action_sha256=array_hash(result), sent=result.tolist())
                with (self.dest / 'projected_trace.jsonl').open('a') as stream:
                    stream.write(json.dumps(trace) + '\n')
                return result

            with patch.object(self.runtime, 'predict_action', corrected):
                result = super().action(current, seed)
            assert self.calls == chunk + 1 and used_seeds == [seed + chunk]
            return result

    with patch.multiple(prior, BASE=ROOT, OUT=OUT, ARMS=ARMS, Policy=Policy):
        if job is None:
            prior.score(arm, shard)
        else:
            slurm_done(job)
            with prior.evaluator(arm):
                runner = prior.endpoint.RUNNER
                contract, protocol = runner.checked()
                runner.audit(shard, job, contract, protocol)


def compare():
    p = checked()
    field = probe.cue.CleanExternalCue()
    reference = baseline.anchor()
    rows, sources = {}, {}
    for arm in ARMS:
        lock = OUT / arm / 'plan.json'
        path = lock.with_name('verified_shard0.json')
        result = read(path)
        slurm_done(result['job'])
        assert result['eval_plan_sha256'] == read(lock)['identity_sha256']
        assert [r['case_id'] for r in result['rows']] == p['cases'][:20]
        sources[str(path)] = sha(path)
        for row in result['rows']:
            ref = reference[row['case_id']]
            for key in ('checkpoint_sha256', 'protocol_sha256', 'task_index', 'init_state_id', 'policy_seed'):
                assert row[key] == ref[key]
            current, old = (Path(r['metadata']).parent for r in (row, ref))
            a, b = (read(d / 'canonical_start_guard.json') for d in (current, old))
            assert a['passed'] and b['passed'] and a['actual'] == b['actual']
            cmd = current / 'actions.npy'
            assert sha(cmd) == row['executed_action_array_sha256']
            steps = np.load(cmd, allow_pickle=False)
            trace = current / 'projected_trace.jsonl'
            planned = [json.loads(line) for line in trace.read_text().splitlines()]
            policy_trace = [json.loads(line) for line in (current / 'action_trace.jsonl').read_text().splitlines()]
            cells = np.count_nonzero(field.weights(a['actual']['instruction'], arm == 'shifted_region'))
            assert len(planned) == len(policy_trace) == (len(steps) + 7) // 8
            for i, (item, policy) in enumerate(zip(planned, policy_trace, strict=True)):
                assert (item['chunk'], item['seed'], item['cells']) == (i, row['policy_seed'] + i, cells)
                assert item['seed'] == policy['video_seed'] and i == policy['chunk']
                issued = np.asarray(item['sent'], dtype=steps.dtype)
                assert array_hash(issued) == item['action_sha256'] == policy['action_sha256']
                sent = steps[8 * i:8 * (i + 1)].copy()
                sent[:, 6] = sent[:, 6] < 0
                np.testing.assert_array_equal(sent, issued[:len(sent)])
            rows.setdefault(row['case_id'], dict(native=bool(ref['success'])))[arm] = dict(
                success=bool(row['success']), cells=int(cells), commands=len(steps), metadata=row['metadata'], trace=sha(trace))
    out = ROOT / 'verified_clean.json'
    assert not out.exists()
    totals = {arm:sum(row[arm]['success'] for row in rows.values()) for arm in ARMS}
    write(out, dict(plan=p['identity_sha256'], sources=sources, rows=rows, totals=totals, optimizer_updates=0))
    print('PROJECTED_GRASP_CLEAN_VERIFIED', totals, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    sub.add_parser('freeze')
    sub.add_parser('compare')
    for stage in ('score', 'audit'):
        parser = sub.add_parser(stage)
        parser.add_argument('arm', choices=ARMS)
        parser.add_argument('shard', type=int, choices=(0,))
        if stage == 'audit':
            parser.add_argument('job')
    args = vars(cli.parse_args())
    {'freeze':freeze, 'compare':compare, 'score':serve, 'audit':serve}[args.pop('stage')](**args)
