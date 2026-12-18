"""Direct four-step receding-horizon comparison on the locked development cases."""

from argparse import ArgumentParser
from functools import partial
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v166_clean_object_motion_readout.probe import slurm_done
from v224_pose_surface_prior.development import ANCHOR
from v415_visual_recovery_bound import probe as archived


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
ARM = 'v184_four_steps'
SPAN, MODEL_BLOCK = 4, 8
EXTRA_SEED_OFFSET = 1_000_000
RENDERER_SOURCE = ROOT / 'alignment/scripts/evaluate_plus.py'
read = archived.read


def seed_for(chunk):
    """Same seed on common physical steps, independent seed on added replans."""
    return 7 + chunk // 2 + (EXTRA_SEED_OFFSET if chunk % 2 else 0)


def four_step_source(source):
    """The immutable Plus evaluator hardcodes two loop strides. Adapt only those."""
    substitutions = (('if step%8==0:', 'if step%policy.replan_steps==0:'),
                     ('chunk[step%8]', 'chunk[step%policy.replan_steps]'))
    for original, replacement in substitutions:
        assert source.count(original) == 1
        source = source.replace(original, replacement)
    return source


def fixture():
    assert [seed_for(i) for i in range(5)] == [7, 1000007, 8, 1000008, 9]
    assert len({seed_for(i) for i in range(520 // SPAN)}) == 520 // SPAN
    source = RENDERER_SOURCE.read_text()
    compile(four_step_source(source), str(RENDERER_SOURCE), 'exec')


def freeze():
    fixture()
    manifest, protocol = reference.checked()
    base = read(ANCHOR)
    point = archived.checked()['source_checkpoint']
    assert base['complete_protocol'] and base['protocol'] == protocol['identity_sha256']
    assert base['checkpoints']['candidate'] == point['receipt']['sha256']
    assert manifest['case_ids'] == [row['case_id'] for row in base['rows']]
    assert len(manifest['case_ids']) == 140 and point['step'] == 10000
    from v305_stereo_distillation_development.evaluate import quota

    storage = quota()
    assert storage['hard_limit_bytes'] - storage['used_bytes'] >= 240_000_000
    paths = (Path(__file__), *BASE.glob('*.sbatch'), reference.MANIFEST, ANCHOR, archived.PLAN, renderer.CONTRACT, RENDERER_SOURCE,
             ROOT / 'alignment/v33/evaluate.py', ROOT / 'phase1/scripts/run_diagnostic.py', ROOT / 'alignment/cosmos_eval_shard.py')
    p = dict(utc=now(), checkpoint=point, cases=manifest['case_ids'], protocol=protocol['identity_sha256'],
             renderer=renderer.checked(renderer.CONTRACT)['identity_sha256'], execute_commands=SPAN, predict_commands=MODEL_BLOCK,
             horizon=520, native_seed_for_shared_physical_steps=True, plus_eval_unmodified_environment=True,
             new_policy_updates=0, formal_cases=0, shared_writes=0, budget_bytes=220_000_000,
             sources={str(f): sha(f) for f in paths})
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('FOUR_STEP_DIRECT_LOCKED', p['identity_sha256'], flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in plan['sources'].items())
    _, protocol = reference.checked()
    assert protocol['identity_sha256'] == plan['protocol']
    assert plan['cases'] == [case['case_id'] for case in protocol['cases']]
    return plan, protocol


def render_server(pipe, suite, destination, mode, *, contract):
    from v33 import evaluate as locked_renderer
    from v154_wrist_metric_correspondence.compact_video import render_compact, write_video

    class FourStepProxy(locked_renderer.Proxy):
        def __init__(self, pipe, name):
            super().__init__(pipe, name)
            self.replan_steps = SPAN

    with patch.object(locked_renderer, 'Proxy', FourStepProxy):
        if suite == 'plus':
            import evaluate_plus

            code = compile(four_step_source(inspect.getsource(evaluate_plus.run)), str(RENDERER_SOURCE), 'exec')
            scope = dict(vars(evaluate_plus))
            scope['mp4'] = write_video
            exec(code, scope)
            with patch.object(evaluate_plus, 'run', scope['run']):
                return render_compact(pipe, suite, destination, mode, contract)
        return render_compact(pipe, suite, destination, mode, contract)


def run_trial(policy, process, pipe, spec, dest):
    reset = policy.reset()
    assert policy.calls == 0 and reset['RNG_seed'] == spec['policy_seed'] == 7
    assert reset['counter'] == reset['reference_cache_entries_after'] == 0
    write(dest / 'reset.json', reset)
    pipe.send(('trial', spec, str(dest)))
    last = time.monotonic()
    plans = []
    with (dest / 'action_trace.jsonl').open('x') as trace:
        while True:
            if pipe.poll(.25):
                message = pipe.recv()
                if message[0] == 'action':
                    _, observation, base = message
                    index = len(plans)
                    assert policy.calls == index and base == 7
                    seed = seed_for(index)
                    action = policy.action(observation, base)
                    assert policy.actual_seed == seed and action.shape == (MODEL_BLOCK, 7) and np.isfinite(action).all()
                    plans.append(action.copy())
                    trace.write(json.dumps(dict(replan=index, step=index * SPAN, video_seed=seed, action_seed=seed + 1,
                                                action_sha256=hashlib.sha256(action.tobytes()).hexdigest())) + '\n')
                    pipe.send(('actions', action))
                    last = time.monotonic()
                elif message[0] == 'result':
                    result = message[1]
                    assert len(plans) == (result['steps'] + SPAN - 1) // SPAN
                    np.save(dest / 'planned.npy', np.stack(plans), allow_pickle=False)
                    result.update(replan_steps=SPAN, reset_and_all_chunk_seeds_verified=True, persistent_renderer_process=True)
                    return result
                elif message[0] == 'error':
                    raise RuntimeError(message[1])
            if not process.is_alive() or time.monotonic() - last > 180:
                raise RuntimeError('Renderer exited or stopped responding without an outcome')


def validate(dest, result, case, model, protocol):
    assert result['status'] == 'completed' and result['reset_and_all_chunk_seeds_verified'] and not result['exceptions']
    assert isinstance(result['success'], bool) and 1 <= result['steps'] <= 520 and result['replan_steps'] == SPAN
    reason = result['termination_reason']
    expected_reasons = ('simulator_success',) if result['success'] else ('520_step_limit', 'simulator_done')
    assert reason in expected_reasons
    if reason == '520_step_limit':
        assert result['steps'] == 520
    lock = read(dest / 'trial_contract.json')
    assert lock['case_id'] == case['case_id'] and lock['spec'] == case['spec']
    assert lock['checkpoint_sha256'] == model['sha256'] and lock['protocol_sha256'] == protocol['identity_sha256']
    assert read(dest / 'canonical_start_guard.json')['passed'] and read(dest / 'raw_initial_state_guard.json')['passed']
    expected = read(case['canonical_start_reference'])
    assert read(dest / 'first_current_before_guard.json')['actual'] == expected
    reset = read(dest / 'reset.json')
    assert reset['counter'] == reset['action_chunk_index'] == reset['reference_cache_entries_after'] == 0 and reset['RNG_seed'] == 7
    trace = [json.loads(line) for line in (dest / 'action_trace.jsonl').read_text().splitlines()]
    plans = np.load(dest / 'planned.npy', allow_pickle=False)
    assert plans.shape == (len(trace), MODEL_BLOCK, 7) and len(trace) == (result['steps'] + SPAN - 1) // SPAN
    for index, (row, block) in enumerate(zip(trace, plans, strict=True)):
        seed = seed_for(index)
        assert (row['replan'], row['step'], row['video_seed'], row['action_seed']) == (index, index * SPAN, seed, seed + 1)
        assert row['action_sha256'] == hashlib.sha256(block.tobytes()).hexdigest()
    predicted = plans[:, :SPAN].reshape(-1, 7)[:result['steps']].copy()
    predicted[:, 6] = np.where(predicted[:, 6] < .5, 1., -1.)
    np.testing.assert_array_equal(predicted, np.load(dest / 'actions.npy', allow_pickle=False))
    return len(trace)


def score(shard):
    import torch
    import cosmos_eval_shard
    from v110_key_selected_evaluation.policy import Policy as NativePolicy
    from v112_fresh_head_evaluation.budget import Budget
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    class Policy(NativePolicy):
        replan_steps = SPAN

        def action(self, current, base):
            index = self.calls
            actual = seed_for(index)
            original_predict = self.runtime.predict_action
            original_prepare = self.runtime.prepare_current
            seeds = []

            def prepare(observation, request, *args, **kwargs):
                assert observation is current and request == actual
                out = original_prepare(observation, request, *args, **kwargs)
                seeds.append(out['seed'])
                return out

            def predict(observation, request):
                assert observation is current and request == base + index
                return original_predict(observation, actual)

            with (patch.object(self.runtime, 'predict_action', predict), patch.object(self.runtime, 'prepare_current', prepare)):
                value = super().action(current, base)
            assert seeds == [actual] and self.calls == index + 1
            self.actual_seed = actual
            return value

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, protocol = checked()
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    shared_assets = BASE / 'rollout_storage'
    shared_assets.mkdir(exist_ok=True)
    checkpoint = plan['checkpoint']
    spec = gallery.checked()
    assert spec['source_checkpoint'] == checkpoint
    model = dict(arm=ARM, step=checkpoint['step'], sha256=checkpoint['receipt']['sha256'])
    status = dict(status='running', shard=shard, job=job, model=model, eval_plan_sha256=plan['identity_sha256'], results=[])
    try:
        runtime = native.restored(out, {'checkpoint': model['sha256']}, checkpoint, spec)
        state = FrozenCheckpointFingerprint()
        assert state(runtime.model) == checkpoint['fingerprint']
        runtime.model.requires_grad_(False)
        policy = Policy(runtime, ARM)
        cases = protocol['cases'][20 * shard:20 * (shard + 1)]
        budget = Budget(BASE, shared_assets, limit=plan['budget_bytes'], per_case=9_000_000, max_active=7)
        with (torch.no_grad(), patch.multiple(cosmos_eval_shard, run_trial=run_trial, validate_result=validate,
                                              render_server=partial(render_server, contract=str(renderer.CONTRACT)))):
            cosmos_eval_shard.score_cases(policy, cases, model, protocol, out, shared_assets, budget, status)
        assert state(runtime.model) == checkpoint['fingerprint']
        status['status'] = 'completed'
    except BaseException:
        status.update(status='infrastructure_error', error=traceback.format_exc(), no_outcome_imputed=True)
        raise
    finally:
        write(out / 'status.json', status)


def audit(jobs):
    plan, protocol = checked()
    base = {row['case_id']: row for row in read(ANCHOR)['rows']}
    assert len(jobs) in (1, 7)
    output, sources = [], {}
    for shard, job in enumerate(jobs):
        slurm_done(job)
        source = BASE / f'GPU_{job}/status.json'
        state = read(source)
        assert state['status'] == 'completed' and state['shard'] == shard and state['job'] == job
        assert state['eval_plan_sha256'] == plan['identity_sha256'] and len(state['results']) == 20
        sources[str(source)] = sha(source)
        for case, result in zip(protocol['cases'][20 * shard:20 * (shard + 1)], state['results'], strict=True):
            cid, suite = case['case_id'], case['suite']
            dest = BASE / 'rollout_storage/rollouts' / suite / cid
            data = read(dest / 'metadata.json')
            assert result == {key: data[key] for key in result}
            calls = validate(dest, data, case, state['model'], protocol)
            past = base[cid]
            native_path = Path(past['metadata']).parent
            np.testing.assert_array_equal(np.load(dest / 'actions.npy', allow_pickle=False)[:SPAN],
                                          np.load(native_path / 'actions.npy', allow_pickle=False)[:SPAN])
            output.append(dict(case=cid, category=case['category'], suite=suite, native=past['candidate'], success=data['success'],
                               calls=calls, steps=data['steps'], metadata=str(dest / 'metadata.json'), video=str(dest / 'simulator_rollout.mp4')))
    groups = {'Clean': [r for r in output if r['suite'] == 'clean'], 'Plus': [r for r in output if r['suite'] == 'plus']}
    for name in ('Light Conditions', 'Background Textures', 'Sensor Noise'):
        groups[name] = [r for r in output if r['category'] == name]
    counts = {k: dict(n=len(v), successes=sum(r['success'] for r in v), native=sum(r['native'] for r in v),
                      wins=sum(r['success'] and not r['native'] for r in v), losses=sum(r['native'] and not r['success'] for r in v))
              for k, v in groups.items() if v}
    path = BASE / ('verified_clean.json' if len(jobs) == 1 else 'verified.json')
    write(path, dict(utc=now(), plan=plan['identity_sha256'], counts=counts, rows=output, sources=sources,
                     new_optimizer_updates=0, formal_cases=0, directly_scored_rollouts=len(output)))
    print('FOUR_STEP_DIRECT_VERIFIED', counts, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    sub.add_parser('fixture')
    sub.add_parser('freeze')
    sub.add_parser('score').add_argument('shard', type=int, choices=range(7))
    sub.add_parser('audit').add_argument('jobs', nargs='+')
    args = vars(parser.parse_args())
    {'freeze': freeze, 'fixture': fixture, 'score': score, 'audit': audit}[args.pop('stage')](**args)
