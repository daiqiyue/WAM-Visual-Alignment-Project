"""Audit both 10k endpoints on the same clean and LIBERO-Plus development cases."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import time

from v33.common import ROOT, SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v112_fresh_head_evaluation.budget import Budget
from v121_adapter_interpolation import evaluation as reference
from v122_effective_video_merge.recover_interpolated import NODES
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as renderer_checked

from .capacity import SCORE_BYTES_PER_ARM, forecast, read


BASE = Path(__file__).resolve().parent
OUT = BASE / 'development'
TRAIN = BASE / 'production'
PLAN = OUT / 'plan.json'
GPU_SCRIPT = BASE / 'DEVELOPMENT_GPU.sbatch'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v129_motion_correspondence'
ARMS = ('matched_native', 'correspondence')
SOURCES = ('alignment/cosmos_eval_shard.py', 'alignment/v33/evaluate.py',
           'alignment/v104_action_key_runtime/runtime.py', 'alignment/v98_native_relation_qualification/runtime.py')


def training_plan():
    plan = read(TRAIN / 'plan.json')
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path, value in plan['sources'].items())
    assert plan['start'] == 5000 and plan['target'] == 10000 and plan['clean_train_only']
    return plan


def preflight():
    training = training_plan()
    manifest, protocol = reference.checked()
    assert training['case_ids'] == manifest['case_ids'] == [c['case_id'] for c in protocol['cases']]
    assert len(training['case_ids']) == len(set(training['case_ids'])) == 140
    assert training['protocol_sha256'] == protocol['identity_sha256']
    assert Counter(c['suite'] for c in protocol['cases']) == {'clean': 20, 'plus': 120}
    assert [len(reference.cases_for_shard(protocol, s)) for s in range(7)] == [20] * 7
    assert training['control']['step'] == 10000 and training['control']['roundtrip']['physical_actions_exact']
    assert sha(training['control']['receipt']['path']) == training['control']['receipt']['sha256']
    renderer = renderer_checked(CONTRACT)
    source = CONTRACT.parent / 'PRODUCTION_RENDERER_7191534/completed.json'
    check = read(source)
    assert check['status'] == 'two_exact_archived_IPC_replays' and check['contract_sha256'] == sha(CONTRACT)
    assert observe(check['job']) == ('COMPLETED', '0:0')
    return training, manifest, protocol, renderer, source


def freeze(job):
    assert observe(job) == ('COMPLETED', '0:0')
    training, manifest, protocol, renderer, renderer_receipt = preflight()
    path = TRAIN / f'GPU_{job}/completed.json'
    aligned = read(path)
    assert aligned['status'] == 'verified_full_wrist_correspondence_training' and aligned['job'] == job
    assert aligned['plan_sha256'] == training['identity_sha256'] and aligned['steps'] == 5000
    assert aligned['train_coverage']['unique_episodes'] == 308 and aligned['train_coverage']['split'] == 'train'
    assert aligned['exact_parameters_optimizer_rng_and_actions'] and aligned['no_inference_teacher_or_head'] and aligned['no_Plus_frames']
    with path.with_name('updates.jsonl').open() as source:
        updates = [json.loads(line) for line in source]
    assert [row['index'] for row in updates] == list(range(5000, 10000))
    assert set(aligned['validation']) == {'7500', '10000'}
    for point in aligned['validation'].values():
        assert sha(point['file']) == point['sha256']
        heldout = read(point['file'])
        assert heldout['metrics'] == point['metrics'] and len(heldout['rows']) == 141
    models = dict(matched_native=dict(receipt=training['control']['receipt'], fingerprint=training['control']['parameter_sha256']),
                  correspondence=dict(receipt=aligned['checkpoint'], fingerprint=aligned['native_runtime_fingerprint']))
    for model in models.values():
        assert sha(model['receipt']['path']) == model['receipt']['sha256']
    # Re-check the team limit at actual admission, including every other live reservation.
    space = forecast(write_artifact=False)
    write(OUT / 'admission_capacity.json', space)
    if not space['could_admit']:
        return False
    sources = [Path(__file__), GPU_SCRIPT, CONTRACT, renderer_receipt, path, path.with_name('updates.jsonl'),
               reference.MANIFEST, TRAIN / 'plan.json', *(ROOT / x for x in SOURCES)]
    plan = dict(utc=now(), training_plan=training['identity_sha256'], models=models, steps=10000,
                protocol_sha256=protocol['identity_sha256'], case_ids=manifest['case_ids'],
                fixture=manifest['fixtures']['clean_t00_i07'], renderer=renderer['identity_sha256'],
                source={str(f): sha(f) for f in sources})
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    return True


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path, value in plan['source'].items())
    _, protocol = reference.checked()
    assert [c['case_id'] for c in protocol['cases']] == plan['case_ids']
    assert protocol['identity_sha256'] == plan['protocol_sha256']
    return plan, protocol


def location(arm, shard, job):
    return OUT / arm / f'shard{shard}' / f'GPU_{job}'


def proof(arm, shard):
    return OUT / arm / f'verified_shard{shard}.json'


def evaluate(arm, shard):
    import random
    import traceback

    import numpy as np
    import torch

    from cosmos_eval_shard import score_cases as native_score
    from v33.common import allocation
    from v34.evaluate_repair import install
    from v34.evaluation_claim import claim
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v98_native_relation_qualification.runtime import Runtime
    from v104_action_key_runtime.runtime import Runtime as ControlRuntime
    from v107_action_key_main.common import plan as control_plan
    from v110_key_selected_evaluation.policy import Policy
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v125_plus_glass_replay.production_renderer import score_cases as fast_score

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, protocol = checked()
    if shard:
        assert read(proof(arm, 0))['eval_plan_sha256'] == plan['identity_sha256']
    item = plan['models'][arm]
    model = dict(arm=arm, step=plan['steps'], sha256=item['receipt']['sha256'])
    job = os.environ['SLURM_JOB_ID']
    out = location(arm, shard, job)
    with claim(OUT, arm, shard):
        out.mkdir(parents=True)
        status = dict(status='running', job=job, node=device['NodeList'], model=model, results=[],
                      eval_plan_sha256=plan['identity_sha256'])
        write(out / 'status.json', status)
        try:
            status['reset'] = reset_probe(out / 'reset', protocol)
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            runtime, origin = (ControlRuntime, control_plan()) if arm == ARMS[0] else (Runtime, training_plan())
            rt = runtime(out / 'runtime', 'none', inference=True)
            loaded = load(item['receipt'], rt, origin)
            assert loaded['step'] == 10000 and fingerprint(rt.model) == item['fingerprint']
            del loaded
            fixture = plan['fixture']
            current, seed = fixture_current(fixture), fixture['video_seed']
            native = rt.model.action_model.native
            positions = []
            hook = native.position_embedding.register_forward_pre_hook(lambda _, args: positions.append(args[0].detach().cpu().tolist()))
            try:
                action = rt.predict_action(current, seed)
                assert rt.model.action_model.routing_trace == list(range(8)) * 4
                assert positions and all(p == list(range(8)) for p in positions)
            finally:
                hook.remove()
            rt.model.eval().requires_grad_(False)
            assert rt.teacher is None and np.array_equal(action, rt.predict_action(current, seed))
            _, mapping = rt.action_conditioning_pass(current, seed)
            assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
            policy = Policy(rt, arm)
            install()
            from isolated_render import test_ipc_equivalence

            (out / 'IPC').mkdir()
            status['IPC'] = test_ipc_equivalence(policy, out / 'IPC')
            status['fingerprint'] = item['fingerprint']
            status['teacher_absent'] = True
            policy.latencies.clear()
            policy.reset()
            assets = ASSETS / arm / 'evaluation'
            assets.mkdir(parents=True, exist_ok=True)
            budget = Budget(OUT / arm, assets, limit=SCORE_BYTES_PER_ARM, per_case=reference.CASE_LIMIT, max_active=1)
            scoring = (policy, reference.cases_for_shard(protocol, shard), model, protocol, out, assets, budget, status)
            if shard:
                fast_score(*scoring, contract=CONTRACT)
            else:
                native_score(*scoring)
            status['status'] = 'completed'
        except BaseException:
            status.update(status='infrastructure_error', error=traceback.format_exc(), no_outcome_imputed=True)
            raise
        finally:
            write(out / 'status.json', status)


def verify(arm, shard, job, plan, protocol):
    out = location(arm, shard, job)
    status = read(out / 'status.json')
    assert status['status'] == 'completed' and status['eval_plan_sha256'] == plan['identity_sha256']
    assert status['reset']['all_four_exact'] and status['IPC']['bitwise_equal_physical_actions'] and status['teacher_absent']
    assert status['fingerprint'] == plan['models'][arm]['fingerprint']
    if shard:
        assert read(out / 'renderer/glass_renderer_contract.json')['identity_sha256'] == plan['renderer']
    cases = reference.cases_for_shard(protocol, shard)
    rows = []
    for case, outcome in zip(cases, status['results'], strict=True):
        assert outcome['case_id'] == case['case_id']
        dest = ASSETS / arm / 'evaluation/rollouts' / case['suite'] / case['case_id']
        result = check_trial(dest, case, status['model'], protocol['identity_sha256'], require_v94_observer=False)
        assert result['success'] == outcome['success'] and result['steps'] == outcome['steps']
        assert read(dest / 'metadata.json')['eval_plan_sha256'] == plan['identity_sha256']
        result['source'] = 'v129 fixed clean and LIBERO-Plus exposed development'
        rows.append(result)
    assert len(rows) == 20
    write(proof(arm, shard), dict(job=job, eval_plan_sha256=plan['identity_sha256'], rows=rows))


def summarize(plan):
    rows = [r for arm in ARMS for shard in range(7) for r in read(proof(arm, shard))['rows']]
    assert len(rows) == len({(r['arm'], r['case_id']) for r in rows}) == 280
    metrics = {}
    for group in ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise'):
        values = [r for r in rows if r['category'] == group or (group == 'OOD' and r['suite'] == 'plus')]
        metrics[group] = dict(**paired(values, *ARMS), successes={arm: sum(r['success'] for r in values if r['arm'] == arm) for arm in ARMS},
                              task_cluster_95pp=cluster_interval(values, *ARMS))
    write(OUT / 'summary.json', dict(utc=now(), eval_plan_sha256=plan['identity_sha256'], metrics=metrics, rows=rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = OUT / 'dispatch.json'
        state = read(path) if path.exists() else dict(jobs={})
        fit = read(TRAIN / 'submission.json')['job']

        def commit(message):
            state.update(utc=now(), status=message, CPU_job=os.environ['SLURM_JOB_ID'], training_job=fit)
            write(path, state)

        preflight()
        while not PLAN.exists():
            live = observe(fit)
            if live[0] in reference.LIVE:
                commit('waiting_for_actual_clean_training_completion')
                time.sleep(45)
            elif live != ('COMPLETED', '0:0'):
                state['training_terminal'] = live
                commit('training_terminal_requires_review')
                return
            elif not freeze(fit):
                commit('shared_capacity_requires_review')
                return
        plan, protocol = checked()
        for shard in range(7):
            while not all(proof(arm, shard).is_file() for arm in ARMS):
                for index, arm in enumerate(ARMS):
                    if proof(arm, shard).is_file():
                        continue
                    key = f'{arm}_{shard}'
                    job = state['jobs'].get(key)
                    if job:
                        status = observe(job)
                        if status == ('COMPLETED', '0:0'):
                            verify(arm, shard, job, plan, protocol)
                            commit('verified_fixed_shard')
                        elif status[0] not in reference.LIVE:
                            state['terminal'] = dict(key=key, job=job, state=status)
                            commit('terminal_shard_requires_review')
                            return
                    else:
                        job = submit(['--time-min=00:40:00', '--nodelist=' + NODES[index], str(GPU_SCRIPT), arm, str(shard)])
                        if job:
                            state['jobs'][key] = job
                            commit('submitted_fixed_shard')
                time.sleep(30)
        summarize(plan)
        commit('all_280_trials_independently_verified')


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--arm', choices=ARMS)
    cli.add_argument('--shard', type=int, choices=range(7))
    cli.add_argument('--preflight', action='store_true')
    args = cli.parse_args()
    if args.preflight:
        preflight()
        print('Fixed 20 clean and 120 Plus cases, 10k comparator, and qualified renderer verified.')
    elif args.arm is None:
        dispatch()
    else:
        evaluate(args.arm, args.shard)
