"""Directly score both trained arms on a fixed clean/Plus development manifest."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import os
from pathlib import Path
import time

from v33.common import ROOT, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v112_fresh_head_evaluation.budget import Budget
from v121_adapter_interpolation import evaluation as reference
from v122_effective_video_merge.recover_interpolated import NODES
from v125_plus_glass_replay.production_renderer import BASE as RENDERER, CONTRACT, checked as renderer_checked

from .production import ARMS, ASSETS, BASE, EVAL_BYTES, OUT as TRAIN, checked as training_checked, read


ROOT_OUT = BASE / 'development'
PLAN = ROOT_OUT / 'plan.json'


def selected(training, jobs):
    results = {}
    for arm, job in jobs.items():
        path = TRAIN / f'GPU_{job}/completed.json'
        result = read(path)
        assert result['arm'] == arm and result['status'] == 'completed_clean_full_training'
        assert result['plan_sha256'] == training['identity_sha256'] and result['retained_updates'] == 5000
        assert result['coverage']['unique_episodes'] == 308 and result['Plus_rollouts'] == 0
        assert sha(path.with_name('updates.jsonl')) == result['training_log_sha256']
        points = result['checkpoints']
        assert [p['step'] for p in points] == training['checkpoint_steps']
        for point in points:
            assert point['exact_restore'] and sha(point['receipt']['path']) == point['receipt']['sha256']
            assert sha(point['validation']) == point['validation_sha256']
            observed = read(point['validation'])
            assert observed['metrics'] == point['metrics']
            assert [row['index'] for row in observed['rows']] == training['clean_validation']
        best = min(points, key=lambda point: (point['metrics']['native_action_FM'], point['step']))
        assert result['selected'] == best
        results[arm] = dict(point=best, training_file=str(path), training_sha256=sha(path))
    return results


def freeze(jobs, renderer_result):
    training = training_checked()
    manifest, protocol = reference.checked()
    assert training['development_eval_protocol'] == protocol['identity_sha256']
    assert training['development_eval_cases'] == manifest['case_ids']
    engine_id = None
    sources = [Path(__file__), BASE / 'DEVELOPMENT_GPU.sbatch', ROOT / 'alignment/cosmos_eval_shard.py',
               ROOT / 'alignment/v33/evaluate.py', reference.MANIFEST]
    if renderer_result is not None:
        r = read(renderer_result)
        assert r['status'] == 'two_exact_archived_IPC_replays' and r['new_scored_rollouts'] == 0
        assert r['contract_sha256'] == sha(CONTRACT) and len(r['rows']) == 2
        engine_id = renderer_checked(CONTRACT)['identity_sha256']
        sources.extend((CONTRACT, renderer_result, RENDERER / 'production_renderer.py'))
    p = dict(utc=now(), training_plan=training['identity_sha256'], cases=manifest['case_ids'], fixtures=manifest['fixtures'],
             protocol=protocol['identity_sha256'], scores_scope='20 clean + 120 exposed Plus Long development',
             models=selected(training, jobs), renderer_contract=engine_id,
             sources={str(path): sha(path) for path in sources})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in p['sources'].items())
    _, protocol = reference.checked()
    assert p['training_plan'] == training_checked()['identity_sha256']
    assert p['protocol'] == protocol['identity_sha256'] and p['cases'] == [c['case_id'] for c in protocol['cases']]
    if p['renderer_contract'] is not None:
        assert renderer_checked(CONTRACT)['identity_sha256'] == p['renderer_contract']
    return p, protocol


def location(arm, shard, job):
    return ROOT_OUT / arm / f'shard{shard}' / f'GPU_{job}'


def proof(arm, shard):
    return ROOT_OUT / arm / f'verified_shard{shard}.json'


def evaluate(arm, shard):
    import random
    import traceback

    import numpy as np
    import torch

    from v33.common import allocation
    from v34.evaluate_repair import install as install_ipc
    from v34.evaluation_claim import claim
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v98_native_relation_qualification.runtime import Runtime
    from v100_native_relation_evaluation.inference import pinned_model
    from v110_key_selected_evaluation.policy import Policy
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v124_future_noise_medoid.screen import action_sha
    from cosmos_eval_shard import score_cases as score_native
    from v125_plus_glass_replay.production_renderer import score_cases as score_accelerated

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, protocol = checked()
    if shard:
        assert read(proof(arm, 0))['eval_plan_sha256'] == p['identity_sha256']
    point = p['models'][arm]['point']
    model = dict(arm=arm, step=point['step'], sha256=point['receipt']['sha256'])
    job = os.environ['SLURM_JOB_ID']
    out = location(arm, shard, job)
    with claim(ROOT_OUT, arm, shard):
        out.mkdir(parents=True)
        status = dict(status='running', phase='renderer', job=job, node=device['NodeList'],
                      eval_plan_sha256=p['identity_sha256'], model=model, results=[])
        write(out / 'status.json', status)
        try:
            status['reset'] = reset_probe(out / 'reset', protocol)
            status['phase'] = 'restore'
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            rt = Runtime(out / 'runtime', 'none', inference=True)
            native_plan, base = pinned_model('none')
            original = load(base['receipt'], rt, native_plan)
            assert original['step'] == 5000 and rt.teacher is None
            del original
            observed = {name: action_sha(rt.predict_action(fixture_current(f), f['video_seed'])) for name, f in p['fixtures'].items()}
            assert observed == {name: f['expected_action_sha256'] for name, f in p['fixtures'].items()}
            record = load(point['receipt'], rt, training_checked())
            assert record['step'] == model['step'] and point['fingerprint'] == fingerprint(rt.model)
            del record
            first = p['fixtures']['clean_t00_i07']
            current = fixture_current(first)
            action = rt.predict_action(current, first['video_seed'])
            assert rt.model.action_model.routing_trace == list(range(8)) * 4
            rt.model.eval().requires_grad_(False)
            assert rt.teacher is None and np.array_equal(action, rt.predict_action(current, first['video_seed']))
            policy = Policy(rt, arm)
            install_ipc()
            from isolated_render import test_ipc_equivalence

            (out / 'IPC').mkdir()
            status['IPC'] = test_ipc_equivalence(policy, out / 'IPC')
            status['restored_fingerprint'] = point['fingerprint']
            status['teacher_absent'] = True
            policy.latencies.clear()
            policy.reset()
            assets = ASSETS / arm / 'evaluation'
            assets.mkdir(parents=True, exist_ok=True)
            budget = Budget(ROOT_OUT / arm, assets, limit=EVAL_BYTES, per_case=reference.CASE_LIMIT, max_active=1)
            args = (policy, reference.cases_for_shard(protocol, shard), model, protocol, out, assets, budget, status)
            if shard and p['renderer_contract'] is not None:
                score_accelerated(*args, contract=CONTRACT)
            else:
                score_native(*args)
            status['status'] = 'completed'
        except BaseException:
            status.update(status='infrastructure_error', error=traceback.format_exc(), no_outcome_imputed=True)
            raise
        finally:
            write(out / 'status.json', status)


def verify(arm, shard, job, p, protocol):
    out = location(arm, shard, job)
    status = read(out / 'status.json')
    assert status['status'] == 'completed' and status['eval_plan_sha256'] == p['identity_sha256']
    assert status['reset']['all_four_exact'] and status['IPC']['bitwise_equal_physical_actions'] and status['teacher_absent']
    assert p['models'][arm]['point']['fingerprint'] == status['restored_fingerprint']
    if shard and p['renderer_contract'] is not None:
        renderer = read(out / 'renderer/glass_renderer_contract.json')
        assert renderer['identity_sha256'] == p['renderer_contract'] and renderer['severities'] == [1, 8]
    cases = reference.cases_for_shard(protocol, shard)
    assert [a['case_id'] for a in cases] == [a['case_id'] for a in status['results']]
    rows = []
    for case, expected in zip(cases, status['results'], strict=True):
        dest = ASSETS / arm / 'evaluation/rollouts' / case['suite'] / case['case_id']
        result = check_trial(dest, case, status['model'], protocol['identity_sha256'], require_v94_observer=False)
        assert result['success'] == expected['success'] and result['steps'] == expected['steps']
        assert read(dest / 'metadata.json')['eval_plan_sha256'] == p['identity_sha256']
        rows.append(result)
    write(proof(arm, shard), dict(job=job, eval_plan_sha256=p['identity_sha256'], rows=rows))


def summarize(p):
    data = [row for arm in ARMS for shard in range(7) for row in read(proof(arm, shard))['rows']]
    assert len(data) == len({(r['arm'], r['case_id']) for r in data}) == 280
    metrics = {}
    for group in ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise'):
        rows = [r for r in data if r['category'] == group or (group == 'OOD' and r['suite'] == 'plus')]
        metrics[group] = dict(**paired(rows, *ARMS), counts=Counter(r['arm'] for r in rows if r['success']),
                              task_cluster_95pp=cluster_interval(rows, *ARMS))
    write(ROOT_OUT / 'summary.json', dict(utc=now(), eval_plan_sha256=p['identity_sha256'], metrics=metrics, rows=data))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    ROOT_OUT.mkdir(exist_ok=True)
    with (ROOT_OUT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = ROOT_OUT / 'dispatch.json'
        state = read(file) if file.is_file() else dict(jobs={})

        def commit(message):
            state.update(utc=now(), status=message, CPU_job=os.environ['SLURM_JOB_ID'])
            write(file, state)

        while not PLAN.exists():
            fit = read(TRAIN / 'dispatch.json')
            if fit['status'] in ('clean_qualification_gate_not_passed', 'shared_capacity_not_admitted'):
                commit(fit['status'])
                return
            jobs = fit['jobs']
            states = [observe(job) for job in jobs.values()]
            if any(mark not in reference.LIVE and (mark, code) != ('COMPLETED', '0:0') for mark, code in states):
                commit('upstream_training_terminal')
                return
            if len(jobs) == 2 and all(x == ('COMPLETED', '0:0') for x in states):
                renderer_job = read(RENDERER / 'production_renderer_submission.json')['stdout'].split(';')[0]
                engine = (RENDERER / f'PRODUCTION_RENDERER_{renderer_job}/completed.json'
                          if observe(renderer_job) == ('COMPLETED', '0:0') else None)
                freeze(jobs, engine)
                break
            commit('waiting_for_verified_clean_checkpoints')
            time.sleep(45)
        p, protocol = checked()
        while True:
            unfinished = False
            for arm in ARMS:
                remaining = [i for i in range(7) if not proof(arm, i).is_file()]
                if not remaining:
                    continue
                unfinished = True
                shard = remaining[0]
                key = f'{arm}_{shard}'
                previous = state['jobs'].get(key)
                if previous:
                    current = observe(previous)
                    if current == ('COMPLETED', '0:0'):
                        verify(arm, shard, previous, p, protocol)
                        commit('verified_fixed_shard')
                    elif current[0] not in reference.LIVE:
                        commit('terminal_shard_preserved_for_review')
                        return
                else:
                    node = NODES[0 if arm == ARMS[0] else 1]
                    job = submit(['--time-min=00:50:00', '--nodelist=' + node, str(BASE / 'DEVELOPMENT_GPU.sbatch'), arm, str(shard)])
                    if job:
                        state['jobs'][key] = job
                        commit('submitted_fixed_shard')
            if not unfinished:
                summarize(p)
                commit('all_280_trials_independently_verified')
                return
            time.sleep(30)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--arm', choices=ARMS)
    cli.add_argument('--shard', type=int, choices=range(7))
    args = cli.parse_args()
    if args.arm is None:
        dispatch()
    else:
        evaluate(args.arm, args.shard)
