"""Run the locked fitted feature guard directly in clean and Plus simulators."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import os
from pathlib import Path
import time

from v33.common import ROOT, SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired, read
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v112_fresh_head_evaluation.budget import Budget, used_bytes
from v121_adapter_interpolation import evaluation as reference
from v122_effective_video_merge.recover_interpolated import NODES
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as check_renderer
from v129_motion_correspondence.capacity import forecast


BASE = Path(__file__).resolve().parent
OUT = BASE / 'development'
PLAN = OUT / 'plan.json'
SCREEN = BASE / 'plan.json'
PROTOCOL_LOCK = BASE / 'closedloop_cases.json'
SCRIPT = BASE / 'DEVELOPMENT_GPU.sbatch'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v130_wrist_feature_guard'
ARM = 'wrist_feature_guard'
LIMIT = 350_000_000


def preflight():
    m, protocol = reference.checked()
    assert Counter(r['suite'] for r in protocol['cases']) == {'clean': 20, 'plus': 120}
    assert len(set(m['case_ids'])) == 140
    return dict(case_ids=m['case_ids'], protocol=protocol['identity_sha256'], reference=sha(reference.MANIFEST),
                screen=sha(SCREEN), sources={str(f): sha(f) for f in (Path(__file__), SCRIPT)},
                no_test_case_selection=True, online_teacher=False, requested_asset_ceiling=LIMIT)


def admit(job):
    source = BASE / f'GPU_{job}/completed.json'
    p = read(source)
    screen = read(SCREEN)
    assert p['status'] == 'completed_clean_only_wrist_guard_fit_and_screen'
    assert p['job'] == job and p['plan_sha256'] == screen['identity_sha256']
    assert p['native_parameters_unchanged'] and p['model_weight_updates'] == p['new_rollouts'] == 0
    assert not p['used_Plus_data'] and not p['shared_files_written']
    assert len(p['rows']) == 142 and len({row['episode'] for row in p['rows']}) == 71
    if not p['heldout_clean_gate_passed']:
        return 'heldout_clean_gate_failed'
    if not p['changed']:
        return 'no_clean_action_change_in_mechanism_check'
    assert read(PROTOCOL_LOCK) == preflight()
    m, protocol = reference.checked()
    assert screen['native_checkpoint_sha256'] == m['historical_native_sha256']
    cap = forecast(write_artifact=False)
    limit = cap['projected_bytes'] + max(0, LIMIT - used_bytes(ASSETS))
    write(OUT / 'capacity.json', dict(utc=now(), prior=cap, projected_bytes=limit, passed=limit<=reference.CAP))
    if limit > reference.CAP:
        return 'waiting_for_actual_team_capacity'
    source_files = [Path(__file__), SCRIPT, SCREEN, PROTOCOL_LOCK, source, CONTRACT, reference.MANIFEST,
                    ROOT / 'alignment/cosmos_eval_shard.py']
    record = dict(utc=now(), case_ids=m['case_ids'], protocol_sha256=protocol['identity_sha256'],
                  native_sha256=screen['native_checkpoint_sha256'], guard_sha256=p['guard_sha256'],
                  renderer_sha256=check_renderer(CONTRACT)['identity_sha256'],
                  source={str(f): sha(f) for f in source_files})
    record['identity_sha256'] = digest(record)
    write(PLAN, record)
    return 'admitted'


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == value for path, value in p['source'].items())
    _, protocol = reference.checked()
    assert p['protocol_sha256'] == protocol['identity_sha256'] and p['case_ids'] == [r['case_id'] for r in protocol['cases']]
    assert Counter(r['suite'] for r in protocol['cases']) == {'clean': 20, 'plus': 120}
    return p, protocol


def proof(shard):
    return OUT / f'verified_shard{shard}.json'


def location(shard, job):
    return OUT / f'shard{shard}/GPU_{job}'


def score(shard):
    import traceback

    import torch

    from v33.common import allocation
    from v34.evaluate_repair import install
    from v34.evaluation_claim import claim
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v110_key_selected_evaluation.policy import Policy
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v124_future_noise_medoid.screen import action_sha, checked as native_plan, restore
    from v125_plus_glass_replay.production_renderer import score_cases

    from .screen import Readout, checked as screen_checked, fit, guard_fingerprints

    class LoggedReadout(Readout):
        def __init__(self, runtime, guard):
            super().__init__(runtime, guard)
            self.events = []

        def __call__(self, features, current):
            values = super().__call__(features, current)
            if self.enabled:
                self.events.append(self.stats)
            return values

    class TrackedPolicy(Policy):
        def reset(self):
            self.runtime.memories.events.clear()
            return super().reset()

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, protocol = checked()
    if shard:
        assert read(proof(0))['eval_plan_sha256'] == p['identity_sha256']
    job = os.environ['SLURM_JOB_ID']
    out = location(shard, job)
    model = dict(arm=ARM, step=5000, sha256=digest(dict(base=p['native_sha256'], fit=p['guard_sha256'])))
    with claim(OUT, ARM, shard):
        out.mkdir(parents=True)
        state = dict(status='running', job=job, node=device['NodeList'], model=model, results=[], eval_plan_sha256=p['identity_sha256'])
        write(out / 'status.json', state)
        try:
            state['reset'] = reset_probe(out / 'reset', protocol)
            native = native_plan()
            rt = restore(out / 'runtime', native)
            guard = fit(rt, screen_checked())
            assert guard_fingerprints(guard) == p['guard_sha256']
            readout = LoggedReadout(rt, guard)
            rt.memories = readout
            for f in native['clean_replay_fixtures'].values():
                assert action_sha(rt.predict_action(fixture_current(f), f['video_seed'])) == f['expected_action_sha256']
            assert rt.teacher is None and rt.model.action_model.routing_trace == list(range(8))*4
            rt.model.eval().requires_grad_(False)
            readout.enabled = True
            policy = TrackedPolicy(rt, ARM)
            install()
            from isolated_render import test_ipc_equivalence

            (out / 'IPC').mkdir()
            state['IPC'] = test_ipc_equivalence(policy, out / 'IPC')
            policy.reset()
            policy.latencies.clear()
            ASSETS.mkdir(parents=True, exist_ok=True)
            budget = Budget(OUT, ASSETS, limit=LIMIT, per_case=reference.CASE_LIMIT, max_active=1)
            state['guard_sha256'] = p['guard_sha256']

            def log(directory, result):
                assert len(readout.events) == (result['steps']+7)//8
                write(directory / 'feature_guard_trace.json', readout.events)

            score_cases(policy, reference.cases_for_shard(protocol, shard), model, protocol, out, ASSETS,
                        budget, state, log, contract=CONTRACT)
            state['status'] = 'completed'
        except BaseException:
            state.update(status='infrastructure_error', error=traceback.format_exc(), no_outcome_imputed=True)
            raise
        finally:
            write(out / 'status.json', state)


def verify(shard, job, p, protocol):
    out = location(shard, job)
    state = read(out / 'status.json')
    assert state['status'] == 'completed' and state['eval_plan_sha256'] == p['identity_sha256']
    assert state['reset']['all_four_exact'] and state['IPC']['bitwise_equal_physical_actions']
    assert state['guard_sha256'] == p['guard_sha256']
    if shard:
        assert read(out / 'renderer/glass_renderer_contract.json')['identity_sha256'] == p['renderer_sha256']
    reference_proof = read(reference.BASE / 'native_reference_equivalence.json')
    historical = reference.historical_rows(reference_proof)
    model = dict(arm='none', step=5000, sha256=p['native_sha256'])
    rows = []
    for case, expected in zip(reference.cases_for_shard(protocol, shard), state['results'], strict=True):
        cid = case['case_id']
        assert cid == expected['case_id']
        destination = ASSETS / 'rollouts' / case['suite'] / cid
        candidate = check_trial(destination, case, state['model'], protocol['identity_sha256'], require_v94_observer=False)
        assert candidate['success'] == expected['success'] and candidate['steps'] == expected['steps']
        logs = read(destination / 'feature_guard_trace.json')
        assert len(logs) == candidate['action_chunks']
        assert all(0 <= x['represented'] <= x['active'] <= 392 and 0. <= x['max_shrink'] <= .300001 for x in logs)
        candidate.update(source='v130 clean-fitted wrist guard direct simulator', intervened_chunks=sum(x['represented']>0 for x in logs))
        original = historical[cid]
        native = check_trial(Path(original['metadata']).parent, case, model, reference_proof['old_protocol_sha256'],
                             require_v94_observer=False)
        assert native['metadata_sha256'] == original['metadata_sha256']
        rows.extend((native, candidate))
    write(proof(shard), dict(job=job, eval_plan_sha256=p['identity_sha256'], rows=rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = OUT / 'dispatch.json'
        state = read(path) if path.exists() else dict(jobs={})
        screen_job = read(BASE / 'submission.json')['job']

        def commit(status):
            state.update(status=status, utc=now(), cpu_job=os.environ['SLURM_JOB_ID'], screen_job=screen_job)
            write(path, state)

        while not PLAN.exists():
            seen = observe(screen_job)
            if seen[0] in reference.LIVE:
                commit('waiting_for_clean_gpu_screen')
                time.sleep(40)
            elif seen == ('COMPLETED', '0:0'):
                status = admit(screen_job)
                commit(status)
                if status == 'waiting_for_actual_team_capacity':
                    time.sleep(120)
                elif status != 'admitted':
                    return
            else:
                commit('clean_screen_terminal_requires_review')
                return
        p, protocol = checked()
        for shard in range(7):
            while not proof(shard).exists():
                key = str(shard)
                current = state['jobs'].get(key)
                if current:
                    seen = observe(current)
                    if seen == ('COMPLETED', '0:0'):
                        verify(shard, current, p, protocol)
                        commit('verified_shard')
                        break
                    if seen[0] not in reference.LIVE:
                        commit('terminal_shard_requires_review')
                        return
                else:
                    new = submit(['--time-min=00:35:00', '--nodelist=' + NODES[0], str(SCRIPT), key])
                    if new:
                        state['jobs'][key] = new
                        commit('submitted_shard')
                time.sleep(30)
        rows = [row for shard in range(7) for row in read(proof(shard))['rows']]
        assert len(rows) == len({(r['arm'],r['case_id']) for r in rows}) == 280
        metrics = {}
        for group in ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise'):
            sub = [r for r in rows if r['category']==group or (group=='OOD' and r['suite']=='plus')]
            metrics[group] = dict(**paired(sub, 'none', ARM), successes=Counter(r['arm'] for r in sub if r['success']),
                                  task_cluster_95pp=cluster_interval(sub, 'none', ARM))
        write(OUT / 'summary.json', dict(utc=now(), eval_plan_sha256=p['identity_sha256'], metrics=metrics, rows=rows))
        commit('all_fixed_rows_verified')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--shard', type=int, choices=range(7))
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    if args.freeze:
        assert not PROTOCOL_LOCK.exists()
        write(PROTOCOL_LOCK, preflight())
        print('Verified and fixed 20 clean and 120 Plus development case IDs.')
    elif args.shard is None:
        dispatch()
    else:
        score(args.shard)
