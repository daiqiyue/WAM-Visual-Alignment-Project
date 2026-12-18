"""Evaluate the clean-fitted guard against the matching archived native policy."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import os
from pathlib import Path
import time

from v33.common import ROOT, SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import Budget, used_bytes
from v121_adapter_interpolation import evaluation as reference
from v122_effective_video_merge.recover_interpolated import NODES
from v125_plus_glass_replay.production_renderer import CONTRACT

from .adaptive import BASE, PLAN as SCREEN, checked as screen_checked


OUT = BASE / 'adaptive_development'
PLAN = OUT / 'plan.json'
CONTROL_DIAGNOSTIC = BASE / 'adaptive_closedloop_diagnostic.json'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v128_adaptive_motion_prior'
ARM = 'adaptive_motion_prior'
LIMIT = 475_000_000


def read(path):
    import json

    return json.loads(Path(path).read_text())


def admit(job):
    from v126_future_noise_consistency.production import capacity

    path = BASE / f'ADAPTIVE_{job}/completed.json'
    result = read(path)
    p = screen_checked()
    assert result['status'] == 'completed_clean_only_adaptive_prior_screen' and result['plan_sha256'] == p['identity_sha256']
    assert result['native_action_replays_exact'] and result['no_checkpoint_change'] and not result['Plus_selection_or_rollouts']
    assert sha(path.with_name('thresholds.json')) == result['thresholds_sha256']
    if not result['eligible_for_paired_clean_closedloop']:
        if not CONTROL_DIAGNOSTIC.exists():
            return 'did_not_pass_independent_clean_screen'
        decision = read(CONTROL_DIAGNOSTIC)
        assert decision['screen_result_sha256'] == sha(path) and decision['clean_screen_passed'] is False
        assert decision['train_plan_sha256'] == p['identity_sha256'] and decision['locked_case_counts'] == {'clean': 20, 'Plus': 120}
        assert decision['post_screen_threshold_tuning'] is False
    manifest, protocol = reference.checked()
    assert manifest['historical_native_sha256'] == p['native_checkpoint_sha256']
    with storage_snapshot_lock():
        shared = capacity()
        projected = shared['projected_bytes'] + max(0, LIMIT - used_bytes(ASSETS))
        allowed = projected <= reference.CAP
        write(OUT / 'capacity.json', dict(utc=now(), capacity=shared, projected_bytes=projected, passed=allowed))
    if not allowed:
        return 'waiting_for_shared_capacity'
    source = [Path(__file__), BASE / 'ADAPTIVE_DEVELOPMENT_GPU.sbatch', SCREEN, path, CONTRACT, reference.MANIFEST,
              ROOT / 'alignment/cosmos_eval_shard.py']
    if not result['eligible_for_paired_clean_closedloop']:
        source.append(CONTROL_DIAGNOSTIC)
    m = dict(utc=now(), fixed_thresholds=result['thresholds'], plan_sha256=p['identity_sha256'], validation_source=str(path),
             capacity_bytes=projected, native_sha256=p['native_checkpoint_sha256'], fixtures=p['native_replay_fixtures'],
             protocol_sha256=protocol['identity_sha256'], case_ids=manifest['case_ids'],
             clean_offline_screen_passed=result['eligible_for_paired_clean_closedloop'],
             source={str(f): sha(f) for f in source})
    m['identity_sha256'] = digest(m)
    write(PLAN, m)
    return 'admitted_fixed_clean_and_Plus_pairs'


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == h for path, h in p['source'].items())
    _, protocol = reference.checked()
    assert protocol['identity_sha256'] == p['protocol_sha256'] and [r['case_id'] for r in protocol['cases']] == p['case_ids']
    return p, protocol


def proof(shard):
    return OUT / f'verified_shard{shard}.json'


def location(shard, job):
    return OUT / f'shard{shard}' / f'GPU_{job}'


def evaluate(shard):
    import traceback

    import numpy as np
    import torch

    from v6.data import Windows
    from v33.common import allocation
    from v34.evaluate_repair import install as install_ipc
    from v34.evaluation_claim import claim
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v110_key_selected_evaluation.policy import Policy
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v124_future_noise_medoid.screen import action_sha, checked as native_plan, restore
    from v125_plus_glass_replay.production_renderer import score_cases

    from .adaptive import guarded
    from .retrieval import fit

    class GuardRuntime:
        def __init__(self, base, banks, thresholds):
            self.base, self.banks, self.thresholds = base, banks, thresholds
            self.previous = None
            self.events = []

        def __getattr__(self, name):
            return getattr(self.base, name)

        def predict_action(self, current, seed):
            action = self.base.predict_action(current, seed)
            task = self.banks[current.instruction.strip().lower()]
            scope = 'first' if self.previous is None else 'interior'
            prior, _ = task.predict(current.proprio, self.previous)
            blended, record = guarded(action, prior, self.base.adapter.stats, self.thresholds[scope])
            self.events.append(dict(record, scope=scope, seed=seed, baseline_sha256=action_sha(action),
                                    action_sha256=action_sha(blended)))
            self.previous = current.proprio.copy()
            return blended

    class GuardPolicy(Policy):
        def action(self, current, seed):
            if self.calls == 0:
                # The native IPC probe restarts calls without invoking reset().
                self.runtime.previous = None
                self.runtime.events.clear()
            return super().action(current, seed)

        def reset(self):
            self.runtime.previous = None
            self.runtime.events.clear()
            original = super().reset()
            return dict(original, prior_history_reset=True)

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, protocol = checked()
    if shard:
        assert read(proof(0))['eval_plan_sha256'] == p['identity_sha256']
    model = dict(arm=ARM, step=5000, sha256=digest(dict(native=p['native_sha256'], guard=p['identity_sha256'])))
    job = os.environ['SLURM_JOB_ID']
    out = location(shard, job)
    with claim(OUT, ARM, shard):
        out.mkdir(parents=True)
        state = dict(status='running', phase='renderer', job=job, node=device['NodeList'], results=[], model=model,
                     eval_plan_sha256=p['identity_sha256'])
        write(out / 'status.json', state)
        try:
            state['renderer'] = reset_probe(out / 'reset', protocol)
            state['phase'] = 'restore'
            baseline = restore(out / 'runtime', native_plan())
            actions = {name: action_sha(baseline.predict_action(fixture_current(f), f['video_seed'])) for name, f in p['fixtures'].items()}
            assert actions == {name: f['expected_action_sha256'] for name, f in p['fixtures'].items()}
            assert baseline.teacher is None
            baseline.model.eval().requires_grad_(False)
            policy = GuardPolicy(GuardRuntime(baseline, fit(Windows('train')), p['fixed_thresholds']), ARM)
            install_ipc()
            from isolated_render import test_ipc_equivalence

            (out / 'IPC').mkdir()
            state['IPC'] = test_ipc_equivalence(policy, out / 'IPC')
            assert policy.reset()['prior_history_reset'] and policy.runtime.previous is None
            policy.latencies.clear()
            cases = reference.cases_for_shard(protocol, shard)
            ASSETS.mkdir(parents=True, exist_ok=True)
            budget = Budget(OUT, ASSETS, limit=LIMIT, per_case=reference.CASE_LIMIT, max_active=1)

            def log(dst, result):
                events = policy.runtime.events
                assert len(events) == (result['steps'] + 7) // 8 and events[0]['scope'] == 'first'
                write(dst / 'guard_trace.json', events)

            score_cases(policy, cases, model, protocol, out, ASSETS, budget, state, log, contract=CONTRACT)
            state['status'] = 'completed'
        except BaseException:
            state.update(status='infrastructure_error', error=traceback.format_exc(), no_outcome_imputed=True)
            raise
        finally:
            write(out / 'status.json', state)


def verify(shard, job, p, protocol):
    import json

    state = read(location(shard, job) / 'status.json')
    assert state['status'] == 'completed' and state['eval_plan_sha256'] == p['identity_sha256']
    assert state['renderer']['all_four_exact'] and state['IPC']['bitwise_equal_physical_actions']
    native = read(reference.BASE / 'native_reference_equivalence.json')
    historical = reference.historical_rows(native)
    base = dict(arm='none', step=5000, sha256=native['old_5k'])
    cases = reference.cases_for_shard(protocol, shard)
    assert len(cases) == len(state['results']) == 20
    rows = []
    for case, result in zip(cases, state['results'], strict=True):
        cid = case['case_id']
        assert cid == result['case_id']
        dst = ASSETS / 'rollouts' / case['suite'] / cid
        candidate = check_trial(dst, case, state['model'], protocol['identity_sha256'], require_v94_observer=False)
        assert candidate['success'] == result['success'] and candidate['steps'] == result['steps']
        assert read(dst / 'reset.json')['prior_history_reset']
        with (dst / 'action_trace.jsonl').open() as stream:
            trace = [json.loads(line) for line in stream]
        for i, (event, recorded) in enumerate(zip(read(dst / 'guard_trace.json'), trace, strict=True)):
            scope = 'first' if i == 0 else 'interior'
            assert event['scope'] == scope and event['seed'] == recorded['video_seed']
            assert event['calibrated_threshold'] == p['fixed_thresholds'][scope]
            assert event['action_sha256'] == recorded['action_sha256']
            if event['alpha'] == 0.:
                assert event['action_sha256'] == event['baseline_sha256']
        old = historical[cid]
        restored = check_trial(Path(old['metadata']).parent, case, base, native['old_protocol_sha256'], require_v94_observer=False)
        assert restored['metadata_sha256'] == old['metadata_sha256'] and restored['executed_action_array_sha256'] == old['executed_action_array_sha256']
        rows.extend((candidate, restored))
    write(proof(shard), dict(job=job, eval_plan_sha256=p['identity_sha256'], rows=rows))


def summarize(p):
    all_rows = [r for i in range(7) for r in read(proof(i))['rows']]
    assert len(all_rows) == len({(r['arm'], r['case_id']) for r in all_rows}) == 280
    groups = {}
    for scope in ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise'):
        sub = [r for r in all_rows if r['category'] == scope or (scope == 'OOD' and r['suite'] == 'plus')]
        groups[scope] = dict(**paired(sub, 'none', ARM), successes=Counter(r['arm'] for r in sub if r['success']),
                             task_cluster_95pp=cluster_interval(sub, 'none', ARM))
    write(OUT / 'summary.json', dict(utc=now(), plan_sha256=p['identity_sha256'], metrics=groups, rows=all_rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = OUT / 'dispatch.json'
        outcome = read(file) if file.exists() else dict(jobs={})

        def commit(value):
            outcome.update(utc=now(), status=value, cpu_job=os.environ['SLURM_JOB_ID'])
            write(file, outcome)

        while not PLAN.exists():
            job = read(BASE / 'adaptive_submission.json')['stdout'].split(';')[0]
            observed = observe(job)
            if observed == ('COMPLETED', '0:0'):
                status = admit(job)
                commit(status)
                if status != 'admitted_fixed_clean_and_Plus_pairs':
                    return
            elif observed[0] in reference.LIVE:
                commit('waiting_for_actual_clean_screen')
                time.sleep(30)
            else:
                commit('clean_screen_terminal_preserved')
                return
        p, protocol = checked()
        for shard in range(7):
            if proof(shard).exists():
                continue
            slot = str(shard)
            while not proof(shard).exists():
                current = outcome['jobs'].get(slot)
                if current is None:
                    job = submit(['--time-min=00:40:00', '--nodelist=' + NODES[0], str(BASE / 'ADAPTIVE_DEVELOPMENT_GPU.sbatch'), str(shard)])
                    if job:
                        outcome['jobs'][slot] = job
                        commit('submitted_fixed_shard')
                else:
                    observed = observe(current)
                    if observed == ('COMPLETED', '0:0'):
                        verify(shard, current, p, protocol)
                        commit('independently_verified_shard')
                        break
                    if observed[0] not in reference.LIVE:
                        commit('terminal_shard_preserved_for_review')
                        return
                time.sleep(25)
        summarize(p)
        commit('completed_all_fixed_rollouts')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--shard', type=int, choices=range(7))
    args = parser.parse_args()
    dispatch() if args.shard is None else evaluate(args.shard)
