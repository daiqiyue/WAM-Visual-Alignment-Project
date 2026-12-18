"""Run the clean-selected inference change on the fixed development manifest."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import time

from v33.common import ROOT, SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired, read
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import Budget, used_bytes
from v121_adapter_interpolation import evaluation as reference
from v122_effective_video_merge.recover_interpolated import NODES
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as renderer_checked
from v134_wrist_appearance_basis.development import total_capacity


BASE = Path(__file__).resolve().parent
OUT = BASE / 'development'
PLAN = OUT / 'plan.json'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v135_video_noise_factorization'
LIMIT = 450_000_000


def finished_reservation(directory, arm):
    summary = directory / 'summary.json'
    rows = read(summary)['rows']
    assert len(rows) == len({(row['arm'], row['case_id']) for row in rows}) == 280
    assert Counter((r['arm'], r['suite']) for r in rows) == Counter({
        (arm, 'clean'): 20, (arm, 'plus'): 120, ('none', 'clean'): 20, ('none', 'plus'): 120})
    jobs = []
    for shard in range(7):
        proof = read(directory / f'verified_shard{shard}.json')
        assert len(proof['rows']) == 40
        job = str(proof['job'])
        assert observe(job) == ('COMPLETED', '0:0')
        jobs.append(job)
    return dict(summary_sha256=sha(summary), jobs=jobs)


def admit():
    manifest, protocol = reference.checked()
    clean_path = BASE / 'verified_clean_factorization.json'
    clean = read(clean_path)
    assert observe(clean['job']) == ('COMPLETED', '0:0')
    assert clean['windows'] == 142 and clean['holdout_episodes'] == 71 and clean['new_rollouts'] == 0
    candidate = clean['candidate_for_fixed_development']
    assert candidate in ('future_only', 'observation_only')
    assert manifest['historical_native_sha256'] == read(BASE / 'plan.json')['checkpoint']
    assert Counter(c['suite'] for c in protocol['cases']) == {'clean': 20, 'plus': 120}
    with storage_snapshot_lock():
        base = total_capacity()
        forecast = base['prior']['measured']
        old = ROOT / 'alignment'
        finished = {
            'medoid': finished_reservation(old / 'v124_future_noise_medoid/development', 'future_noise_medoid'),
            'motion_prior': finished_reservation(old / 'v128_clean_motion_prior/adaptive_development', 'adaptive_motion_prior'),
        }
        retired = {'medoid': forecast['baseline']['medoid'], 'motion_prior': forecast['active_guard_remaining']}
        projected = base['projected_bytes'] - sum(retired.values()) + max(0, LIMIT - used_bytes(ASSETS))
        cap = dict(utc=now(), projected_bytes=projected, hard_cap=reference.CAP, retired_unused=retired,
                   finished=finished, original=base, passed=projected <= reference.CAP)
        write(OUT / 'capacity.json', cap)
        if not cap['passed']:
            return False
        files = (Path(__file__), BASE / 'DEVELOPMENT_GPU.sbatch', BASE / 'probe.py', BASE / 'plan.json',
                 clean_path, reference.MANIFEST, CONTRACT, ROOT / 'alignment/cosmos_eval_shard.py')
        p = dict(utc=now(), clean_selection=candidate, native=manifest['historical_native_sha256'],
                 protocol=protocol['identity_sha256'], cases=manifest['case_ids'], renderer=renderer_checked(CONTRACT)['identity_sha256'],
                 capacity_sha256=sha(OUT / 'capacity.json'), sources={str(path): sha(path) for path in files})
        p['identity_sha256'] = digest(p)
        write(PLAN, p)
    return True


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in p['sources'].items())
    assert sha(OUT / 'capacity.json') == p['capacity_sha256'] and read(OUT / 'capacity.json')['passed']
    _, protocol = reference.checked()
    assert p['protocol'] == protocol['identity_sha256'] and p['cases'] == [case['case_id'] for case in protocol['cases']]
    return p, protocol


def model(p):
    return dict(arm=p['clean_selection'], step=5000, sha256=digest(dict(native=p['native'], plan=p['identity_sha256'])))


def proof(shard):
    return OUT / f'verified_shard{shard}.json'


def location(shard, job):
    return OUT / f'shard{shard}/GPU_{job}'


def score(shard):
    import traceback

    import torch
    import numpy as np

    from isolated_render import test_ipc_equivalence
    from v33.common import allocation
    from v34.evaluate_repair import install
    from v34.evaluation_claim import claim
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v110_key_selected_evaluation.policy import Policy
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v124_future_noise_medoid.consensus import DRAW_OFFSETS, choose
    from v124_future_noise_medoid import screen as native
    from v125_plus_glass_replay.production_renderer import score_cases

    from .probe import RULES, sample_draws

    class SelectedRuntime:
        def __init__(self, base, name):
            self.base = base
            self.rule = {name: RULES[name]}
            self.pairs = RULES[name]
            self.events = []

        def __getattr__(self, key):
            return getattr(self.base, key)

        def predict_action(self, current, seed):
            blocks, _, _ = sample_draws(self.base, current, seed, self.rule)
            physical = np.stack([blocks[pair] for pair in self.pairs])
            chosen, result, costs = choose(physical, self.base.adapter.stats)
            self.events.append(dict(action_seed=seed+1, chosen=chosen, costs=costs.tolist(),
                draws=[[seed+DRAW_OFFSETS[a], seed+DRAW_OFFSETS[b]] for a, b in self.pairs],
                action_hashes=[native.action_sha(chunk) for chunk in physical]))
            return result

    class PolicyWithTrace(Policy):
        def reset(self):
            self.runtime.events.clear()
            return super().reset()

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, protocol = checked()
    if shard:
        assert read(proof(0))['eval_plan_sha256'] == p['identity_sha256']
    arm = model(p)
    job = os.environ['SLURM_JOB_ID']
    out = location(shard, job)
    with claim(OUT, arm['arm'], shard):
        out.mkdir(parents=True)
        status = dict(status='running', phase='renderer', job=job, node=device['NodeList'], model=arm,
                      results=[], eval_plan_sha256=p['identity_sha256'])
        try:
            status['renderer'] = reset_probe(out / 'reset', protocol)
            prior = native.checked()
            base = native.restore(out / 'runtime', prior)
            assert base.teacher is None and prior['checkpoint_sha256'] == p['native']
            for fixture in prior['clean_replay_fixtures'].values():
                action = base.predict_action(fixture_current(fixture), fixture['video_seed'])
                assert native.action_sha(action) == fixture['expected_action_sha256']
            base.model.eval().requires_grad_(False)
            runtime = SelectedRuntime(base, arm['arm'])
            policy = PolicyWithTrace(runtime, arm['arm'])
            install()
            (out / 'IPC').mkdir()
            status['IPC'] = test_ipc_equivalence(policy, out / 'IPC')
            policy.reset()
            policy.latencies.clear()
            budget = Budget(OUT, ASSETS, limit=LIMIT, per_case=reference.CASE_LIMIT, max_active=1)

            def save_trace(dst, result):
                assert len(runtime.events) == (result['steps'] + 7) // 8
                write(dst / 'factor_draws.json', runtime.events)

            cases = reference.cases_for_shard(protocol, shard)
            score_cases(policy, cases, arm, protocol, out, ASSETS, budget, status, save_trace, contract=CONTRACT)
            status['status'] = 'completed'
        except BaseException:
            status.update(status='infrastructure_error', error=traceback.format_exc())
            raise
        finally:
            write(out / 'status.json', status)


def audit(shard, job, p, protocol):
    out = location(shard, job)
    s = read(out / 'status.json')
    arm = model(p)
    assert s['status'] == 'completed' and s['eval_plan_sha256'] == p['identity_sha256'] and s['model'] == arm
    assert s['renderer']['all_four_exact'] and s['IPC']['bitwise_equal_physical_actions']
    if shard:
        assert read(out / 'renderer/glass_renderer_contract.json')['identity_sha256'] == p['renderer']
    previous = read(reference.BASE / 'native_reference_equivalence.json')
    originals = reference.historical_rows(previous)
    native = dict(arm='none', step=5000, sha256=p['native'])
    rows = []
    offsets = read(BASE / 'plan.json')['offsets']
    pairs = read(BASE / 'plan.json')['rules'][arm['arm']]
    for case, actual in zip(reference.cases_for_shard(protocol, shard), s['results'], strict=True):
        cid = case['case_id']
        assert cid == actual['case_id']
        dest = ASSETS / 'rollouts' / case['suite'] / cid
        row = check_trial(dest, case, arm, protocol['identity_sha256'], require_v94_observer=False)
        assert row['success'] == actual['success'] and row['steps'] == actual['steps']
        assert read(dest / 'metadata.json')['eval_plan_sha256'] == p['identity_sha256']
        draws = read(dest / 'factor_draws.json')
        trace = [json.loads(line) for line in (dest / 'action_trace.jsonl').read_text().splitlines()]
        for draw, chunk in zip(draws, trace, strict=True):
            seed = chunk['video_seed']
            assert draw['draws'] == [[seed + offsets[a], seed + offsets[b]] for a, b in pairs]
            assert draw['action_seed'] == chunk['action_seed'] == seed+1
            assert draw['chosen'] == min(range(3), key=draw['costs'].__getitem__)
            assert draw['action_hashes'][draw['chosen']] == chunk['action_sha256']
        old = originals[cid]
        baseline = check_trial(Path(old['metadata']).parent, case, native, previous['old_protocol_sha256'], require_v94_observer=False)
        assert all(str(baseline[key]) == old[key] for key in ('metadata_sha256', 'executed_action_array_sha256'))
        rows.extend((baseline, dict(row, selected_alternate_chunks=sum(d['chosen'] > 0 for d in draws))))
    assert len(rows) == 40
    write(proof(shard), dict(job=job, eval_plan_sha256=p['identity_sha256'], rows=rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'dispatch.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = OUT / 'dispatch.json'
        state = read(path) if path.exists() else dict(jobs={})

        def save(status):
            state.update(utc=now(), status=status, cpu=os.environ['SLURM_JOB_ID'])
            write(path, state)

        while not PLAN.exists():
            save('checking_team_capacity')
            if admit():
                break
            save('waiting_for_team_capacity')
            time.sleep(60)
        p, protocol = checked()
        for shard in range(7):
            key = str(shard)
            while not proof(shard).exists():
                job = state['jobs'].get(key)
                if job:
                    seen = observe(job)
                    if seen == ('COMPLETED', '0:0'):
                        audit(shard, job, p, protocol)
                        save('independently_verified_shard')
                        break
                    if seen[0] not in reference.LIVE:
                        state['terminal_shard'] = [shard, job, *seen]
                        save('shard_requires_review')
                        return
                else:
                    job = submit(['--time-min=00:42:00', '--nodelist=' + NODES[0], str(BASE / 'DEVELOPMENT_GPU.sbatch'), key])
                    if job:
                        state['jobs'][key] = job
                        save('submitted_fixed_development_shard')
                time.sleep(30)
        rows = [r for shard in range(7) for r in read(proof(shard))['rows']]
        assert len(rows) == len({(r['arm'], r['case_id']) for r in rows}) == 280
        arm = p['clean_selection']
        metrics = {}
        for group in ('Clean', 'OOD', 'Light Conditions', 'Background Textures', 'Sensor Noise'):
            sub = [r for r in rows if r['category'] == group or (group == 'OOD' and r['suite'] == 'plus')]
            metrics[group] = dict(**paired(sub, 'none', arm), successes={a: sum(r['success'] for r in sub if r['arm'] == a) for a in ('none', arm)},
                                  task_cluster_95pp=cluster_interval(sub, 'none', arm))
        write(OUT / 'summary.json', dict(utc=now(), eval_plan_sha256=p['identity_sha256'], metrics=metrics, rows=rows))
        save('completed_all_fixed_development_cases')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--shard', type=int, choices=range(7))
    args = parser.parse_args()
    dispatch() if args.shard is None else score(args.shard)
