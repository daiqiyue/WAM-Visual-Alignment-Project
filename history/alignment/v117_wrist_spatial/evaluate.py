"""Run a fixed 20-case shard with canonical renderer and action guards."""
from argparse import ArgumentParser
import multiprocessing
import os
import traceback

import torch

from v3.evaluate import run_trial
from v33.common import allocation, now, write
from v33.evaluate import render_server
from v34.evaluate_repair import install
from v34.evaluation_claim import claim
from v80_native7500_evaluation.evaluate import validate_result
from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
from v110_key_selected_evaluation.policy import Policy
from v112_fresh_head_evaluation.budget import Budget
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer

from .closed_loop import ARM, EVAL, FAMILY, OUTPUT, cases_for_shard, checked_evaluation, restore
from .production import read


def run(shard):
    m, protocol, p, native = checked_evaluation()
    admission = read(EVAL / 'capacity_admission.json')
    assert admission['status'] == 'admitted_fixed_wrist_evaluation' and admission['measurement']['passed']
    assert admission['identity_sha256'] == m['identity_sha256']
    if shard:
        gate = read(EVAL / 'clean_results/summary.json')
        assert gate['status'] == 'verified_wrist_clean_development' and gate['valid_trials'] == 20
        assert gate['manifest_sha256'] == m['identity_sha256'] and gate['checkpoint_sha256'] == m['checkpoint_sha256']
    cases = cases_for_shard(m, protocol, shard)
    suite = cases[0]['suite']
    root = OUTPUT / 'rollouts' / suite
    root.mkdir(parents=True, exist_ok=True)
    budget = Budget(EVAL, OUTPUT, limit=m['storage_limit_bytes'], per_case=m['per_case_bytes'], max_active=1)
    with claim(EVAL, ARM, shard):
        out = EVAL / 'evaluation' / ARM / f'shard{shard}'
        out.mkdir(parents=True, exist_ok=False)
        path = out / 'status.json'
        job = os.environ['SLURM_JOB_ID']
        status = dict(status='running', GPU_job=job, family=FAMILY, manifest_sha256=m['identity_sha256'],
                      shard=shard, results=[], utc=now())
        write(path, status)
        try:
            start = OUTPUT / 'preflight' / f'shard{shard}'
            status['renderer_preflight'] = reset_probe(start / 'reset', protocol)
            runtime, selected, contract = restore(out, p, native)
            assert selected['sha256'] == m['checkpoint_sha256'] and selected['step'] == m['checkpoint_step']
            status['inference_contract'] = contract
            policy = Policy(runtime, ARM)
            install()
            from isolated_render import test_ipc_equivalence

            (start / 'IPC').mkdir()
            status['IPC'] = test_ipc_equivalence(policy, start / 'IPC')
            policy.latencies.clear()
            policy.reset()
            assert policy.calls == 0 and not runtime.reference_cache
            context = multiprocessing.get_context('spawn')
            parent, child = context.Pipe()
            renderer = context.Process(target=render_server, args=(child, suite, str(out / 'renderer'), runtime.mode))
            renderer.start()
            child.close()
            try:
                for case in cases:
                    key = case['case_id']
                    dest = root / key
                    assert not dest.exists()
                    with budget.trial(ARM + '_' + key):
                        dest.mkdir()
                        provenance = dict(arm=ARM, case_id=key, family=FAMILY, checkpoint_sha256=selected['sha256'],
                                          checkpoint_step=selected['step'], protocol_sha256=protocol['identity_sha256'],
                                          manifest_sha256=m['identity_sha256'])
                        write(dest / 'trial_contract.json', dict(provenance, spec=case['spec'], started_job_id=job))
                        policy.dest, policy.case_id = dest, key
                        offset = len(policy.latencies)
                        result = run_trial(policy, renderer, parent, case['spec'], dest)
                        validate_result(dest, result, case, selected, protocol)
                        result.update(provenance, GPU_job=job, task_index=case['task_index'], suite=suite,
                                      category=case['category'], online_teacher=False)
                        write(dest / 'metadata.json', result)
                        write(dest / 'policy_timing.json', dict(seconds=policy.latencies[offset:], online_teacher=False))
                    status['results'].append(dict(case_id=key, success=result['success'], steps=result['steps']))
                    write(path, status)
                    print('WRIST_ROLLOUT', key, result['success'], result['steps'], flush=True)
            finally:
                stop_renderer(renderer, parent)
            assert len(status['results']) == len(cases)
            status['status'] = 'completed'
        except Exception:
            status.update(status='infrastructure_error', error=traceback.format_exc(), no_outcome_imputed=True)
            raise
        finally:
            write(path, dict(status, finished_utc=now()))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--shard', type=int, choices=range(7), required=True)
    options = parser.parse_args()
    allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    run(options.shard)
