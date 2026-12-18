"""Execute one locked shard using the original reset, renderer and action rules."""
from argparse import ArgumentParser
import multiprocessing
import os
import traceback

import torch

from v3.evaluate import run_trial
from v33.common import allocation, now, sha, write
from v33.evaluate import render_server
from v34.evaluate_repair import install
from v34.evaluation_claim import claim
from v80_native7500_evaluation.evaluate import validate_result
from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
from v110_key_selected_evaluation.policy import Policy
from v112_fresh_head_evaluation.budget import Budget

from .closed_loop import ARM, EVAL, FAMILY, OUTPUT, cases_for_shard, checked_evaluation, restore
from .production import BASE, checked_plan, read


def stop_renderer(process, parent):
    if process.is_alive():
        try:
            parent.send(('stop',))
        except (BrokenPipeError, EOFError):
            pass
        process.join(5)
    if process.is_alive():
        process.terminate()
        process.join(5)
    parent.close()


def run_cases(runtime, policy, cases, model, protocol, manifest, budget, status, status_path):
    suite = cases[0]['suite']
    assert all(c['suite'] == suite for c in cases)
    root = OUTPUT / 'rollouts' / ARM / suite
    root.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context('spawn')
    parent, child = context.Pipe()
    renderer = context.Process(target=render_server, args=(child, suite, str(root), runtime.mode))
    renderer.start()
    child.close()
    try:
        for case in cases:
            key = case['case_id']
            dest = root / key
            assert not dest.exists(), 'Preserve existing valid outcome or unresolved attempt'
            with budget.trial(ARM + '_' + key):
                dest.mkdir()
                provenance = dict(arm=ARM, case_id=key, family=FAMILY, checkpoint_sha256=model['sha256'],
                                  checkpoint_step=model['step'], protocol_sha256=protocol['identity_sha256'],
                                  manifest_sha256=manifest['identity_sha256'])
                write(dest / 'trial_contract.json', dict(provenance, spec=case['spec'],
                      started_job_id=status['GPU_job'], started_utc=now()))
                policy.dest, policy.case_id = dest, key
                offset = len(policy.latencies)
                result = run_trial(policy, renderer, parent, case['spec'], dest)
                validate_result(dest, result, case, model, protocol)
                result.update(provenance, suite=suite, category=case['category'], task_index=case['task_index'],
                              job_id=status['GPU_job'])
                write(dest / 'policy_timing.json', dict(seconds=policy.latencies[offset:], online_teacher=False))
                write(dest / 'metadata.json', result)
            status['results'].append(dict(case_id=key, success=result['success'], steps=result['steps']))
            write(status_path, status)
            print('CLOSED_LOOP', key, result['success'], result['steps'], flush=True)
    finally:
        stop_renderer(renderer, parent)


def main():
    parser = ArgumentParser()
    parser.add_argument('--shard', type=int, choices=range(7), required=True)
    args = parser.parse_args()
    allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    manifest, protocol = checked_evaluation()
    admission = read(EVAL / 'capacity_admission.json')
    assert admission['passed'] and admission['manifest_sha256'] == manifest['identity_sha256']
    assert admission['production_verification_sha256'] == sha(BASE / 'production_verified.json')
    if args.shard:
        gate = read(EVAL / 'clean_results/summary.json')
        assert gate['status'] == 'verified_clean_spatial_development' and gate['valid_trials'] == 20
        assert gate['manifest_sha256'] == manifest['identity_sha256']
        assert gate['checkpoint_sha256'] == admission['checkpoint_sha256']
    cases = cases_for_shard(manifest, protocol, args.shard)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    budget = Budget(EVAL, OUTPUT, limit=manifest['storage_limit_bytes'],
                    per_case=manifest['per_case_bytes'], max_active=1)
    with claim(EVAL, ARM, args.shard):
        out = EVAL / 'evaluation' / ARM / f'shard{args.shard}'
        out.mkdir(parents=True, exist_ok=False)
        status_path = out / 'status.json'
        status = dict(status='running', family=FAMILY, shard=args.shard, GPU_job=os.environ['SLURM_JOB_ID'],
                      manifest_sha256=manifest['identity_sha256'], results=[], started_utc=now())
        write(status_path, status)
        try:
            preflight = OUTPUT / 'preflight' / f'shard{args.shard}'
            status['renderer_probe'] = reset_probe(preflight / 'reset', protocol)
            runtime, contract, model = restore(out, checked_plan())
            assert model['sha256'] == admission['checkpoint_sha256'] and model['step'] == admission['step']
            status['inference_contract'] = contract
            policy = Policy(runtime, ARM)
            install()
            from isolated_render import test_ipc_equivalence

            ipc = preflight / 'IPC'
            ipc.mkdir()
            status['IPC'] = test_ipc_equivalence(policy, ipc)
            policy.latencies.clear()
            policy.reset()
            assert policy.calls == 0 and not runtime.reference_cache
            torch.cuda.reset_peak_memory_stats()
            write(status_path, status)
            run_cases(runtime, policy, cases, model, protocol, manifest, budget, status, status_path)
            assert len(status['results']) == 20
            status.update(status='completed', peak_torch_allocated_bytes=torch.cuda.max_memory_allocated())
        except Exception:
            status.update(status='infrastructure_error', error=traceback.format_exc(), no_policy_failure_imputed=True)
            raise
        finally:
            status['finished_utc'] = now()
            write(status_path, status)


if __name__ == '__main__':
    main()
