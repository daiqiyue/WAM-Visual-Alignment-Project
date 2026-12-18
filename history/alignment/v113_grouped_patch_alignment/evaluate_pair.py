"""Run one locked slice of the matched experiment with the proven simulator path."""
from argparse import ArgumentParser
import json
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
from v112_fresh_head_evaluation.budget import Budget
from v112_fresh_head_evaluation.policy import Policy

from .deployment import restore
from .evaluation_manifest import ARMS, FAMILY, checked_evaluation
from .train_pair import ASSETS, BASE

EVAL = BASE / 'closed_loop'
OUTPUT = ASSETS / 'closed_loop'


def load_admission(path, manifest, training_file):
    admission = json.loads(path.read_text())
    assert admission['passed'] and admission['manifest_sha256'] == manifest['identity_sha256']
    assert admission['training_receipt_sha256'] == sha(training_file)
    assert admission['used_bytes'] + admission['anticipated_bytes'] <= admission['cap_bytes'] == 400_000_000_000
    assert admission['storage_limit_bytes'] > admission['per_case_bytes'] > 0
    return admission


def case_slice(manifest, protocol, shard):
    assert 0 <= shard < 7
    start = shard * 20
    cases = protocol['cases'][start:start + 20]
    assert len(cases) == 20 and [case['case_id'] for case in cases] == manifest['ordered_case_ids'][start:start + 20]
    return cases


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


def run_cases(runtime, model, policy, cases, protocol, manifest, budget, status, output):
    context = multiprocessing.get_context('spawn')
    job = os.environ['SLURM_JOB_ID']
    for suite in sorted({case['suite'] for case in cases}):
        root = OUTPUT / 'rollouts' / model['arm'] / suite
        root.mkdir(parents=True, exist_ok=True)
        parent, child = context.Pipe()
        process = context.Process(target=render_server, args=(child, suite, str(root), runtime.mode))
        process.start()
        child.close()
        try:
            for case in (case for case in cases if case['suite'] == suite):
                key = case['case_id']
                dest = root / key
                with budget.trial(model['arm'] + '_' + key):
                    dest.mkdir()  # Never overwrite a valid trial or an unresolved attempt.
                    contract = dict(arm=model['arm'], case_id=key, spec=case['spec'],
                                    checkpoint_sha256=model['sha256'], checkpoint_step=model['step'],
                                    protocol_sha256=protocol['identity_sha256'], manifest_sha256=manifest['identity_sha256'],
                                    evaluation_family=FAMILY, started_job_id=job, started_utc=now())
                    write(dest / 'trial_contract.json', contract)
                    policy.dest, policy.case_id = dest, key
                    offset = len(policy.latencies)
                    row = run_trial(policy, process, parent, case['spec'], dest)
                    validate_result(dest, row, case, model, protocol)
                    row.update(v113_completed=True, arm=model['arm'], case_id=key, category=case['category'],
                               task_index=case['task_index'], suite=suite, checkpoint_sha256=model['sha256'],
                               checkpoint_step=model['step'], protocol_sha256=protocol['identity_sha256'],
                               manifest_sha256=manifest['identity_sha256'], evaluation_family=FAMILY, job_id=job)
                    write(dest / 'policy_timing.json', dict(seconds=policy.latencies[offset:], online_teacher=False))
                    write(dest / 'metadata.json', row)
                status['results'].append(dict(case_id=key, metadata=str(dest / 'metadata.json'),
                                              success=row['success'], steps=row['steps']))
                write(output, status)
        finally:
            stop_renderer(process, parent)


def main():
    parser = ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--shard', type=int, choices=range(7), required=True)
    args = parser.parse_args()
    allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    manifest, protocol = checked_evaluation()
    admission = load_admission(EVAL / 'capacity_admission.json', manifest, BASE / 'training_completed.json')
    cases = case_slice(manifest, protocol, args.shard)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    budget = Budget(EVAL, OUTPUT, limit=admission['storage_limit_bytes'],
                    per_case=admission['per_case_bytes'], max_active=1)
    with claim(EVAL, args.arm, args.shard):
        out = EVAL / args.arm / f'shard{args.shard}'
        out.mkdir(parents=True)
        output = out / 'status.json'
        status = dict(status='running', family=FAMILY, arm=args.arm, shard=args.shard,
                      GPU_job=os.environ['SLURM_JOB_ID'], manifest_sha256=manifest['identity_sha256'], results=[])
        write(output, status)
        try:
            preflight = OUTPUT / 'preflight' / args.arm / f'shard{args.shard}'
            status['renderer_probe'] = reset_probe(preflight / 'reset', protocol)
            runtime, contract, model = restore(out, args.arm)
            status['inference_contract'] = contract
            policy = Policy(runtime, args.arm)
            install()
            from isolated_render import test_ipc_equivalence

            ipc = preflight / 'IPC'
            ipc.mkdir(parents=True, exist_ok=True)
            status['IPC'] = test_ipc_equivalence(policy, ipc)
            policy.latencies.clear()
            policy.reset()
            assert policy.calls == 0 and not runtime.reference_cache
            run_cases(runtime, model, policy, cases, protocol, manifest, budget, status, output)
            assert len(status['results']) == 20
            status['status'] = 'completed'
        except Exception:
            status.update(status='infrastructure_error', error=traceback.format_exc())
            raise
        finally:
            status['finished_utc'] = now()
            write(output, status)


if __name__ == '__main__':
    main()
