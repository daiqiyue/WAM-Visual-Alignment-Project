"""Qualify severity 1 on a complete archived Plus success through native IPC."""

from argparse import ArgumentParser
import csv
import multiprocessing
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

import numpy as np

from v33.common import ROOT, digest, now, sha, write

from .exact_glass import build_fast, same_rng
from .verify_cpu import BASE, VENDOR, read


PLAN = BASE / 'severity1_replay_plan.json'
CASE = 'plus_t07_c2_v0_i07'
PROTOCOL = ROOT / 'alignment/v110_key_selected_evaluation/evaluation_protocol.json'
SOURCE = ROOT / 'alignment/v100_native_relation_evaluation/full_results/rollouts.csv'


def freeze():
    assert not PLAN.exists()
    cpu = read(BASE / 'cpu_verified.json')
    evidence = read(cpu['path'])
    assert sha(cpu['path']) == cpu['sha256'] and evidence['frames'] == 50
    assert sum(r['byte_exact'] and r['rng_exact'] and r['severity'] == 1 for r in evidence['rows']) == 9
    with SOURCE.open(newline='') as stream:
        result, = (r for r in csv.DictReader(stream) if r['case_id'] == CASE and r['arm'] == 'none')
    case, = (c for c in read(PROTOCOL)['cases'] if c['case_id'] == CASE)
    saved = Path(result['metadata']).parent
    assert case['spec']['name'].endswith('_noise_41') and case['spec']['policy_seed'] == 7
    assert result['success'] == '1' and result['steps'] == '236'
    assert sha(saved / 'actions.npy') == result['executed_action_array_sha256']
    assert sha(saved / 'metadata.json') == result['metadata_sha256']
    assert sha(case['canonical_start_reference']) == case['canonical_reference_sha256']
    sources = (Path(__file__), BASE / 'SEVERITY1_GPU.sbatch', BASE / 'exact_glass.py',
               BASE / 'transport_gpu.py', VENDOR, ROOT / 'alignment/v3/evaluate.py',
               ROOT / 'alignment/v33/evaluate.py', PROTOCOL, SOURCE, Path(cpu['path']),
               Path(evidence['library']), saved / 'metadata.json', saved / 'actions.npy',
               Path(case['canonical_start_reference']))
    p = dict(utc=now(), case=case, archived_result=result, library=evidence['library'],
             sources={str(path): sha(path) for path in sources}, new_scored_rollouts=0)
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in p['sources'].items())
    return p


def shadow_server(pipe, out, library):
    from v33.evaluate import render_server
    import bind_egl_cuda

    bind = bind_egl_cuda.bind_egl_to_current_cuda
    calls = []

    def after_binding(directory):
        proof = bind(directory)
        import libero.libero.envs.env_wrapper as wrapper

        assert Path(wrapper.__file__).resolve() == VENDOR.resolve()
        original = wrapper.glass_blur
        fast = build_fast(library, original)

        def shadow(frame, severity=1):
            assert severity == 1
            state = np.random.get_state()
            start = perf_counter()
            left = original(frame, severity)
            old_time = perf_counter() - start
            after = np.random.get_state()
            np.random.set_state(state)
            start = perf_counter()
            right = fast(frame, severity)
            new_time = perf_counter() - start
            assert left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()
            assert same_rng(after, np.random.get_state())
            calls.append(dict(original_seconds=old_time, accelerated_seconds=new_time))
            return right

        wrapper.glass_blur = shadow
        return proof

    bind_egl_cuda.bind_egl_to_current_cuda = after_binding
    try:
        render_server(pipe, 'plus', str(out / 'renderer'), 'severity1_shadow')
    finally:
        write(out / 'shadow_calls.json', calls)


def run():
    import torch
    from v3.evaluate import run_trial
    from v33.common import allocation
    from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer

    from .transport_gpu import RecordedPolicy

    device = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    p = checked()
    ref = p['archived_result']
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'SEVERITY1_{job}'
    out.mkdir()
    steps = int(ref['steps'])
    archived_actions = np.load(Path(ref['metadata']).parent / 'actions.npy', allow_pickle=False)
    assert archived_actions.shape == (steps, 7) and np.isfinite(archived_actions).all()
    padding = -steps % 8
    # The IPC actor returns whole chunks. The last padded actions are never executed.
    padded_actions = np.pad(archived_actions, ((0, padding), (0, 0)), mode='edge')
    expected = read(p['case']['canonical_start_reference'])
    with tempfile.TemporaryDirectory(prefix='researcher_glass_s1_') as name:
        folder = Path(name)
        policy = RecordedPolicy(padded_actions, expected, folder)
        ctx = multiprocessing.get_context('spawn')
        parent, child = ctx.Pipe()
        worker = ctx.Process(target=shadow_server, args=(child, out, p['library']))
        worker.start()
        child.close()
        try:
            result = run_trial(policy, worker, parent, p['case']['spec'], folder)
        finally:
            stop_renderer(worker, parent)
        assert worker.exitcode == 0
        assert (result['status'], result['steps'], result['success'], result['termination_reason']) == (
            'completed', steps, True, ref['termination_reason'])
        assert np.array_equal(archived_actions, np.load(folder / 'actions.npy', allow_pickle=False))
        assert policy.calls == (steps + 7) // 8
        for name in ('metadata.json', 'first_observation.json', 'action_trace.jsonl', 'raw_initial_state_guard.json'):
            (out / name).write_bytes((folder / name).read_bytes())
    calls = read(out / 'shadow_calls.json')
    assert len(calls) >= steps + 11
    write(out / 'completed.json', dict(utc=now(), status='verified_severity1_native_IPC_shadow', job=job,
          plan_sha256=p['identity_sha256'], node=device['NodeList'], case=CASE, steps=steps,
          verified_corruptions=len(calls), exact_start=True, exact_actions=True, exact_termination=True,
          median_original_seconds=median(x['original_seconds'] for x in calls),
          median_accelerated_seconds=median(x['accelerated_seconds'] for x in calls), new_scored_rollouts=0))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    freeze() if parser.parse_args().freeze else run()
