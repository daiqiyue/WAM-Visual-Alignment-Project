"""Test the real resident actor on four previously exposed transport fixtures."""
import json
import multiprocessing
import os
from pathlib import Path
import re
import traceback

import numpy as np
import torch

from evaluation_exposure.heldout_candidates import state_rows
from evaluation_exposure.smoke_layout_reset import digest_array
from v3.evaluate import run_trial
from v7.runtime import WarmRuntime
from v33.common import ROOT, allocation, digest, now, sha, write

from .protocol import BASE, case_id, checked, read
from .rollout import PairedPolicy, renderer

OLD = ROOT / 'alignment/evaluation_scope_20261115'
FIXTURE_IDS = (1102, 1934, 290, 1485)


def exposed_fixtures():
    release = read(OLD / 'environment_compatibility_summary.json')
    assert release['passed'] == release['attempted_unique_cases'] == 7
    plan_v1, plan_v4 = [OLD / f for f in ('environment_smoke_plan.json', 'environment_smoke_plan_v4.json')]
    fixtures = {r['official_id']: r for p in (plan_v1, plan_v4) for r in read(p)['cases']}
    statuses = {r['official_id']: r for r in release['rows']}
    heldout = checked()
    assert set(FIXTURE_IDS).isdisjoint({case.get('official_id') for case in heldout['cases']})
    cases = []
    for key in FIXTURE_IDS:
        source, status = fixtures[key], statuses[key]
        assert status['status'] == 'environment_passed_not_policy_success'
        assert status['name'] == source['name'] and status['init_state_row'] == source['init_state_row'] == 0
        assert sha(status['source']) == status['source_sha256']
        path, bddl = Path(source['official_initial_states']), Path(source['bddl'])
        assert sha(path) == source['init_sha256'] and sha(bddl) == source['bddl_sha256']
        layout = source['official_reshape_one_state']
        state = state_rows(path, layout)[0]
        code = re.search(r'_initstate_(\d+)(?:_noise_(\d+))?$', source['name'])
        robot, noise = (int(code[1]) if code else 0), (int(code[2]) if code and code[2] else 0)
        assert bool(robot) == (source['category'] == 'Robot Initial States')
        assert bool(noise) == (source['category'] == 'Sensor Noise')
        case = dict(category=source['category'], task_index=source['base_task_index'], name=source['name'],
                    official_id=key, init_state_id=0, seed=7, state_width=len(state),
                    bddl=str(bddl), bddl_sha256=source['bddl_sha256'],
                    virtual_bddl=str(bddl.with_name(source['name'] + '.bddl')),
                    state_path=str(path), state_file_sha256=source['init_sha256'],
                    state_resolution='variant_layout' if layout else 'official_base',
                    state_row_sha256=digest(state.tolist()), raw_float64_sha256=digest_array(state.numpy()),
                    expected_robot_variant=robot, expected_noise_code=noise,
                    exposed_environment_receipt=status['source'], actual_prior_instruction=status['actual_language'])
        cases.append(dict(case, case_id=case_id(case)))
    return cases


def verify(dest, case, result):
    assert result['transport_probe_only'] and result['status'] == 'completed' and result['success'] is None
    assert result['reset_and_all_chunk_seeds_verified'] and result['steps'] == 16
    assert result['termination_reason'] == 'short_transport_probe_limit'
    reset, raw, start, first = [read(dest / name) for name in ('reset.json', 'raw_initial_state_guard.json',
                                                              'canonical_start_guard.json', 'first_actor_input.json')]
    assert reset['counter'] == 0 and reset['reference_cache_entries_after'] == 0 and reset['RNG_seed'] == case['seed']
    assert raw['passed'] and raw['source'] == case['state_path'] and raw['float64_sha256'] == case['raw_float64_sha256']
    assert start['passed'] and first['instruction'] == case['actual_prior_instruction']
    assert all(first[k] == start['actual'][k] for k in first)
    chunks = [json.loads(line) for line in (dest / 'action_trace.jsonl').read_text().splitlines()]
    assert [(r['counter_before'], r['video_seed'], r['action_seed']) for r in chunks] == [(0, 7, 8), (1, 8, 9)]
    executed = np.load(dest / 'actions.npy', allow_pickle=False)
    assert executed.shape == (16, 7) and np.isfinite(executed).all()
    assert np.isin(executed[:, 6], (-1, 1)).all()
    assert np.any(executed[:, :6] != 0)
    return dict(case_id=case['case_id'], category=case['category'], steps=16, real_actor_chunks=2,
                canonical_start_sha256=sha(dest / 'canonical_start_guard.json'), executed_actions_sha256=sha(dest / 'actions.npy'),
                fixture=case['exposed_environment_receipt'], success=None)


def main():
    alloc = allocation()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    cases = exposed_fixtures()
    job = os.environ['SLURM_JOB_ID']
    out = BASE / 'actor_transport' / job
    out.mkdir(parents=True, exist_ok=False)
    status_file = out / 'status.json'
    status = dict(status='running', utc=now(), GPU_job=job, node=alloc['NodeList'],
                  torch_name=torch.cuda.get_device_name(), source=sha(Path(__file__)),
                  renderer_source=sha(BASE / 'rollout.py'), policy='released Cosmos2.5/C0 native784',
                  fixed_fixture_ids=list(FIXTURE_IDS), results=[], new_scored_rollouts=0,
                  optimizer_updates=0, uses_heldout_cases=False)
    write(status_file, status)
    try:
        runtime = WarmRuntime(out / 'runtime', 'warm_baseline', 0, inference=True)
        assert runtime.teacher is None
        runtime.model.eval().requires_grad_(False)
        status['C0_identity'] = runtime.initialization['C0']
        policy = PairedPolicy(runtime)
        context = multiprocessing.get_context('spawn')
        parent, child = context.Pipe()
        process = context.Process(target=renderer, args=(child, str(out / 'renderer'), runtime.mode, True))
        process.start()
        child.close()
        try:
            for case in cases:
                dest = out / case['case_id']
                dest.mkdir()
                policy.destination = dest
                result = run_trial(policy, process, parent, dict(case=case, canonical_start=None), dest)
                row = verify(dest, case, result)
                assert runtime.model.action_model.routing_trace == list(range(8)) * 4
                status['results'].append(row)
                write(status_file, status)
                print('ACTOR_TRANSPORT_CHECK', case['case_id'], case['category'], row['steps'], flush=True)
        finally:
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
        assert len(status['results']) == len(cases)
        status['status'] = 'qualified_actual_actor_transport'
    except Exception:
        status.update(status='infrastructure_error', error=traceback.format_exc())
        raise
    finally:
        write(status_file, dict(status, finished_utc=now()))


if __name__ == '__main__':
    main()
