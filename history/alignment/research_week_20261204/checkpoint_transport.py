"""Qualify trained native policies in the expanded renderer on four previously exposed fixtures."""
import gc
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import numpy as np
import torch

from expanded_plus.rollout import PairedPolicy, renderer
from expanded_plus.rollout_smoke import exposed_fixtures, verify, FIXTURE_IDS
from teacher_mean_alignment.train import checked as training_plan
from v3.evaluate import run_trial
from v6.data import Windows
from v33.common import now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v110_key_selected_evaluation.policy import Policy as DevelopmentPolicy
from v121_adapter_interpolation.evaluation import checked as dev_contract
from v121_adapter_interpolation.evaluate_gpu import fixture_current
from v124_future_noise_medoid.screen import action_sha, checked as base_plan, restore
from v499_authorized_ice_evaluation.dispatch import live_allocation
from expanded_plus.protocol import read

HERE = Path(__file__).resolve().parent
ARMS = ('mean_none','mean_teacher')
WEIGHTS = HERE / 'verified_matched_5000.json'


def restored(arm, temp, snapshots, baseline_fixture):
    entry = snapshots[arm]
    segment = entry['checked_segment']
    assert sha(segment['path']) == segment['sha256']
    checkpoint = read(segment['path'])
    receipt = entry['immutable_weights_only']
    assert checkpoint['bundle']['permanent'] == receipt and checkpoint['end_update_offset'] == 5000
    assert not receipt['exact_training_resume_available']
    rt = restore(temp / 'runtime', base_plan())
    # Same public entry point and base action contract as the development scorer.
    dev_current = fixture_current(baseline_fixture)
    assert action_sha(rt.predict_action(dev_current, baseline_fixture['video_seed'])) == baseline_fixture['expected_action_sha256']
    state = load(receipt, rt, training_plan(arm))
    assert state['step'] == 15000 and len(state['parameters']) == 336
    del state
    assert fingerprint(rt.model) == checkpoint['fingerprint']
    assert rt.teacher is None and not hasattr(rt,'fixed_reference') and rt.video_offset == 0
    rt.model.eval().requires_grad_(False)
    clean_current = Windows('validation').get(0)['current']
    original = np.asarray(checkpoint['physical_action'],dtype=checkpoint['physical_action_dtype'])
    actual = rt.predict_action(clean_current,81)
    np.testing.assert_array_equal(actual,original)
    assert actual.dtype == original.dtype and rt.model.action_model.routing_trace == list(range(8))*4
    return rt, dict(weights_sha256=receipt['sha256'], fingerprint=checkpoint['fingerprint'],
                    exact_training_boundary_action_sha256=action_sha(actual))


def run_arm(arm, fixtures, snapshots, baseline_fixture, temp, out):
    runtime, receipt = restored(arm,temp,snapshots,baseline_fixture)
    policy = PairedPolicy(runtime)
    # Compare two wrappers with exactly the same observations and counter, before rendering.
    # Development's existing IPC preflight bypasses the case-specific image guard only.
    current = fixture_current(baseline_fixture)
    development = DevelopmentPolicy(runtime,arm)
    development.ipc_preflight_active=True
    development.reset()
    expected = [development.action(current,7).copy() for _ in range(2)]
    policy.reset()
    for chunk in expected:
        np.testing.assert_array_equal(policy.action(current,7),chunk)
    assert policy.calls == development.calls == 2
    receipt['same_observation_wrapper_chunk_hashes'] = [action_sha(chunk) for chunk in expected]
    ctx = multiprocessing.get_context('spawn')
    parent,child = ctx.Pipe()
    proc = ctx.Process(target=renderer,args=(child,str(temp/'renderer'),runtime.mode,True))
    proc.start()
    child.close()
    results = []
    try:
        for case in fixtures:
            destination = temp/case['case_id']
            destination.mkdir()
            policy.destination = destination
            result = run_trial(policy,proc,parent,dict(case=case,canonical_start=None),destination)
            row = verify(destination,case,result)
            assert runtime.model.action_model.routing_trace == list(range(8))*4
            canonical = read(destination/'canonical_start_guard.json')['actual']
            trace = [json.loads(line) for line in (destination/'action_trace.jsonl').read_text().splitlines()]
            results.append(dict(case_id=row['case_id'], category=row['category'],steps=row['steps'],
                start=canonical, actual_first_actor_input=read(destination/'first_actor_input.json'),
                physical_action_sequence_sha256=row['executed_actions_sha256'],chunks=trace,
                raw_state=read(destination/'raw_initial_state_guard.json'),reset=read(destination/'reset.json'),
                success=None))
            write(out/(arm+'_transport.json'),dict(checkpoint=receipt,cases=results))
    finally:
        if proc.is_alive():
            try:
                parent.send(('stop',))
            except (BrokenPipeError,EOFError):
                pass
            proc.join(5)
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        parent.close()
    return results


def main():
    alloc=live_allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.device_count()==1 and 'H100' in torch.cuda.get_device_name().upper()
    job=os.environ['SLURM_JOB_ID']
    out=HERE/('transport_GPU_'+job)
    out.mkdir()
    info=dict(status='running',GPU_job=job,node=alloc['NodeList'],start=now(),snapshot_proof_sha256=sha(WEIGHTS),
              fixed_official_ids=list(FIXTURE_IDS),global_step=15000,new_step=5000,arms=list(ARMS),
              scored_results=0,optimizer_updates=0,uses_seven_category_candidate_observations=False)
    try:
        fixtures=exposed_fixtures()
        assert [c['official_id'] for c in fixtures]==list(FIXTURE_IDS)
        snapshots=read(WEIGHTS)['arms']
        manifest,_=dev_contract()
        starts={}
        write(out/'status.json',info)
        for arm in ARMS:
            with TemporaryDirectory(prefix=f'cosmos_transport_{job}_{arm}_',dir='/tmp') as name:
                starts[arm]=run_arm(arm,fixtures,snapshots,manifest['fixtures']['clean_t00_i07'],Path(name),out)
            gc.collect()
            torch.cuda.empty_cache()
        for a,b in zip(starts[ARMS[0]],starts[ARMS[1]]):
            assert a['case_id']==b['case_id'] and a['start']==b['start'] and a['raw_state']==b['raw_state']
            assert a['actual_first_actor_input']==b['actual_first_actor_input']
        info.update(status='completed',paired_starts_exact=4,executed_steps=sum(r['steps'] for v in starts.values() for r in v),
                    case_scope='Four previously exposed transport fixtures. Two replans per policy and fixture, no success rates.')
    except Exception:
        info.update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        write(out/'status.json',dict(info,finished=now()))


if __name__=='__main__':
    main()
