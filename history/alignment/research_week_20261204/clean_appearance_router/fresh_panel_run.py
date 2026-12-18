"""Run the three frozen policies on a shard of independent initialization rows."""

from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

import numpy as np
import torch

from research_week_20261204.scene_retrieval_alignment import direct as old
from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from .appearance import pack
from .fresh_evaluation import PairedPolicy
from .fresh_panel_plan import HERE, LOCK, checked_lock, verified_arms


class FreshPolicy(PairedPolicy):
    def reset(self):
        random.seed(7)
        self.chunk_ms = []
        return super().reset()

    def action(self,current,seed):
        first = self.calls == 0
        if first:
            guard = panel.read(self.dest/'raw_initial_state_guard.json')
            assert guard['source'] == self.case['raw_initial_state_file']
            assert guard['requested_init_state_id'] == self.case['spec']['init_state_id']
            assert guard['canonical_float64_sha256'] == self.case['raw_float64_sha256']
            if self.expected_start is None:
                assert self.arm_under_test == 'native'
                fields = ('image_sha256','wrist_sha256','proprio_sha256')
                values = (current.image,current.wrist_image,current.proprio)
                self.expected_start = dict(
                    observation=dict(zip(fields,map(old.array_hash,values)),instruction=current.instruction),
                    physics=old.array_hash(np.load(self.dest/'initial_sim_state.npy',allow_pickle=False)),
                    raw=guard['canonical_float64_sha256'])
        torch.cuda.synchronize()
        started = perf_counter()
        actions = super().action(current,seed)
        torch.cuda.synchronize()
        self.chunk_ms.append(1000*(perf_counter()-started))
        if first:
            panel.write(self.dest/'first_input.json',self.first['observation'])
        return actions


@contextmanager
def renderer(root,suite,mode):
    root.mkdir()
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    process = ctx.Process(target=old.numerical_renderer,args=(child,suite,str(root),mode))
    process.start()
    child.close()
    try:
        yield parent, process
    finally:
        if process.is_alive():
            try:
                parent.send(('stop',))
            except OSError:
                pass
        parent.close()
        process.join(12)
        if process.is_alive():
            process.terminate()
            process.join(12)


def run_arms(case,order,policy,render,out):
    existing = verified_arms(case)
    cid = case['case_id']
    for arm in order:
        if arm in existing:
            continue
        dest = out/cid/arm
        dest.mkdir(parents=True)
        policy.dest, policy.arm_under_test, policy.case = dest, arm, case
        anchor = existing.get('native')
        policy.expected_start = anchor['first'] if anchor else None
        policy.first_native = anchor['first_packet'] if anchor else None
        torch.cuda.reset_peak_memory_stats()
        result = old.run_trial(policy,render[1],render[0],case['spec'],dest)
        assert result['status'] == 'completed' and result['success'] is not None
        assert result['reset_and_all_chunk_seeds_verified'] and policy.first == policy.expected_start
        reset = panel.read(dest/'reset.json')
        assert reset['counter'] == reset['action_chunk_index'] == reset['reference_cache_entries_after'] == 0
        assert reset['RNG_seed'] == 7
        assert policy.first['observation'] == panel.read(dest/'first_input.json')
        trace = [json.loads(line) for line in (dest/'action_trace.jsonl').read_text().splitlines()]
        assert 1 <= result['steps'] <= 520 and len(trace) == (result['steps']+7)//8
        assert len(policy.chunk_ms) == len(trace) and all(ms > 0 for ms in policy.chunk_ms)
        assert all((v['chunk'],v['counter_before'],v['video_seed'],v['action_seed']) == (i,i,7+i,8+i)
                   for i,v in enumerate(trace))
        assert np.load(dest/'actions.npy',allow_pickle=False).shape == (result['steps'],7)
        assets = {name:panel.sha(dest/name) for name in ('metadata.json','actions.npy','action_trace.jsonl',
                  'reset.json','first_input.json','initial_sim_state.npy','raw_initial_state_guard.json')}
        row = dict(case=cid,arm=arm,task=case['task_index'],category=case['category'],plan=panel.sha(LOCK),
                   job=out.name.removeprefix('fresh_panel_run_'),first=policy.first,
                   first_packet=trace[0]['action_sha256'],choice=policy.choice,score=policy.decision_score,
                   steps=result['steps'],success=int(result['success']),termination_reason=result['termination_reason'],
                   first_chunk_ms=policy.chunk_ms[0],median_chunk_ms=float(np.median(policy.chunk_ms)),
                   peak_policy_process_allocated_bytes=torch.cuda.max_memory_allocated(),
                   donor=policy.selected['e'] if policy.selected is not None else None,assets=assets)
        panel.write(dest/'verified.json',row)
        existing[arm] = row
        print('verified',cid,arm,policy.choice,result['steps'],flush=True)
    assert len(verified_arms(case)) == 3


@torch.no_grad()
def run(shard_index):
    plan = checked_lock()
    shard = plan['shards'][shard_index]
    assert shard['shard'] == shard_index
    allocation = old.live_allocation()
    assert old.checked_renderer(old.CONTRACT)['identity_sha256'] == plan['renderer']
    out = HERE/f"fresh_panel_run_{allocation['JobId']}"
    out.mkdir()
    guard = HERE/f'.fresh_panel_shard_{shard_index}.lock'
    with guard.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cases = {c['case_id']:c for c in plan['cases']}
        selected = [cases[cid] for cid in shard['case_ids']]
        pending = [c for c in selected if len(verified_arms(c)) < 3]
        source_files = {c['raw_initial_state_file']:c['raw_initial_state_file_sha256'] for c in pending}
        assert all(panel.sha(Path(p)) == digest for p,digest in source_files.items())
        if pending:
            evaluate(plan,shard['execution_order'],pending,out)
        missing = [c['case_id'] for c in selected if len(verified_arms(c)) < 3]
        panel.write(out/'shard.json',dict(job=allocation,plan=panel.sha(LOCK),shard=shard_index,
                                         completed_cases=len(selected)-len(missing),missing_cases=missing))
        assert not missing, ('Infrastructure retries needed for cases',missing)


def evaluate(plan,order,pending,out):
    weights = panel.read(Path(plan['weights']))
    models = panel.read(Path(plan['ranking_models']))
    cameras = panel.read(Path(plan['camera_calibration']))['camera_calibration']
    names = panel.read(Path(plan['instruction_map']))['instruction_map']
    banks = {}
    for task in sorted({c['task_index'] for c in pending}):
        split, banks[task] = old.load(task)
        assert split['names'] == [v['name'] for v in models[str(task)]]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    with TemporaryDirectory() as tmp:
        ext = old.Extractor(Path(tmp)/'runtime')
        assert ext.point['receipt']['sha256'] == plan['checkpoint']
        policy = FreshPolicy(ext,models,cameras,banks,names)
        policy.arm = 'base'
        policy.threshold = weights['threshold']
        policy.params = {key:pack(model) for key,model in weights['models'].items()}
        for suite in ('clean','plus'):
            remaining = [c for c in pending if c['suite'] == suite]
            for attempt in range(len(remaining)):
                if not remaining:
                    break
                with renderer(out/f'render_{suite}_{attempt}',suite,ext.rt.mode) as render:
                    while remaining:
                        case = remaining.pop(0)
                        try:
                            run_arms(case,order,policy,render,out)
                        except Exception:
                            dest = out/case['case_id']
                            dest.mkdir(exist_ok=True)
                            panel.write(dest/'infrastructure_error.json',dict(case=case['case_id'],
                                plan=panel.sha(LOCK),error=traceback.format_exc(),score=None))
                            print('infrastructure_error',case['case_id'],flush=True)
                            break
        ext.verify()


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('shard',type=int,choices=range(10))
    run(cli.parse_args().shard)
