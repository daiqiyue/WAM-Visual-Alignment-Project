"""Check the accelerated worker over the native renderer's actual IPC path."""

import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from v3.evaluate import run_trial
from v33.common import allocation, now, sha, write
from v114_dino_spatial_relation.closed_loop_gpu import stop_renderer

from .accelerated_renderer import load_contract, render_server
from .replay_gpu import BASE, array_hash, checked, read


CONTRACT=BASE/'qualified_renderer.json'


class RecordedPolicy:
    def __init__(self,actions,expected,folder):
        self.actions=actions
        self.expected=expected
        self.folder=folder
        self.calls=0

    def reset(self):
        self.calls=0
        return dict(counter=0,reference_cache_entries_after=0,RNG_seed=7)

    def action(self,current,seed):
        assert seed==7
        if not self.calls:
            state=np.load(self.folder/'initial_sim_state.npy',allow_pickle=False)
            actual=dict(image_sha256=array_hash(current.image),wrist_sha256=array_hash(current.wrist_image),
                        proprio_sha256=array_hash(current.proprio),instruction=current.instruction,
                        post_warmup_simulator_state_sha256=array_hash(state))
            assert actual==self.expected,actual
            write(self.folder/'first_observation.json',actual)
        start=8*self.calls
        chunk=self.actions[start:start+8].copy()
        assert chunk.shape==(8,7)
        chunk[:,6]=(1-chunk[:,6])/2
        self.calls+=1
        return chunk


def main():
    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    proof=load_contract(CONTRACT)
    p=checked()
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'TRANSPORT_{job}'
    out.mkdir()
    actions=np.load(p['existing_actions'],allow_pickle=False)
    expected=read(p['case']['canonical_start_reference'])
    original=read(p['existing_result'])
    with tempfile.TemporaryDirectory(prefix='researcher_glass_transport_') as temp:
        folder=Path(temp)
        actor=RecordedPolicy(actions,expected,folder)
        ctx=multiprocessing.get_context('spawn')
        parent,child=ctx.Pipe()
        renderer=ctx.Process(target=render_server,args=(child,'plus',str(out/'renderer'),'glass_transport',str(CONTRACT)))
        renderer.start()
        child.close()
        started=time.perf_counter()
        try:
            result=run_trial(actor,renderer,parent,p['case']['spec'],folder)
        finally:
            stop_renderer(renderer,parent)
        elapsed=time.perf_counter()-started
        for name in ('metadata.json','first_observation.json','action_trace.jsonl','raw_initial_state_guard.json'):
            (out/name).write_bytes((folder/name).read_bytes())
        assert np.array_equal(actions,np.load(folder/'actions.npy',allow_pickle=False))
        assert (result['status'],result['steps'],result['success'],result['termination_reason'])==(
            'completed',original['steps'],original['success'],original['termination_reason'])
    write(out/'completed.json',dict(utc=now(),status='verified_accelerated_native_IPC_replay',GPU_job=job,node=device['NodeList'],
          experiment_contract_sha256=sha(CONTRACT),qualification_sha256=proof['replay_sha256'],exact_start=True,
          exact_actions=True,exact_termination=True,original_wall_seconds=original['seconds'],
          accelerated_wall_seconds=elapsed,original_case=p['case']['case_id'],new_scored_rollouts=0))


if __name__=='__main__':
    main()
