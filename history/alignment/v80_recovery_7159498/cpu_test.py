"""Real current-observation fixture; test copy/delegation/RNG and native guard."""
import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from .evaluate_capture import CaptureBeforeGuard,OriginalPolicy
from wrappers.models import CurrentObservation
from v33.common import ROOT,SHARED,write,now

BASE=Path(__file__).resolve().parent

def main():
    assets=SHARED/'assets/cosmos_visual_alignment'
    path=assets/'v68_interface_audit/initial_observations/clean_t00_i07.npz'
    z=np.load(path,allow_pickle=False)
    current=CurrentObservation(z['image'].copy(),z['wrist_image'].copy(),z['proprio'].copy(),str(z['instruction'].item()));z.close()
    state=np.load(assets/'v80_native7500_evaluation/rollouts/none/clean/clean_t00_i07/initial_sim_state.npy',allow_pickle=False)
    action=np.load(assets/'v80_native7500_evaluation/rollouts/none/clean/clean_t00_i07/actions.npy',allow_pickle=False)[:8]
    snapshots=[np.asarray(v).copy() for v in (current.image,current.wrist_image,current.proprio)]
    py=random.getstate();nr=np.random.get_state();tr=torch.get_rng_state().clone()
    original=OriginalPolicy.action;calls=[]
    def delegate(self,observation,seed):
        calls.append((observation is current,seed));self.calls+=1;return action
    def instance(dest,counter=0):
        p=object.__new__(CaptureBeforeGuard);p.calls=counter;p.dest=dest;p.case_id='clean_t00_i07';p.arm='future';return p
    with tempfile.TemporaryDirectory(prefix='v80_capture_fixture_',dir='/tmp') as name:
        d=Path(name);np.save(d/'initial_sim_state.npy',state)
        try:
            OriginalPolicy.action=delegate
            p=instance(d);result=p.action(current,7)
            assert result is action and p.calls==1 and calls==[(True,7)]
            first=json.loads((d/'first_current_before_guard.json').read_text());assert all(first['field_exact'].values())
            # Every later call and IPC preflight retain the original delegation.
            later=d/'later';later.mkdir();p=instance(later,1);assert p.action(current,7) is action and p.calls==2 and not list(later.iterdir())
            p=instance(None);p.ipc_preflight_active=True;assert p.action(current,7) is action and p.calls==1
        finally:OriginalPolicy.action=original
        # Execute the REAL original canonical assertion on deliberately corrupted
        # pixels. It must reject before any CUDA inference or fake runtime exists.
        image=current.image.copy();image.flat[0]=(int(image.flat[0])+1)%256
        corrupted=CurrentObservation(image,current.wrist_image.copy(),current.proprio.copy(),current.instruction)
        p=instance(d)
        try:p.action(corrupted,7)
        except AssertionError as error:assert 'Different paired initial state/input' in str(error)
        else:raise AssertionError('Native initial-input assertion was bypassed')
        assert p.calls==0
        observed=json.loads((d/'first_current_before_guard.json').read_text());assert observed['field_exact']['image_sha256'] is False
    assert all(np.array_equal(a,b) for a,b in zip(snapshots,(current.image,current.wrist_image,current.proprio)))
    after=np.random.get_state();assert nr[0]==after[0] and np.array_equal(nr[1],after[1]) and nr[2:]==after[2:]
    assert random.getstate()==py and torch.equal(torch.get_rng_state(),tr)
    result=dict(status='completed_CPU_fixture_only',utc=now(),fixture=str(path),fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        wrapper_source_sha256=hashlib.sha256((BASE/'evaluate_capture.py').read_bytes()).hexdigest(),
        original_action_delegation_exact=True,current_arrays_unchanged=True,CPU_RNG_unchanged=True,
        original_native_assertion_rejects_corrupt_image=True,IPC_and_later_calls_unmodified=True,
        actual_neural_predictions_tested=False,requires_real_GPU_passthrough_before_recovery=True,
        new_rollouts=0,new_training_updates=0)
    write(BASE/'CPU_fixture_verified.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
