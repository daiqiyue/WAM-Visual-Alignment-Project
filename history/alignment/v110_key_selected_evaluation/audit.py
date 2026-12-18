"""Retain actual executed-action/start/RNG checks without relabeling old results."""
import json,hashlib
from pathlib import Path
import numpy as np
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial as original_check,paired


def read(path):return json.loads(Path(path).read_text())
def ah(value):return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def check_trial(dest,case,model,protocol_sha):
    row=original_check(dest,case,model,protocol_sha,require_v94_observer=False)
    dest=Path(dest);m=read(dest/'metadata.json');contract=read(dest/'trial_contract.json')
    assert m['v110_completed'] and m['evaluation_family']==contract['evaluation_family']=='v110_action_key_selected'
    observation=read(dest/'first_current_before_guard.json')
    assert observation['original_guard_unchanged'] and all(observation['field_exact'].values())
    sim=np.load(dest/'initial_sim_state.npy',allow_pickle=False)
    with np.load(dest/'first_current_before_guard.npz',allow_pickle=False) as first:
        actual=dict(image_sha256=ah(first['image']),wrist_sha256=ah(first['wrist_image']),proprio_sha256=ah(first['proprio']),
            instruction=str(first['instruction'].item()),post_warmup_simulator_state_sha256=ah(sim))
    canonical=read(case['canonical_start_reference'])
    assert actual==observation['actual']==observation['expected']==canonical
    assert m['job_id']==contract['started_job_id']
    assert m['checkpoint_step']==contract['checkpoint_step']==model['step']
    row['checkpoint_step']=model['step']
    row['source']='v110 action-key clean-validation-selected development; not formal/fullPlus'
    return row
