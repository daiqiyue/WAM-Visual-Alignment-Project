"""Check actual artifacts before counting any success or policy failure."""
import hashlib
import json
from pathlib import Path
import numpy as np


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ah(value):return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def check_trial(destination,case,model,protocol_sha,require_v94_observer=True):
    dest=Path(destination);m=read(dest/'metadata.json');contract=read(dest/'trial_contract.json')
    expected=dict(arm=model['arm'],case_id=case['case_id'],spec=case['spec'],
        checkpoint_sha256=model['sha256'],protocol_sha256=protocol_sha)
    assert {k:contract[k] for k in expected}==expected,'Trial provenance mismatch'
    for key in ['arm','case_id','checkpoint_sha256','protocol_sha256']:assert m[key]==expected[key],key
    assert m['status']=='completed' and type(m['success']) is bool and not m['exceptions']
    assert m['reset_and_all_chunk_seeds_verified']
    if case['suite']=='clean':
        assert m['replan_steps']==8
        assert m['versions']=={'mujoco':'2.3.7','robosuite':'1.4.0'}
    else:
        # The existing Plus renderer does not write the clean-only versions
        # or replan_steps keys. Verify its package and actual8-step trace;
        # missing metadata must not be invented or treated as a policy failure.
        assert case['suite']=='plus' and '/alignment/vendor/LIBERO-plus/' in m['package']
    steps=m['steps'];assert type(steps) is int and 1<=steps<=520
    if m['success']:assert m['termination_reason']=='simulator_success'
    elif m['termination_reason']=='520_step_limit':assert steps==520
    else:assert m['termination_reason']=='simulator_done'
    trace=[json.loads(line) for line in (dest/'action_trace.jsonl').read_text().splitlines()]
    assert len(trace)==(steps+7)//8
    for index,row in enumerate(trace):
        assert row['chunk']==row['counter_before']==index
        assert row['video_seed']==7+index and row['action_seed']==8+index
        assert row['all_finite'] and row['shape']==[8,7]
        assert len(row['action_sha256'])==64
    # Recompute finiteness from the actual simulator-executed action array,
    # rather than relying only on the GPU trace's all_finite assertion.
    actions=np.load(dest/'actions.npy',allow_pickle=False)
    assert actions.shape==(steps,7) and np.isfinite(actions).all()
    assert np.isin(actions[:,6],[-1,1]).all()
    reset=read(dest/'reset.json')
    assert reset['counter']==reset['action_chunk_index']==0
    assert reset['reference_cache_entries_after']==0 and reset['RNG_seed']==7
    assert sha(case['canonical_start_reference'])==case['canonical_reference_sha256']
    canonical=read(case['canonical_start_reference']);guard=read(dest/'canonical_start_guard.json')
    assert guard['passed'] and guard['actual']==canonical
    sim=np.load(dest/'initial_sim_state.npy',allow_pickle=False)
    assert ah(sim)==canonical['post_warmup_simulator_state_sha256']
    raw=read(dest/'raw_initial_state_guard.json')
    assert raw['passed'] and raw['requested_init_state_id']==case['spec']['init_state_id']
    assert Path(raw['source']).name==case['spec']['base_task_name']+'.pruned_init'
    if require_v94_observer:
        assert m['v94_completed']
        observation=read(dest/'first_current_before_guard.json')
        assert observation['original_guard_unchanged'] and all(observation['field_exact'].values())
        with np.load(dest/'first_current_before_guard.npz',allow_pickle=False) as first:
            actual=dict(image_sha256=ah(first['image']),wrist_sha256=ah(first['wrist_image']),
                proprio_sha256=ah(first['proprio']),instruction=str(first['instruction'].item()),
                post_warmup_simulator_state_sha256=ah(sim))
        assert actual==observation['actual']==observation['expected']==canonical
    video=dest/'simulator_rollout.mp4';assert video.is_file() and video.stat().st_size>0
    return dict(arm=model['arm'],case_id=case['case_id'],task_index=case['task_index'],
        task=case['spec']['base_task_name'],category=case['category'],suite=case['suite'],
        perturbation=case['spec'].get('name','clean'),init_state_id=case['spec']['init_state_id'],policy_seed=7,
        success=int(m['success']),steps=steps,termination_reason=m['termination_reason'],
        checkpoint_sha256=model['sha256'],protocol_sha256=protocol_sha,
        action_chunks=len(trace),executed_action_array_sha256=sha(dest/'actions.npy'),
        metadata=str(dest/'metadata.json'),metadata_sha256=sha(dest/'metadata.json'),video=str(video),
        source='v94 new fixed5000 development' if require_v94_observer else 'historical fixture only')


def paired(rows,reference_arm,arm):
    reference={r['case_id']:r for r in rows if r['arm']==reference_arm}
    current={r['case_id']:r for r in rows if r['arm']==arm}
    assert reference.keys()==current.keys()
    wins=[key for key in sorted(reference) if current[key]['success'] and not reference[key]['success']]
    losses=[key for key in sorted(reference) if reference[key]['success'] and not current[key]['success']]
    return dict(arm=arm,reference_arm=reference_arm,cases=len(reference),wins=wins,losses=losses,
        net_percentage_points=100*(len(wins)-len(losses))/len(reference))
