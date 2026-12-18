"""Deterministic task0/case001, fixed0/64/128, no policy model or outcome selection."""
import csv
import datetime
import importlib.util
import numpy as np
from pathlib import Path
from .common import HERE,ROOT,read,sha,digest,write_new


def main():
    from v24.evaluation.common import source_gate
    training,old,_=source_gate()
    fixture=read(HERE/'evidence/CPU_contact_fixture.json')
    assert fixture['passed'] and fixture['contact_state_exercised'] and fixture['no_source_destination_array_aliasing']
    assert read(HERE/'evidence/CPU_sensor_fixture.json')['passed']
    for name in ['full_data.py','cpu_fixture.py','sensor_probe.py','sensor_fixture.py']:
        assert sha(HERE/name)==sha(HERE/'evidence/source_snapshot_prelock'/name)
    rows=list(csv.DictReader((ROOT/'alignment/v24/evaluation/by_case.csv').open()))
    bg=[r for r in rows if r['setting']=='velocity_memory' and r['category']=='Background Textures']
    bg.sort(key=lambda r:int(r['task_index']));assert len(bg)==10
    row=bg[0];assert row['case_id']=='plus_case001' and row['task_index']=='0'
    clean=next(r for r in rows if r['setting']=='velocity_memory' and r['case_id']=='clean_case000')
    case=next(c for c in old['evaluation_cases'] if c['case_id']==row['case_id'])
    plus=Path(row['metadata']).parent;canonical=Path(clean['metadata']).parent
    state=np.load(plus/'initial_sim_state.npy',allow_pickle=False)
    assert np.array_equal(state,np.load(canonical/'initial_sim_state.npy',allow_pickle=False))
    actions=np.load(plus/'actions.npy',allow_pickle=False)
    assert actions.shape==(int(row['steps']),7) and len(actions)>128 and np.isfinite(actions).all()
    native=ROOT/'alignment/vendor/LIBERO-plus/libero/libero'
    bddls=[native/'bddl_files/libero_10'/(case['spec']['name']+'.bddl'),native/'bddl_files/libero_10'/(row['base_task_name']+'.bddl')]
    assert all(p.is_file() for p in bddls)
    names=['full_data.py','cpu_fixture.py','common.py','prepare.py','worker.py','run.py','admit.py','run.sbatch','admit.sbatch','sensor_probe.py','sensor_fixture.py']
    sources={str((HERE/n).resolve()):sha(HERE/n) for n in names}
    more=[ROOT/'alignment/v24/evaluation/by_case.csv',ROOT/'alignment/v24/evaluation/source_plan.json',
          ROOT/'alignment/v24/native_stage_quality1/evidence/replay_source_feasibility.json',
          HERE/'evidence/CPU_contact_fixture.json',ROOT/'alignment/scripts/evaluate_plus.py',
          ROOT/'phase1/scripts/run_diagnostic.py',ROOT/'alignment/scripts/bind_egl_cuda.py',
          ROOT/'alignment/vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py',
          ROOT/'phase1/envs/models/lib/python3.10/site-packages/robosuite/environments/robot_env.py',
          ROOT/'phase1/envs/models/lib/python3.10/site-packages/robosuite/environments/base.py',
          native/'init_files/libero_10'/(row['base_task_name']+'.pruned_init')]+bddls
    for directory in [plus,canonical]:
        more += [directory/n for n in ['metadata.json','initial_sim_state.npy','first_input.json']]
    more += [plus/'actions.npy',plus/'action_trace.jsonl']
    package=Path(importlib.util.find_spec('mujoco').origin).parent
    more += [package/'libmujoco.so.2.3.7',package/'include/mujoco/mujoco.h']
    reused_control=ROOT/'alignment/v24/replay_clean_qualification2/outputs/control'
    control_proof=read(reused_control/'result.json')
    assert control_proof['state']=='completed_recorded_action_replay' and control_proof['recorded_termination_matches']
    assert sha(reused_control/'replay.npz')==control_proof['array_sha256']
    more += [reused_control/'result.json',reused_control/'replay.npz',HERE/'evidence/CPU_sensor_fixture.json',
        ROOT/'phase1/envs/models/lib/python3.10/site-packages/robosuite/utils/observables.py',
        ROOT/'phase1/envs/models/lib/python3.10/site-packages/robosuite/robots/single_arm.py',
        ROOT/'phase1/envs/models/lib/python3.10/site-packages/robosuite/utils/binding_utils.py',
        ROOT/'phase1/vendor/LIBERO/libero/libero/envs/problems/libero_living_room_tabletop_manipulation.py',
        ROOT/'alignment/vendor/LIBERO-plus/libero/libero/envs/problems/libero_living_room_tabletop_manipulation.py',
        ROOT/'alignment/v24/replay_clean_qualification5/outputs/probe/result.json',
        ROOT/'alignment/v24/replay_clean_qualification5/evidence/camera_mismatch_CPU_analysis.json']
    for p in more:sources[str(p.resolve())]=sha(p)
    plan=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),state='planned',
        training_plan_sha256=training['identity_sha256'],case=case,source_directory=str(plus),
        clean_reference_directory=str(canonical),canonical_bddl=str(bddls[1]),
        observed_bddl=str(bddls[0]),sources=sources,capture_steps=[0,64,128],passes=['canonical_control','probe'],reused_control_directory=str(reused_control),
        source_steps=len(actions),expected_metadata=read(plus/'metadata.json'),
        selection='All10 background cases ordered by task index; first task0/case001 is infrastructure qualification only, not a selected positive result.',
        mechanism='Transparent native sensor callbacks copy current full MjData into canonical renderer at actual RGB/proprio sampling instants; return original sensor values unchanged. No forced observations or source stepping. Preserve RNG around canonical calls.',
        qualification=['Original initial physical state/proprio/two-camera image hashes exact',
            'Canonical/perturbed physical-model arrays, names, layout and camera properties exact',
            'All checked cached MjData fields copied, no source change',
            'All3 canonical RGB equal independent native Plus base-task replay at matching sampling instants; record historical original-LIBERO external-camera hash mismatch explicitly',
            'Probe/control complete recorded-action replay states and captured OOD RGB exact',
            'Both complete replays match recorded success and termination step'],
        policy_models_loaded=0,new_policy_inference_calls=0,optimizer_updates=0,
        simulation_replays=2,reused_completed_control_replays=1,new_independent_policy_rollouts=0,goal_achieved=False,
        limitation='Plus zero-view external camera rounds pose/quaternion to4 decimals; original LIBERO clean uses full precision. Historical external RGB need not byte-match, while original historical wrist/proprio must match. Independent Plus-base native RGB must match exactly at all captures. Attempt2 source cached observation was not a recomputed end-of-step observation; this version preserves sensor sampling phase. Only task0 qualified here. Original beyond-initial states were not saved: exact control/probe replay equivalence is not proof of bit-identical original full trajectory. Replayed outcomes are not new policy successes.')
    plan['identity_sha256']=digest(plan);write_new(HERE/'evidence/plan.json',plan)
    archive=HERE/'evidence/source_snapshot';archive.mkdir(exist_ok=False)
    import shutil
    for n in names:shutil.copyfile(HERE/n,archive/n)
    print(dict(plan_sha256=plan['identity_sha256'],case=row['case_id'],source_steps=len(actions),capture_steps=plan['capture_steps']))


if __name__=='__main__':main()
