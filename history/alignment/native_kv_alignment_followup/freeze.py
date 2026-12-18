"""CPU admission after concrete human resumption; freeze code and data contracts."""

from datetime import datetime, timezone
import os

from .common import BASE, ROOT, digest, read, sha, storage_room, write


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE/'execution_plan.json').exists()
    science = read(BASE/'plan.json')
    auth = read(BASE/'authorization.json')
    assert auth['answer']=='解除训练暂停，执行这轮配对实验'
    assert auth['science_plan_sha256']==science['identity_sha256']
    for name, h in science['sources'].items():
        assert sha(ROOT/name)==h, name
    from .test_cpu import tests
    proof = tests()
    write(BASE/'cpu_fixture_verified.json',proof)
    parent_spec = read(ROOT/'alignment/v259_gallery_attention/plan.json')
    original = read(ROOT/'alignment/v216_contact_direct/production/plan.json')
    baseline = read(ROOT/'alignment/v216_contact_direct/production/GPU_7214347_matched_native/completed.json')
    schedule = [{k:r[k] for k in ('index','window','reference')} for r in original['schedule']]
    assert len(schedule)==5000 and all(r['index']==10000+i for i,r in enumerate(schedule))
    assert original['parent_10k']==science['initialization']['receipt']['sha256']
    assert parent_spec['source_checkpoint']==science['initialization']
    episodes={r['episode_index']:r for r in read(ROOT/'dataset_split_v3.json')['episodes']}
    train={r['window']['episode_index'] for r in schedule}
    assert len(train)==308 and all(episodes[e]['split']=='train' for e in train)
    assert all(r['window']['split']=='train' for r in schedule)
    val=read(ROOT/'alignment/v103_action_key_relation/plan.json')['samples']['validation']
    auxiliary_indices=[r['index'] for r in val]
    assert len(auxiliary_indices)==20 and all(r['spec']['split']=='validation' for r in val)
    assert not train & {r['spec']['episode_index'] for r in val}
    paths = [BASE/name for name in ('common.py','update.py','training.py','entry.py','test_cpu.py','freeze.py',
             'audit.py','GPU.sbatch','CPU.sbatch','authorization.json','plan.json','cpu_fixture_verified.json')]
    paths += [ROOT/name for name in science['sources']]
    paths += [ROOT/'alignment/v67_arps/teacher.py',ROOT/'alignment/v66_arps/teacher_fields.py',
              ROOT/'alignment/v66_arps/temporal.py',ROOT/'alignment/v98_native_relation_qualification/runtime.py',
              ROOT/'alignment/v124_future_noise_medoid/screen.py',ROOT/'alignment/v3/data.py',
              ROOT/'alignment/v6/data.py',ROOT/'alignment/v92_checkpoint_io/checkpoint.py',
              ROOT/'alignment/v84_head_fit/checkpoint.py',ROOT/'alignment/v7/runtime.py',
              ROOT/'alignment/v7/readout.py',ROOT/'alignment/v499_authorized_ice_evaluation/dispatch.py',
              ROOT/'alignment/v143_spatial_grasp_policy/GPU_ENV.sh',
              ROOT/'alignment/v216_contact_direct/production/GPU_7214347_matched_native/updates.jsonl']
    p = dict(utc=datetime.now(timezone.utc).isoformat(),science_plan=science['identity_sha256'],
             initialization=science['initialization'],parent_checkpoint_plan=parent_spec['checkpoint_plan'],
             schedule=schedule,alignment_weight=.001,arms=['matched_native','joint_current_key_value'],
             validation_indices=original['validation_indices'],auxiliary_validation_indices=auxiliary_indices,
             qualification_validation_indices=auxiliary_indices,
             matched_native_endpoint=baseline['point'],
             matched_native_completed=str(ROOT/'alignment/v216_contact_direct/production/GPU_7214347_matched_native/completed.json'),
             baseline_updates=str(ROOT/'alignment/v216_contact_direct/production/GPU_7214347_matched_native/updates.jsonl'),
             original_clean_only=True,source_code_precision_unchanged=True,
             sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))})
    p['identity_sha256']=digest(p)
    write(BASE/'execution_plan.json',p)
    with storage_room() as capacity:
        write(BASE/'admission.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],status='completed',
              plan=p['identity_sha256'],cpu_tests=proof,capacity=capacity,new_cosmos_updates=0))
    print('NATIVE_KV_CPU_ADMITTED',p['identity_sha256'],flush=True)


if __name__=='__main__':
    main()
