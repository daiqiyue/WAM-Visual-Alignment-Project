"""Admit clean20k only after actual three-arm optimizer and CPU qualification."""
import ast
import copy
from datetime import datetime,timezone
import os

from .study_common import BASE,ROOT,ARMS,checked,read,write,sha,digest,done,storage_room


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE/'TRAINING_ADMITTED.json').exists()
    pointer=read(BASE/'QUALIFICATION_VERIFIED.json');done(pointer['job'])
    assert sha(pointer['path'])==pointer['sha256'];qualified=read(pointer['path'])
    assert qualified['all_three_arms_passed'] and qualified['full_optimizer_parameters_RNG_digest_verified']
    common=ROOT/'alignment/policy_reference_alignment/training/reference_control/GPU_7287300_attempt_0/validation_10000.json'
    validation=read(common);assert len(validation['windows'])==142 and validation['episodes']==71
    old_contract_path=ROOT/'alignment/policy_reference_alignment/development_contract.json'
    old_contract=read(old_contract_path)
    assert len(old_contract['case_ids'])==140 and old_contract['suites']==dict(clean=20,plus=120)
    assert sha(ROOT/old_contract['manifest'])==old_contract['manifest_sha256']
    files=[BASE/name for name in ('train.py','TRAIN_GPU.sbatch','final_audit.py','FINAL_CPU.sbatch','prepare_training.py','PREPARE_CPU.sbatch',
        'audit_qualification.py','AUDIT_CPU.sbatch','development.py','EVAL_GPU.sbatch','EVAL_CPU.sbatch','report.py','REPORT_CPU.sbatch','submit_chain.py','recover_submission.py')]
    files.extend([common,old_contract_path,ROOT/old_contract['manifest'],__import__('pathlib').Path(pointer['path'])])
    for f in files:
        if f.suffix=='.py':ast.parse(f.read_text())
    sources={str(f.relative_to(ROOT)):sha(f) for f in files}
    for name,value in qualified.get('recovery_sources',{}).items():
        assert sha(ROOT/name)==value; sources[name]=value
    if 'recovery_contract' in qualified:
        path=__import__('pathlib').Path(qualified['recovery_contract'])
        assert sha(path)==qualified['recovery_contract_sha256']
        sources[str(path.relative_to(ROOT))]=sha(path)
    job=os.environ['SLURM_JOB_ID'];out=BASE/('admission_CPU_'+job);out.mkdir()
    plans={}
    with storage_room() as capacity:
        (BASE/'training_plans').mkdir()
        for arm in ARMS:
            q=checked(arm);r=qualified['results'][arm]
            assert q['identity_sha256']==r['plan'] and r['retained_new_updates']==16
            assert sha(r['bundle']['recovery']['path'])==r['bundle']['recovery']['sha256']
            p=copy.deepcopy(q);p.pop('identity_sha256')
            p.update(qualification_plan=q['identity_sha256'],qualification=pointer,
                long_training_admitted=True,admitted_utc=datetime.now(timezone.utc).isoformat(),
                allocation_boundaries=[2000,4000,5000,7000,9000,10000,12000,14000,16000,18000,20000],
                validation_offsets=[1000,2000,5000,10000,15000,20000],
                common_validation=dict(path=str(common),sha256=sha(common)),
                development=dict(cases=old_contract['case_ids'],protocol=old_contract['protocol_sha256'],
                    manifest=old_contract['manifest'],manifest_sha256=old_contract['manifest_sha256'],
                    final_step=30000,new_updates=20000,selected_by='Predeclared final budget, never by Plus outcomes.',
                    exposed_development_only=True,unseen_final_holdout_accessed=False,
                    new_rollouts_per_arm=140,three_arm_new_rollouts=420,asset_bytes_per_arm=128000000),
                Slurm='One H100 per arm, same original job self-requeued only after durable boundaries, max2000updates/allocation.',
                objective_comparison='Only current-mean target differs. Same global lambda for task/teacher; initial gradient strengths need not match. Data/budget change is shared, not attributed to alignment.')
            p['sources'].update(sources);p['identity_sha256']=digest(p)
            write(BASE/'training_plans'/f'{arm}.json',p);plans[arm]=p['identity_sha256']
        result=dict(status='completed_actual_qualification_gated_training_admission',CPU_job=job,
            qualification=pointer,training_plans=plans,capacity=capacity,
            actual_long_training_updates=0,new_rollouts=0,planned_new_updates_each=20000,
            old_results_unchanged=True,original_clean_LIBERO10_only=True)
        write(out/'completed.json',result)
        write(BASE/'TRAINING_ADMITTED.json',dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'),job=job))
    print('REAL_QUALIFICATION_GATED_CLEAN20K_ADMITTED',flush=True)


if __name__=='__main__':main()
