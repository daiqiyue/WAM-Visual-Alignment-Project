"""Freeze the main protocol only after real qualification; no training is launched."""
import json
from pathlib import Path
from v33.common import ROOT,sha,digest,write,now
from .core import BASE,plan

def main():
    assert not (BASE/'main_execution_plan.json').exists()
    p=plan();q=json.loads((BASE/'qualification_verified.json').read_text())
    assert q['status']=='completed' and q['plan_sha256']==p['identity_sha256']
    reuse=json.loads((BASE/'control_reuse_audit.json').read_text());assert reuse['status']=='completed'
    old=json.loads((ROOT/'alignment/v71_csa_evaluation/evaluation_plan.json').read_text())
    sources=dict(p['sources'])
    for f in BASE.glob('*.py'):sources[str(f.relative_to(ROOT))]=sha(f)
    for f in BASE.glob('*.sbatch'):sources[str(f.relative_to(ROOT))]=sha(f)
    calibration=json.loads((BASE/'calibration_completed.json').read_text())
    stages=list(range(2500,20001,2500))
    value=dict(utc=now(),experiment_plan_sha256=p['identity_sha256'],sources=sources,
        qualification_verification_sha256=sha(BASE/'qualification_verified.json'),
        control_reuse_audit_sha256=sha(BASE/'control_reuse_audit.json'),
        alignment_weight=calibration['alignment_weight'],weight_calibration='four fixed clean train windows; no validation/OOD tuning',
        targets=stages,main_arms=['current','future'] if reuse['admitted'] else ['none','current','future'],
        segment_resource_reason='2500-update scheduling chunks preserve20k total; measured5.1-5.5s/update plus validation/coldload,5h request within16h wall and1920GPUmin/user QoS; avoids unnecessarily reserving8-10h/job',
        control_reuse=reuse if reuse['admitted'] else None,
        validation_indices=list(range(142)),validation_every=1000,
        endpoint_selection='fixed20000; all stage validation retained, no OOD-based checkpoint selection',
        fixed_development_cases=old['cases'],cases_role='alreadyexposedLIBERO10/Long20clean+120threevisualOOD; not fullPlus or unseenfinal',
        evaluation_rule='evaluate locked20k after independent restore/deployment audit; reuse exact existing none case contracts only if admitted',
        initialization='each treatment independentlyC0; never inherit qualification weights or other treatment',
        conditional_extension=dict(max_updates=50000,status='not automatically admitted',rule='require full20k validation/clean review and same-budget control; no blind32-token extension'),
        shared_cap_bytes=400000000000,additional_asset_reservation_bytes=5000000000,
        action_validation_halt_ratio_to_matched_none=2.0,
        catastrophic_halt_ratio_to_initial_none=10.0,
        scheduler=dict(account='ece',qos='coe-ice',partition='coe-gpu',GPU='h200',walltime='05:00:00',max_submit_jobs_per_user=50),
        precision='nativeBF16 action/video with FP32 trainables; same Hopper GPU type as qualification preferred; exact16 prefix gate mandatory',
        no_augmentation=True,OOD_training=False,innovation_weight=0)
    value['identity_sha256']=digest(value);write(BASE/'main_execution_plan.json',value)
    print('Main plan frozen; no job launched:',value['identity_sha256'],value['main_arms'],flush=True)
if __name__=='__main__':main()
