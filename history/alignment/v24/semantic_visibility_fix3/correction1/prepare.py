import datetime
import shutil
from .common import HERE,LEGACY,read,sha,digest,write_new


def main():
    from v24.semantic_visibility_fix3.common import gate as parent_gate
    parent=parent_gate();audit=read(HERE.parent/'evidence/audit_admission.json');assert audit['passed']
    keys={(r['setting'],r['task_index']) for r in audit['affected']};assert keys
    cases=[c for c in parent['cases'] if (c['setting'],c['task_index']) in keys]
    names=['common.py','prepare.py','worker.py','batch.py','run.sbatch','admit.py','admit.sbatch','review.py','review.sbatch']
    files=[HERE/n for n in names]+[HERE.parent/'evidence/audit_admission.json',LEGACY/'evidence/conditional_by_case.csv']
    for c in cases:
        folder=LEGACY/'outputs'/c['setting']/f'task{c["task_index"]:02d}'/'native'
        files += [folder/'result.json',folder/'branch_start.npz',folder/'branch_start_RNG.pt']
    plan=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),state='planned_affected_canonical_reruns_only',
        semantic_fix_plan_sha256=parent['identity_sha256'],audit_admission_sha256=sha(HERE.parent/'evidence/audit_admission.json'),
        models=[m for m in parent['models'] if m['setting'] in {c['setting'] for c in cases}],cases=cases,
        conditions=['canonical_current'],prefix_steps=128,absolute_horizon=520,replan_steps=8,policy_seed=7,
        role='Corrected privileged current-RGB old-development diagnostic; not an alignment method or formal result',
        new_conditional_rollouts=len(cases),reused_native_rollouts=20,reused_unchanged_canonical_rollouts=len(audit['unchanged']),
        selection='All and only cases with measured corrected-vs-legacy policy RGB change; no success/outcome selection',
        unchanged='Checkpoint, counter16, video/action seeds23/24 onward, original source OOD dynamics/proprio/instruction, native action head, future Gaussian tokens and4-step sampler',
        changed='Only declared current semantic site alpha copied into canonical render, preserving native stove visibility',
        original_results_preserved=True,training_updates=0,formal_or_reserved=False,goal_achieved=False,
        sources={str(p.resolve()):sha(p) for p in files})
    plan['identity_sha256']=digest(plan);write_new(HERE/'evidence/plan.json',plan)
    archive=HERE/'evidence/source_snapshot';archive.mkdir()
    for n in names:shutil.copyfile(HERE/n,archive/n)
    print(dict(plan_sha256=plan['identity_sha256'],affected=[(c['setting'],c['task_index']) for c in cases],new_rollouts=len(cases)))


if __name__=='__main__':main()
