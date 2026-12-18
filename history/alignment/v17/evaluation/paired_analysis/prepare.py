"""Freeze analysis while new seed1/2 development outcomes are still unobserved."""
import ast
import datetime
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
HERE=Path(__file__).resolve().parent
PLAN=HERE/'plan.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def load_plan():
    p=read(PLAN);assert digest({k:v for k,v in p.items() if k!='identity_sha256'})==p['identity_sha256']
    for name,value in p['sources'].items():assert sha(ROOT/name)==value,name
    return p

def main():
    assert not PLAN.exists()
    base=ROOT/'alignment/v17';parent=read(base/'training_plan.json')
    assert not (base/'training_jobs/after_full.json').exists() and not (base/'evaluation/summary.json').exists(),'Fix before any new seed1/2 control result'
    assert len(parent['evaluation_cases'])==40
    groups={(c['spec']['base_task_name'],c['spec'].get('init_state_id',0)) for c in parent['evaluation_cases']};assert len(groups)==10
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch'))+[base/'training_plan.json',base/'diagnostics/feature_drift/GPU_accounting_supplement.json',ROOT/'alignment/v16/monitoring/completed_development/summary.json']
    sources={str(p.relative_to(ROOT)):sha(p) for p in paths}
    for p in paths:
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
    p=dict(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_plan_sha256=parent['identity_sha256'],sources=sources,
        analysis='All three training seeds and all fixed40 cases; paired method-control outcomes; independently resample seed rows and task columns with replacement',
        training_seeds=[0,1,2],groups=['Clean','OOD','Light','Background','Sensor'],bootstrap_repeats=20000,bootstrap_seed=20261109,percentiles=[2.5,97.5],
        interpretation='Descriptive percentile ranges only. Three seeds and ten exposed task/init groups do not establish calibrated95percent coverage, unseen-init/family generalization or universal significance.',
        common_draws='Reuse the same seed/task draws across methods, perturbation groups and clean-OOD gap decomposition',
        raw_counts_first=True,never_treat_240_as_independent_physical_cases=True,unique_case_specs=40,unique_task_initialization_groups=10,
        old_common_failure_cases=['plus_case002','plus_case014','plus_case019','plus_case020','plus_case022','plus_case023','plus_case027','plus_case028','plus_case029'],
        hard_subset_role='Fixed prior12-model common-failure diagnostic, not benchmark denominator or selected new evaluation',
        checkpoint_selection='All six fixed5000; seed0 reused, no new checkpoint selection',formal_or_reserved=False,
        resources='CPU only; after successful primary240 audit. Add independent completed290GPU-second diagnostic exactly once to the new model-cohort cost.',
        sources_reference=[dict(title='The pigeonhole bootstrap',author='Art B. Owen',year=2007,url='https://arxiv.org/abs/0712.1111',role='Separately resampling crossed row/column factors; does not validate our small-three-seed coverage')],
        goal_achieved=False,new_GPU_jobs=0,new_training=0,new_rollouts=0)
    p['identity_sha256']=digest(p);PLAN.write_text(json.dumps(p,indent=2)+'\n');print(json.dumps(dict(identity_sha256=p['identity_sha256'],source_files=len(sources))))
if __name__=='__main__':main()
