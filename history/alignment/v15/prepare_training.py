"""Freeze the single missing factorial arm and every execution source before GPU use."""
import ast
import datetime
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'alignment/v15'
PARENT=ROOT/'alignment/v14'
PLAN=BASE/'training_plan.json'
MODES=('native_photometric_readout',)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def main():
    assert not PLAN.exists(),'Preserve frozen sources; changes require a separate attempt'
    scope=read(BASE/'factorial_plan.json');parent=read(PARENT/'training_plan.json')
    assert digest({k:v for k,v in scope.items() if k!='identity_sha256'})==scope['identity_sha256']
    assert parent['identity_sha256']==scope['parent_training_plan_sha256']
    assert sha(scope['parent_result'])==scope['parent_result_sha256']
    assert read(scope['parent_result'])['valid_trials']==120
    assert scope['evaluation_cases']==parent['evaluation_cases']
    assert scope['evaluation_cases_sha256']==digest(scope['evaluation_cases'])
    for field in ['window_plan_sha256','render_plan_sha256']:assert scope[field]==parent[field]
    sources=dict(read(PARENT/'evaluation_overlap/protocol.json')['sources'])
    own=list(BASE.glob('*.py'))+list(BASE.glob('*.sbatch'))
    own+=list((BASE/'evaluation').glob('*.py'))+list((BASE/'evaluation').glob('*.sbatch'))
    for path in own:
        if path.suffix=='.py':ast.parse(path.read_text(),filename=str(path))
        sources[str(path.relative_to(ROOT))]=sha(path)
    initial='alignment/v14/outputs/native2000_attempt0/native_photometric/seed0/'
    for name in ['alignment/v15/factorial_plan.json','alignment/v14/evaluation_overlap/summary.json',
                 initial+'initialization.json',initial+'validation_00000.json',initial+'updates.jsonl']:
        sources[name]=sha(ROOT/name)
    assert all(sha(ROOT/name)==expected for name,expected in sources.items())
    plan={k:v for k,v in parent.items() if k not in ['identity_sha256','created_UTC','sources']}
    plan.update(status='frozen_v15_missing_factorial_cell_before_GPU',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        modes=list(MODES),labels={'smoke':'smoke16_attempt0','full':'native2000_attempt0'},
        alignment_weights={MODES[0]:.1},parent_training_plan_sha256=parent['identity_sha256'],
        scope_plan_sha256=scope['identity_sha256'],parent_result_sha256=scope['parent_result_sha256'],
        parent_initial_validation=initial+'validation_00000.json',parent_update_log=initial+'updates.jsonl',
        augmentation='Original v8 photometric on native clean; no procedural background in training',
        comparison='Only auxiliary weight0 to0.1 versus completed native_photometric; same moving own-clean readout',
        new_policy_rollouts_planned=40,reuse_parent_valid_rollouts=120,
        evaluation_not_started=True,job_walltime_seconds=5400,
        category_display_map={'Clean':'Clean','Light':'Light Conditions','Background':'Background Textures','Sensor':'Sensor Noise'},
        task_bootstrap={'repeats':20000,'seed':20261109,'scope':'One training seed, exposed fixed cases; descriptive only'},
        scope='Adaptive development after v14 outcomes; no new formal/reserved test',sources=sources)
    plan['identity_sha256']=digest(plan);PLAN.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(status=plan['status'],sources=len(sources),plan_sha256=plan['identity_sha256'],scope_sha256=scope['identity_sha256'])))


if __name__=='__main__':main()
