import ast
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
from .common import HERE, EV, ROOT, read, sha, digest, source_gate


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['SLURM_JOB_ID']
    assert 'torch' not in sys.modules
    training, _, source = source_gate()
    sources = dict(source['sources'])
    paths = list(HERE.glob('*.py')) + list(HERE.glob('*.sbatch'))
    paths += [ROOT / 'alignment/v26/analysis/curves.py',
              ROOT / 'alignment/v20/retry1/diagnostics/all_case_videos/extract.py',
              ROOT / 'alignment/v30/evaluation/evidence/source_plan.json']
    prior=read(ROOT/'alignment/v29/evidence/full_admission.json')
    previous=__import__('pathlib').Path(prior['runs'][0]['checkpoint']).parent
    paths += [previous/'updates.jsonl',previous/'validation_curve.jsonl']
    paths += [previous/f'validation_{step:05d}.json' for step in [0,500,1000,2000,2500,3500,5000]]
    paths += [HERE.parent/'prepare.py', HERE.parent/'jobs/preflight-6957450.log', HERE/'evidence/preserved_failure.json']
    for path in paths:
        if path.suffix == '.py': ast.parse(path.read_text())
        if path.suffix == '.sbatch': subprocess.run(['bash', '-n', str(path)], check=True)
        sources[str(path.relative_to(ROOT))] = sha(path)
    contract = dict(state='locked_CPU_report_before_new_control_results', CPU_job=os.environ['SLURM_JOB_ID'],
        created_UTC=datetime.now(timezone.utc).isoformat(), training_plan_sha256=training['identity_sha256'],
        evaluation_source_sha256=source['identity_sha256'], retained_updates=5000,
        coverage_source='Authoritative5000 updates.jsonl only; rolled-back restore probes excluded',
        fixed_validation_steps=[0, 500, 1000, 2000, 2500, 3500, 5000], windows=20, episodes=10,
        complete71_episode_validation_is_separate=True, raw_points=True, interpolation=False,
        auxiliary='Preclip normalized sampled-action MSE, moving own-clean target; clean identity is mechanically zero',
        video_cases=40, settings=4, fixed_preaction_steps=[0,64,128,192,256,384],
        no_case_outcome_selection=True, AI_views=0, human_reviews=0,
        formal_or_reserved=False, goal_achieved=False, sources=sources)
    contract['identity_sha256'] = digest(contract)
    with (EV/'source_contract.json').open('x') as f: json.dump(contract, f, indent=2)
    from .common import gate
    assert gate() == contract and 'torch' not in sys.modules
    print({k:v for k,v in contract.items() if k!='sources'}, flush=True)


if __name__ == '__main__': main()
