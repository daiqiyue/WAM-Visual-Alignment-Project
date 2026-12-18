"""Fix all40 old development cases and evaluation code before new outcomes."""
from collections import Counter
import datetime
import json
from .common import ROOT,BASE,HERE,PLAN,sha,digest,MODES


def main():
    destination=HERE/'protocol.json';assert not destination.exists()
    training=json.loads(PLAN.read_text());cases=training['evaluation_cases']
    assert len(cases)==40 and Counter(c['suite'] for c in cases)=={'clean':10,'plus':30}
    assert Counter(c['category'] for c in cases)=={'Clean':10,'Light Conditions':10,'Background Textures':10,'Sensor Noise':10}
    assert len({(c['suite'],c['case_id']) for c in cases})==40
    assert all(c['spec']['policy_seed']==7 for c in cases)
    sources=dict(training['sources'])
    for path in list(HERE.glob('*.py'))+list(HERE.glob('*.sbatch')):sources[str(path.relative_to(ROOT))]=sha(path)
    plan=dict(status='prospective_fixed_development_protocol_not_run',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              training_plan_sha256=training['identity_sha256'],models=list(MODES),cases=cases,cases_sha256=digest(cases),
              endpoint_step=2000,selection='all three fixed2000 checkpoints, no score-based selection',
              checkpoint_hashes='populate only from actual successful CPU admissions',
              trials_per_model=40,maximum_new_trials=120,formal_or_reserved=False,
              category_display_map={'Clean':'Clean','Light':'Light Conditions','Background':'Background Textures','Sensor':'Sensor Noise'},
              role='one seed0, exposed old development subset only; not full LIBERO-Plus',
              native_renderer_and_action_protocol='unchanged v7/v3 body, RNG7+chunk/8+chunk, replan8,520step limit, two original cameras',
              pairing='same initial physical state, same first input and random-number rules; trajectories naturally diverge',
              inference_teacher=False,inference_auxiliary_hooks=False,renderer_not_a_policy_input=True,
              comparisons=[['native_photometric','native_background_aug'],['native_background_aug','native_background_readout'],['native_photometric','native_background_readout']],
              task_bootstrap=dict(repeats=20000,seed=20261109,scope='conditional one-seed description, not training-seed or unseen-perturbation uncertainty'),
              GPU_per_job=1,job_walltime_seconds=5400,user_GPU_hour_cap=None,valid_step_limit_failures_never_rerun=True,
              incomplete_or_infrastructure_error='keep separate, never impute policy failure/success',sources=sources)
    plan['identity_sha256']=digest(plan);(HERE/'jobs').mkdir(exist_ok=True);destination.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(status=plan['status'],cases=40,maximum_trials=120,sources=len(sources),identity_sha256=plan['identity_sha256'])))


if __name__=='__main__':main()
