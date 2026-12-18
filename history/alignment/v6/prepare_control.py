"""Freeze outcome-independent exposed cases and immutable pilot checkpoint links."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]

def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):value.update(chunk)
    return value.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    target=BASE/'evidence/closedloop_plan.json';assert not target.exists(),'Already frozen'
    legacy=json.loads((ROOT/'alignment/v5/plan.json').read_text())
    dev=json.loads((ROOT/'development_protocol_v3.json').read_text())
    tasks=[0,1,2,3]
    cases=[dict(row,category='Clean' if row['suite']=='clean' else row['spec']['category'])
           for row in legacy['cases'] if row['task_index'] in tasks]
    assert len(cases)==8
    for row in cases:
        assert row['spec'] in dev[row['suite']]
    modes=['multilayer_baseline','agra_dinov2','agra_theia'];models=[]
    for mode in modes:
        out=BASE/'outputs/full_data500_attempt0'/mode/'seed0'
        status=json.loads((out/'status.json').read_text())
        assert status['status']=='completed' and status['updates_completed']==500 and status['resume_test']['passed']
        source=(out/'latest.pt').resolve()
        physical=source.with_name('step_00500_control_locked.pt')
        if not physical.exists():os.link(source,physical)
        assert source.stat().st_ino==physical.stat().st_ino
        alias=out/physical.name
        if not alias.is_symlink():
            assert not alias.exists();alias.symlink_to(physical)
        models.append(dict(mode=mode,training_seed=0,step=500,checkpoint=str(alias),shared_checkpoint=str(physical)))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for model,value in zip(models,pool.map(lambda row:sha(row['checkpoint']),models)):model['sha256']=value
    dependencies=['alignment/v6/evaluate_control.py','alignment/v6/runtime.py',
                  'alignment/v6/readout.py','alignment/v6/checkpoint.py','alignment/v6/teachers.py',
                  'alignment/v6/storage.py','alignment/v3/evaluate.py','alignment/v3/formal_render.py',
                  'phase1/scripts/run_diagnostic.py','alignment/scripts/evaluate_plus.py',
                  'alignment/scripts/isolated_render.py','alignment/scripts/bind_egl_cuda.py']
    historical=max(r['max_wall_seconds_per_policy_step'] for r in legacy['historical_timing'] if 'H100' in r['historical_hardware'])
    conservative=24*520*historical*1.1+300
    assert conservative<3000 and 3990+3000<=7200
    plan=dict(created_UTC=datetime.now(timezone.utc).isoformat(),role='new exposed-development evaluation; not formal',
              models=models,cases=cases,task_indices=tasks,scope='4/10 LIBERO-10 tasks; four clean and four Plus variants per model',
              selection_rule='First four task indices, old clean init0; old OOD category task_index%3; no model outcome used',
              original_60_trial_proposal='reduced to24 before any new control result due full-horizon budget estimate',
              trials_per_model=8,max_new_rollouts=24,training_seed=0,policy_seed=7,
              RNG_rule='reset counter/cache/RNG every trial; chunk video seed7+i, action seed8+i',
              cases_source=str(ROOT/'development_protocol_v3.json'),cases_source_sha256=sha(ROOT/'development_protocol_v3.json'),
              native_replan_actions=8,native_step_limit=520,video_predict_passes_per_chunk=1,action_denoise_steps=4,
              GPU_hours_prior=3990/3600,overall_GPU_hours_cap=2.,max_job_seconds=3000,
              conservative_seconds=conservative,historical_H100_max_seconds_per_env_step=historical,
              budget_rule='full520-step assumption,10% extra readout margin,300s setup; partial/time-limit cases remain explicit',
              sources={p:sha(ROOT/p) for p in dependencies},human_reviews=0)
    plan['identity_sha256']=digest(plan)
    target.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(identity=plan['identity_sha256'],cases=len(cases),models=len(models),
                          new_rollouts=24,conservative_minutes=conservative/60),indent=2))

if __name__=='__main__':main()
