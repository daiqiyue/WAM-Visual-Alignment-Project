"""Read-only count of complete rollouts while figure/storage aggregation runs independently."""
from pathlib import Path
import json
import subprocess
from v33.common import ROOT,digest,now,sha,write
BASE=ROOT/'alignment/v38'

def main():
    plan=json.loads((BASE/'evaluation_plan.json').read_text());assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    controlplan=json.loads(Path(plan['reference_plan']).read_text());assert controlplan['cases']==plan['cases']
    completion=json.loads(Path(plan['reference_completion']).read_text());assert completion['status']=='completed'
    assert sha(completion['summary'])==completion['summary_sha256'];controlsummary=json.loads(Path(completion['summary']).read_text())
    jobs=json.loads((BASE/'evaluation_jobs.json').read_text());assert len(jobs)==4
    ids=set(map(str,jobs.values()));raw=subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State,ExitCode'],text=True,timeout=45)
    states={p[0]:p[1:3] for line in raw.splitlines() if (p:=line.split('|'))[0] in ids};assert set(states)==ids and all(v==['COMPLETED','0:0'] for v in states.values())
    actual={};hashes={}
    for shard in range(4):
        p=BASE/f'evaluation/full_head_theia/shard{shard}/status.json';d=json.loads(p.read_text())
        assert d['status']=='completed' and d['completed_trials']==10 and d['plan_sha256']==plan['identity_sha256']
        assert d['checkpoint_sha256']==plan['models']['full_head_theia']['sha256']
        assert d['inference_contract']['label_teacher_absent'] and not d['inference_contract']['alignment_projector_retained']
        hashes[str(p)]=sha(p)
        for r in d['results']:
            assert r['case_id'] not in actual;actual[r['case_id']]=r['metadata']
    assert set(actual)=={c['case_id'] for c in plan['cases']}
    rows=[]
    for case in plan['cases']:
        guards=[]
        for arm,path,model,identity in [('full_head_theia',actual[case['case_id']],plan['models']['full_head_theia'],plan),
            ('scratch_baseline',plan['reference'][case['case_id']]['metadata'],plan['reference_model'],controlplan)]:
            p=Path(path);d=json.loads(p.read_text());folder=p.parent
            assert d['status']=='completed' and isinstance(d['success'],bool) and not d['exceptions']
            assert d['checkpoint_sha256']==model['sha256'] and d['case_id']==case['case_id'] and d['reset_and_all_chunk_seeds_verified']
            contract=json.loads((folder/'trial_contract.json').read_text())
            for key,value in dict(arm=arm,case_id=case['case_id'],spec=case['spec'],checkpoint_sha256=model['sha256'],protocol_sha256=identity['identity_sha256']).items():assert contract[key]==value
            trace=[json.loads(s) for s in (folder/'action_trace.jsonl').read_text().splitlines()]
            assert len(trace)==(d['steps']+7)//8
            assert all(r['chunk']==i and r['counter_before']==i and r['video_seed']==7+i and r['action_seed']==8+i and r['all_finite'] and r['shape']==[8,7] for i,r in enumerate(trace))
            reset=json.loads((folder/'reset.json').read_text());assert reset['counter']==0 and reset['reference_cache_entries_after']==0 and reset['RNG_seed']==7
            for name in ['canonical_start_guard.json','raw_initial_state_guard.json']:assert json.loads((folder/name).read_text())['passed']
            guards.append(json.loads((folder/'canonical_start_guard.json').read_text())['actual'])
            hashes[str(p)]=sha(p)
            if arm=='scratch_baseline':assert controlsummary['evidence_sha256'][str(p)]==sha(p)
            rows.append(dict(arm=arm,case_id=case['case_id'],task_index=case['task_index'],category=case['category'],success=int(d['success']),steps=d['steps'],metadata=str(p),checkpoint_sha256=model['sha256']))
        assert guards[0]==guards[1]
    keyed={(r['arm'],r['case_id']):r for r in rows};rates=[];pairs=[]
    for category in ['Clean','Light Conditions','Background Textures','Sensor Noise','OOD']:
        cases=[c for c in plan['cases'] if (c['category']!='Clean' if category=='OOD' else c['category']==category)]
        for arm in ['scratch_baseline','full_head_theia']:
            wins=sum(keyed[arm,c['case_id']]['success'] for c in cases);rates.append(dict(arm=arm,category=category,successes=wins,trials=len(cases),success_percent=100*wins/len(cases)))
        gains=[c['case_id'] for c in cases if keyed['full_head_theia',c['case_id']]['success']>keyed['scratch_baseline',c['case_id']]['success']]
        losses=[c['case_id'] for c in cases if keyed['full_head_theia',c['case_id']]['success']<keyed['scratch_baseline',c['case_id']]['success']]
        pairs.append(dict(category=category,gains=gains,losses=losses,net=len(gains)-len(losses)))
    result=dict(status='completed_source_rollout_validation_and_direct_counts',utc=now(),new_completed_rollouts=40,reused_reference_rollouts=40,rates=rates,pairs=pairs,
        plan_sha256=plan['identity_sha256'],source_evidence_sha256=hashes,scheduler=states,
        source_script_sha256=sha(__file__),official_figure_aggregation='separate existingCPUprocess; may still await Shareddu; no duplicate assets or completion-marker write',
        new_GPU_compute=0,new_training_updates=0,new_policy_rollouts=0,
        interpretation='Actual matched20k raw-memory heads, one trainingseed, exposedLongvisualdevelopment subset only. Conditional paired starts/RNGrules, notsame laterstates. No general robustness/convergence claim. Prelocked50kconfig unchanged.')
    p=BASE/'direct_completed40_review.json';assert not p.exists();write(p,result)
    print(json.dumps(dict(rates=rates,pairs=pairs),indent=2))
if __name__=='__main__':main()
