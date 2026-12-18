"""CPU-only paired audit against preserved v7 control; never reruns a policy."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]

def read(path):return json.loads(Path(path).read_text())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write_csv(path,rows):
    if rows:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    priorbase=ROOT/'alignment/v7'
    oldplan=read(priorbase/'evidence/control2000_plan.json')
    plan=read(BASE/'evidence/control2000_plan.json')
    assert oldplan['cases']==plan['cases'],'Cross-stage cases differ'
    modes=['warm_baseline','augmentation_only','memory_consistency']
    observations={};rows=[];initial=[]
    for mode in modes:
        base=priorbase if mode=='warm_baseline' else BASE
        protocol=oldplan if mode=='warm_baseline' else plan
        assert digest({k:v for k,v in protocol.items() if k!='identity_sha256'})==protocol['identity_sha256']
        model=next(m for m in protocol['models'] if m['mode']==mode)
        contract=digest(dict(plan=protocol['identity_sha256'],model=model,sources=protocol['sources']))
        train=base/'outputs/full_data2000_attempt0'/mode/'seed0'
        initialization=read(train/'initialization.json')
        initial.append(initialization['initial_action_and_bridge_sha256'])
        assert initialization['C0']==read(priorbase/'outputs/full_data2000_attempt0/warm_baseline/seed0/initialization.json')['C0']
        for case in plan['cases']:
            folder=base/'outputs/control2000_attempt0'/mode/'seed0'/case['suite']/case['case_id']
            metadata=read(folder/'metadata.json') if (folder/'metadata.json').exists() else None
            valid=bool(metadata and metadata['status']=='completed' and metadata.get('v6_contract')==contract)
            if valid:
                assert metadata['checkpoint_sha256']==model['sha256']
                assert metadata['reset_and_all_chunk_seeds_verified']
                reset=read(folder/'reset.json');assert reset['counter']==0 and reset['RNG_seed']==7 and reset['reference_cache_entries_after']==0
                actions=np.load(folder/'actions.npy');assert actions.shape==(metadata['steps'],7)
                observations[(mode,case['case_id'])]=dict(inputs=read(folder/'first_input.json'),
                    state=np.load(folder/'initial_sim_state.npy'),first_actions=actions[:8])
            rows.append(dict(mode=mode,case_id=case['case_id'],task_index=case['task_index'],suite=case['suite'],category=case['category'],
                success=bool(metadata['success']) if valid else None,status='completed' if valid else 'unavailable',
                checkpoint_sha256=model['sha256'],plan_sha256=protocol['identity_sha256'],
                video=str(folder/'simulator_rollout.mp4') if valid else None,
                source='reused completed v7' if mode=='warm_baseline' else 'new v8'))
    assert len(set(initial))==1,'Initial action/readout parameters differ'
    bycase={(r['mode'],r['case_id']):r for r in rows};pairs=[]
    for mode in modes[1:]:
        for case in plan['cases']:
            key=case['case_id'];a=observations.get(('warm_baseline',key));b=observations.get((mode,key))
            row=dict(method=mode,control='warm_baseline',case_id=key,task_index=case['task_index'],suite=case['suite'],category=case['category'],
                baseline_success=bycase[('warm_baseline',key)]['success'],method_success=bycase[(mode,key)]['success'],
                initial_physics_exact=None,initial_inputs_exact=None,first_chunk_action_RMS_difference=None,comparison=None)
            if a and b:
                row['initial_physics_exact']=np.array_equal(a['state'],b['state'])
                row['initial_inputs_exact']=a['inputs']==b['inputs']
                assert row['initial_physics_exact'] and row['initial_inputs_exact']
                row['first_chunk_action_RMS_difference']=float(np.sqrt(np.mean((a['first_actions']-b['first_actions'])**2)))
                left=row['baseline_success'];right=row['method_success']
                row['comparison']='gain' if right and not left else 'loss' if left and not right else 'both_success' if left else 'both_failure'
            pairs.append(row)
    summaries=[]
    for mode in modes:
        for group in ['clean','plus','Light Conditions','Background Textures','Sensor Noise']:
            chosen=[r for r in rows if r['mode']==mode and (r['suite']==group if group in ['clean','plus'] else r['category']==group)]
            valid=[r for r in chosen if r['status']=='completed']
            summaries.append(dict(mode=mode,group=group,completed=len(valid),planned=len(chosen),
                successes=sum(r['success'] for r in valid) if valid else None,
                success_rate=sum(r['success'] for r in valid)/len(valid) if valid else None))
    write_csv(BASE/'reference_by_case.csv',rows);write_csv(BASE/'reference_paired_cases.csv',pairs)
    write_csv(BASE/'reference_success_summary.csv',summaries)
    complete=all(r['status']=='completed' for r in rows)
    info=dict(status='completed' if complete else 'partial',old_v7_rollouts_reused=40,new_rollouts_from_this_analysis=0,
        valid=sum(r['status']=='completed' for r in rows),planned=120,
        verified_initial_pairs=sum(r['initial_physics_exact'] is True for r in pairs),expected_pairs=80,
        matched_initial_action_and_bridge_sha256=initial[0],scope='exposed development, one seed; not new heldout assessment',
        contrast_note='v8-v8 isolates consistency with matched augmentation; v7-v8 also changes augmentation objective and compute cost')
    (BASE/'evidence/reference_comparison.json').write_text(json.dumps(info,indent=2)+'\n')
    lines=['# v8 comparison with preserved v7 no-augmentation reference','',f'State: {info["status"]}. Reuses40 old trials, performs0 new trials.','',
        '| Model | Clean | OOD | Lighting | Background | Sensor noise |','|---|---:|---:|---:|---:|---:|']
    for mode in modes:
        values=[]
        for group in ['clean','plus','Light Conditions','Background Textures','Sensor Noise']:
            r=next(r for r in summaries if r['mode']==mode and r['group']==group)
            values.append('unavailable' if not r['completed'] else f'{r["successes"]}/{r["completed"]} ({100*r["success_rate"]:.1f}%)')
        lines.append('| '+mode+' | '+' | '.join(values)+' |')
    lines+=['',f'Paired first physical state/observation: {info["verified_initial_pairs"]}/80. Later states may diverge.',
        'Training: same C0 action/readout initialization, seed0 and2000 updates. V8 adds paired photometric/noise action training and consumes more compute.',
        'Primary consistency effect is v8 memory_consistency versus v8 augmentation_only. Cross-stage changes cannot all be called an alignment-loss effect.',
        'A single-seed exposed development subset cannot establish broad robustness. All cases, both gains and losses, are retained.']
    (BASE/'reference_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(info))

if __name__=='__main__':main()
