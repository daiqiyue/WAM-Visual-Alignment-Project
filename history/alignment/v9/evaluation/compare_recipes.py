"""CPU paired old/new augmentation comparison at the SAME2000 update budget."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    plan=json.loads((BASE/'evidence/control2000_plan.json').read_text())
    old=json.loads((ROOT/'alignment/v8/evidence/control2000_plan.json').read_text())
    assert plan['cases']==old['cases']
    records=[];observations={};sources={}
    for recipe,base in [('v8_original',ROOT/'alignment/v8'),('v9_coverage',BASE)]:
        source=base/'closedloop_by_case.csv';sources[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
        rows=list(csv.DictReader(source.open()));assert len(rows)==80
        for r in rows:
            assert int(r['checkpoint_step'])==2000
            valid=r['status']=='completed'
            if valid:
                assert r['reset_RNG_action_trace_verified']=='True'
                path=base/'outputs/control2000_attempt0'/r['mode']/'seed0'/r['suite']/r['case_id']
                observations[recipe,r['mode'],r['case_id']]=(np.load(path/'initial_sim_state.npy'),
                    json.loads((path/'first_input.json').read_text()),np.load(path/'actions.npy')[:8])
            records.append(dict(recipe=recipe,mode=r['mode'],case_id=r['case_id'],suite=r['suite'],
                category=r['category'],task_index=r['task_index'],status=r['status'],
                success=(r['success']=='True') if valid else None,checkpoint_sha256=r['checkpoint_sha256']))
    lookup={(r['recipe'],r['mode'],r['case_id']):r for r in records};pairs=[]
    for mode in ['augmentation_only','memory_consistency']:
        for case in plan['cases']:
            key=case['case_id'];a=observations.get(('v8_original',mode,key));b=observations.get(('v9_coverage',mode,key))
            row=dict(mode=mode,case_id=key,task_index=case['task_index'],suite=case['suite'],category=case['category'],
                old_success=lookup['v8_original',mode,key]['success'],new_success=lookup['v9_coverage',mode,key]['success'],
                initial_physics_exact=None,initial_inputs_exact=None,first_chunk_executed_action_RMS_difference=None,comparison=None)
            if a is not None and b is not None:
                row['initial_physics_exact']=np.array_equal(a[0],b[0]);row['initial_inputs_exact']=a[1]==b[1]
                assert row['initial_physics_exact'] and row['initial_inputs_exact']
                count=min(len(a[2]),len(b[2]))
                row['first_chunk_executed_action_RMS_difference']=float(np.sqrt(np.mean((a[2][:count]-b[2][:count])**2))) if count else None
                x,y=row['old_success'],row['new_success']
                row['comparison']='gain' if y and not x else 'loss' if x and not y else 'both_success' if x else 'both_failure'
            pairs.append(row)
    groups=['clean','plus','Light Conditions','Background Textures','Sensor Noise'];summary=[]
    for recipe in ['v8_original','v9_coverage']:
        for mode in ['augmentation_only','memory_consistency']:
            for group in groups:
                chosen=[r for r in records if r['recipe']==recipe and r['mode']==mode and
                        (r['suite']==group if group in ['clean','plus'] else r['category']==group)]
                valid=[r for r in chosen if r['status']=='completed'];n=len(valid)
                success=sum(r['success'] for r in valid) if n else None
                summary.append(dict(recipe=recipe,mode=mode,group=group,completed=n,planned=len(chosen),
                    successes=success,success_rate=success/n if n else None))
    write_csv(BASE/'recipe_comparison_by_case.csv',records);write_csv(BASE/'recipe_comparison_pairs.csv',pairs)
    write_csv(BASE/'recipe_success_summary.csv',summary)
    complete=all(r['status']=='completed' for r in records)
    result=dict(status='completed' if complete else 'partial',reused_v8_trials=80,
        new_v9_trials=sum(r['recipe']=='v9_coverage' and r['status']=='completed' for r in records),
        verified_cross_recipe_pairs=sum(r['initial_physics_exact'] is True for r in pairs),expected_pairs=80,
        training_updates_per_model=2000,source_hashes=sources,new_rollouts_from_analysis=0,
        scope='single-seed exposed development; no heldout or full LIBERO-Plus claim')
    (BASE/'evidence/recipe_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Same-budget augmentation-recipe comparison','',f'State:{result["status"]}. Old80 reused; new80 only.',
        'Within v9 compares the additional alignment loss at matched augmentation. Cross-recipe differences include augmentation.',
        'This is descriptive, one training seed and exposed development cases.','',
        '|Recipe|Model|Clean|OOD|Lighting|Background|Sensor|','|---|---|---:|---:|---:|---:|---:|']
    for recipe in ['v8_original','v9_coverage']:
        for mode in ['augmentation_only','memory_consistency']:
            selected=[r for r in summary if r['recipe']==recipe and r['mode']==mode];values=[]
            for group in groups:
                r=next(x for x in selected if x['group']==group)
                values.append('unavailable' if r['successes'] is None else f'{r["successes"]}/{r["completed"]}')
            lines.append('|'+recipe+'|'+mode+'|'+'|'.join(values)+'|')
    lines+=['','All cross-recipe flips, both directions:','']
    for r in pairs:
        if r['comparison'] in ['gain','loss']:lines.append(f'- {r["mode"]} {r["case_id"]}: {r["comparison"]}.')
    lines+=['','Only initial states/inputs and RNG rules are paired; subsequent trajectories may diverge. No human failure review is fabricated.']
    (BASE/'recipe_comparison.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
