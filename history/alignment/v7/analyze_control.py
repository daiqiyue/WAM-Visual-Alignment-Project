"""CPU-only raw case counts and paired-start audit; missing results stay empty."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]

def read(path):
    return json.loads(path.read_text()) if path.exists() else None

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    plan=read(BASE/'evidence/control2000_plan.json')
    assert plan and digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    rows=[];observed={};statuses={}
    for model in plan['models']:
        mode=model['mode'];out=BASE/'outputs/control2000_attempt0'/mode/'seed0'
        statuses[mode]=read(out/'status.json')
        contract=dict(plan=plan['identity_sha256'],model=model,sources=plan['sources'])
        for case in plan['cases']:
            dest=out/case['suite']/case['case_id'];meta=read(dest/'metadata.json')
            valid=bool(meta and meta['status']=='completed' and meta.get('v6_contract')==digest(contract))
            row=dict(mode=mode,training_seed=0,checkpoint_step=model['step'],case_id=case['case_id'],
                     task_index=case['task_index'],base_task_name=case['spec']['base_task_name'],
                     suite=case['suite'],category=case['category'],
                     Plus_id=case['spec'].get('id'),Plus_name=case['spec'].get('name'),
                     difficulty=case['spec'].get('difficulty_level'),
                     status='completed' if valid else ('unverified_completed' if meta and meta['status']=='completed' else meta['status'] if meta else 'not_run'),
                     success=meta['success'] if valid else None,steps=meta['steps'] if valid else None,
                     termination_reason=meta.get('termination_reason') if valid else None,
                     seconds=meta.get('elapsed_seconds',meta.get('seconds')) if valid else None,
                     checkpoint_sha256=model['sha256'],plan_sha256=plan['identity_sha256'],
                     video=str(dest/'simulator_rollout.mp4') if (dest/'simulator_rollout.mp4').exists() else None,
                     shared_video=str((dest/'simulator_rollout.mp4').resolve()) if (dest/'simulator_rollout.mp4').exists() else None,
                     source='new v7 exposed-development,10 tasks; not formal',human_failure_annotation='unavailable')
            if valid:
                trace=[json.loads(line) for line in (dest/'action_trace.jsonl').read_text().splitlines()]
                reset=read(dest/'reset.json')
                assert reset['counter']==0 and reset['reference_cache_entries_after']==0 and reset['RNG_seed']==7
                assert len(trace)==(meta['steps']+7)//8
                assert all(t['chunk']==i and t['counter_before']==i and t['video_seed']==7+i and t['action_seed']==8+i for i,t in enumerate(trace))
                actions=np.load(dest/'actions.npy');assert actions.shape==(meta['steps'],7) and np.isfinite(actions).all()
                inputs=read(dest/'first_input.json');assert inputs is not None
                state=np.load(dest/'initial_sim_state.npy');assert np.isfinite(state).all()
                observed[(mode,case['case_id'])]=dict(inputs=inputs,state=state,actions=actions)
                row['reset_RNG_action_trace_verified']=True
            else:row['reset_RNG_action_trace_verified']=None
            rows.append(row)
    write_csv(BASE/'closedloop_by_case.csv',rows)
    summaries=[]
    for mode in statuses:
        for suite in ['clean','plus']:
            selected=[r for r in rows if r['mode']==mode and r['suite']==suite]
            valid=[r for r in selected if r['status']=='completed']
            summaries.append(dict(mode=mode,suite=suite,completed=len(valid),planned=len(selected),
                                  successes=sum(bool(r['success']) for r in valid) if valid else None,
                                  success_rate=sum(bool(r['success']) for r in valid)/len(valid) if valid else None,
                                  scope='10/10 tasks; exposed development; one seed'))
    write_csv(BASE/'closedloop_success_summary.csv',summaries)
    categories=[]
    for mode in statuses:
        for category in sorted({r['category'] for r in rows if r['suite']=='plus'}):
            selected=[r for r in rows if r['mode']==mode and r['category']==category]
            valid=[r for r in selected if r['status']=='completed']
            categories.append(dict(mode=mode,category=category,completed=len(valid),planned=len(selected),
                                   successes=sum(bool(r['success']) for r in valid) if valid else None))
    write_csv(BASE/'closedloop_by_category.csv',categories)
    pairs=[];baseline='warm_baseline'
    by_case={(r['mode'],r['case_id']):r for r in rows}
    for mode in ['warm_dinov2','warm_theia']:
        for case in plan['cases']:
            key=case['case_id'];a=observed.get((baseline,key));b=observed.get((mode,key))
            row=dict(method=mode,control=baseline,case_id=key,suite=case['suite'],
                     baseline_success=by_case[(baseline,key)]['success'],method_success=by_case[(mode,key)]['success'],
                     initial_physics_exact=None,initial_input_exact=None,first_chunk_executed_action_RMS_difference=None,
                     comparison=None)
            if a and b:
                row['initial_physics_exact']=np.array_equal(a['state'],b['state'])
                row['initial_input_exact']=a['inputs']==b['inputs']
                assert row['initial_physics_exact'] and row['initial_input_exact'],'Paired starting conditions do not match'
                n=min(8,len(a['actions']),len(b['actions']))
                row['first_chunk_executed_action_RMS_difference']=float(np.sqrt(np.mean((a['actions'][:n]-b['actions'][:n])**2)))
                left=row['baseline_success'];right=row['method_success']
                row['comparison']='gain' if right and not left else 'loss' if left and not right else 'both_success' if left else 'both_failure'
            pairs.append(row)
    write_csv(BASE/'closedloop_paired_cases.csv',pairs)
    complete=all(r['status']=='completed' for r in rows)
    summary=dict(status='completed' if complete else 'partial',planned=len(rows),valid=sum(r['status']=='completed' for r in rows),
                 scope=plan.get('scope',plan['role']),plan_sha256=plan['identity_sha256'],success=summaries,
                 initial_pairing_verified=sum(r['initial_physics_exact'] is True for r in pairs),
                 expected_pairs=len(pairs),new_formal_evaluation=False,human_reviews=0,
                 inference_cost={m:None if s is None else s.get('neural_chunk_latency_seconds') for m,s in statuses.items()})
    (BASE/'evidence/closedloop_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# v7 closed-loop development results','',
           '**All10 tasks, one training seed,2000-step warm-start checkpoints. Fixed development perturbations, not full LIBERO-Plus.**','',
           '| Model | Clean | OOD | Completed |','|---|---:|---:|---:|']
    for mode in statuses:
        groups=[r for r in summaries if r['mode']==mode]
        values=[]
        for suite in ['clean','plus']:
            r=next(r for r in groups if r['suite']==suite)
            values.append('unavailable' if r['successes'] is None else f"{r['successes']}/{r['completed']} ({100*r['success_rate']:.1f}%)")
        lines.append(f"| {mode} | {values[0]} | {values[1]} | {sum(r['completed'] for r in groups)}/40 |")
    lines += ['',f"Valid trials: {summary['valid']}/{summary['planned']}; paired initial states/inputs verified: {summary['initial_pairing_verified']}/{len(pairs)}.",
              'Cases and2000-step checkpoints were locked before any new control result. All trials reset counter,cache and RNG. Later states naturally diverge.',
              'A genuine520-step limit is a policy failure; incomplete/renderer failures are unavailable, never zero-success imputations.',
              'Recorded action differences cover commands generated from the shared first observation. They do not establish better control or equal later physical states.',
              'Small task counts and one seed cannot establish general OOD benefit. Different teachers\' auxiliary losses are not directly rankable.',
              'All clips are actual simulator observations. Human semantic failure annotation remains unavailable.']
    (BASE/'closedloop_report.md').write_text('\n'.join(lines)+'\n')
    gallery=['<!doctype html><meta charset="utf-8"><title>v7 fixed development rollouts</title>',
             '<h1>v7:10 tasks, one seed,2000-step checkpoints</h1><p>All planned cases; no success-only selection. Actual simulator videos.</p>']
    for row in rows:
        gallery.append(f"<h3>{row['mode']} / {row['case_id']} / {row['category']}</h3><p>{row['status']}; success={row['success']}</p>")
        if row['video']:gallery.append(f'<video controls preload="none" width="640" src="{row["video"]}"></video>')
    (BASE/'control_gallery.html').write_text('\n'.join(gallery))
    print(json.dumps(dict(status=summary['status'],valid=summary['valid'],planned=summary['planned'],success=summaries),indent=2))

if __name__=='__main__':main()
