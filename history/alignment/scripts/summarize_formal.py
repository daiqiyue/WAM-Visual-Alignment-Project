"""Completed-only formal subsets and paired uncertainty by base-task cluster."""
import csv
import json
from pathlib import Path
import random
import statistics

ROOT=Path(__file__).resolve().parents[2]
CATEGORIES={'Light Conditions':'light','Background Textures':'background','Sensor Noise':'noise'}


def read(p):return json.loads(p.read_text()) if p.exists() else {}


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)


def summarize():
    protocol=read(ROOT/'alignment/formal_protocol.json')
    if not protocol:return []
    lock=read(ROOT/'alignment/checkpoint_selection.json');rows=[];cases=[];complete={}
    costs={r['job_id']:r for r in read(ROOT/'alignment/evidence/slurm_costs.json').get('jobs',[])}
    specs=[(m,s) for m in protocol['methods'] for s in protocol['training_seeds']]+[(m,0) for m in protocol['references']]
    for mode,seed in specs:
        out=ROOT/'alignment/outputs/evaluation'/mode/f'seed{seed}'/'formal_v2'
        clean=read(out/'clean/status.json');plus=read(out/'plus_formal/status.json')
        selection=next((r for r in lock.get('selected',[]) if r['mode']==mode and r['seed']==seed),{})
        row={'method':mode,'training_seed':seed if mode in protocol['methods'] else '',
             'checkpoint_label':selection.get('label','C0' if mode in protocol['references'] else ''),
             'clean_status':clean.get('status','not_run'),'clean_successes':clean.get('successes','') if clean.get('status')=='completed' else '',
             'clean_completed':clean.get('completed',''),'clean_planned':len(protocol['clean']),
             'plus_status':plus.get('status','not_run'),'plus_successes':plus.get('successes','') if plus.get('status')=='completed' else '',
             'plus_completed':plus.get('completed',''),'plus_planned':30,
             'clean_scope':'10 tasks x inits0/1, fixed policy RNG; not 50/task',
             'plus_scope':'30 disjoint official Long variants, 10 tasks x 3 categories; not full Long',
             'manual_failure_labels':'pending'}
        matched=[r for r in clean.get('results',[]) if r.get('init_state_id')==0]
        row['clean_matched_init0_successes']=sum(int(r['success']) for r in matched) if clean.get('status')=='completed' else ''
        row['clean_matched_init0_completed']=len(matched) if clean.get('status')=='completed' else ''
        for phase,status in [('clean',clean),('plus',plus)]:
            sample=costs.get(str(status.get('job_id')),{} )
            row[phase+'_Slurm_full_job_sampled_GPU_peak_bytes']=sample.get('sampled_full_job_GPU_memory_peak_bytes','')
            row[phase+'_host_RSS_peak_bytes']=sample.get('max_host_RSS_bytes','')
        for category,short in CATEGORIES.items():
            observed=[r for r in plus.get('results',[]) if r.get('category')==category and r.get('status')=='completed']
            row[f'{short}_successes']=sum(int(r['success']) for r in observed) if plus.get('status')=='completed' else ''
            row[f'{short}_completed']=len(observed) if plus.get('status')=='completed' else ''
        for name,status in [('clean',clean),('plus',plus)]:
            latency=status.get('policy_chunk_latency_seconds',{})
            for field in ['mean','median','p95','count','includes_first_prompt_encoding']:
                row[f'{name}_chunk_latency_{field}']=latency.get(field,'')
            row[f'{name}_policy_setup_seconds']=status.get('policy_load_setup_seconds','')
            row[f'{name}_peak_allocated_bytes']=max((r.get('peak_allocated_bytes',r.get('peak_allocated_vram_bytes',0)) for r in status.get('results',[])),default='')
            for result in status.get('results',[]):
                cases.append({'method':mode,'training_seed':row['training_seed'],'suite':name,'base_task_name':result.get('base_task_name',''),
                              'variant_id':result.get('id',''),'init_state_id':result.get('init_state_id',0),'category':result.get('category','clean'),'status':result.get('status',''),
                              'success':result.get('success'),'termination_reason':result.get('termination_reason',''),
                              'steps':result.get('steps',''),'seconds':result.get('seconds',result.get('elapsed_seconds','')),'manual_failure_label':'pending' if result.get('success') is False else ''})
        rows.append(row)
        if clean.get('status')=='completed' and plus.get('status')=='completed':complete[(mode,seed)]=(clean,plus)
    write_csv(ROOT/'alignment/formal_results.csv',rows);write_csv(ROOT/'alignment/formal_by_case.csv',cases)
    lines=['','## Frozen formal subsets','',
           'Protocol: `formal_protocol.json`; immutable validation-only choices: `checkpoint_selection.json`. Clean uses inits0/1 per task (20 episodes). OOD gaps use only matched clean-init0. Plus uses the predeclared disjoint30 Long variants. Pending and incomplete outcomes are not scores.',
           '', '| Method | Seeds completed | Selected checkpoint | Clean | Plus | Light | Background | Noise |',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    def fraction(r,a,b):return f'{r[a]}/{r[b]}' if r[a]!='' else 'pending'
    for mode in protocol['methods']+protocol['references']:
        own=[r for r in rows if r['method']==mode]
        done=[r for r in own if r['clean_status']=='completed' and r['plus_status']=='completed']
        totals={}
        for short in ['clean','plus','light','background','noise']:
            totals[short]=f"{sum(r[short+'_successes'] for r in done)}/{sum(r[short+'_completed'] for r in done)}" if len(done)==len(own) else 'pending'
        choice=own[0]['checkpoint_label']
        lines.append(f"| {mode} | {len(done)}/{len(own)} | {choice} | {totals['clean']} | {totals['plus']} | {totals['light']} | {totals['background']} | {totals['noise']} |")
    stats=[]
    for mode in protocol['methods']:
        own=[r for r in rows if r['method']==mode]
        if len(own)!=3 or any(r['clean_successes']=='' or r['plus_successes']=='' for r in own):continue
        clean=[r['clean_successes']/len(protocol['clean']) for r in own];plus=[r['plus_successes']/30 for r in own]
        matched=[r['clean_matched_init0_successes']/r['clean_matched_init0_completed'] for r in own]
        row={'method':mode,'n_training_seeds':3,'clean_mean':statistics.mean(clean),'clean_sample_sd':statistics.stdev(clean),
                      'plus_mean':statistics.mean(plus),'plus_sample_sd':statistics.stdev(plus),
                      'matched_clean_init0_mean':statistics.mean(matched),'matched_clean_init0_minus_plus_mean':statistics.mean(matched)-statistics.mean(plus)}
        for short in CATEGORIES.values():
            values=[r[short+'_successes']/r[short+'_completed'] for r in own]
            row[short+'_mean']=statistics.mean(values);row[short+'_sample_sd']=statistics.stdev(values)
        stats.append(row)
    comparisons=[]
    for mode,base in [('svam_cosmos','frozen_video_baseline'),('svam_cosmos','svam_structure_control'),('robustwam_cosmos','continued_baseline'),('agra_cosmos','continued_baseline')]:
        if not all((m,s) in complete for m in [mode,base] for s in protocol['training_seeds']):continue
        tasks={r['base_task_name'] for r in complete[(mode,0)][1]['results']}
        clusters=[]
        for task in sorted(tasks):
            diffs=[]
            for seed in protocol['training_seeds']:
                own={r['id']:r for r in complete[(mode,seed)][1]['results'] if r['base_task_name']==task}
                other={r['id']:r for r in complete[(base,seed)][1]['results'] if r['base_task_name']==task}
                assert own.keys()==other.keys() and len(own)==3
                diffs.extend(int(own[k]['success'])-int(other[k]['success']) for k in own)
            clusters.append(statistics.mean(diffs))
        rng=random.Random(911);draws=sorted(statistics.mean(rng.choices(clusters,k=len(clusters))) for _ in range(10000))
        comparisons.append({'method':mode,'baseline':base,'plus_difference':statistics.mean(clusters),
                            'paired_task_cluster_bootstrap_95_percentile':[draws[249],draws[9749]],'task_clusters':len(tasks),'bootstrap_seed':911,
                            'scope':'conditional on these 3 training seeds, selected variants and one rollout/case; not full benchmark or repeated-rollout uncertainty'})
    write_csv(ROOT/'alignment/formal_seed_statistics.csv',stats)
    (ROOT/'alignment/formal_uncertainty.json').write_text(json.dumps({'seed_statistics':stats,'paired_comparisons':comparisons,'no_unrun_scores_imputed':True},indent=2)+'\n')
    if stats:
        lines+=['','Training-seed mean ± sample SD (percentage points, n=3; not a confidence interval):','',
                '| Method | Clean % | Plus % | Matched clean0 minus Plus, pp |','|---|---:|---:|---:|']
        for r in stats:lines.append(f"| {r['method']} | {100*r['clean_mean']:.1f} ± {100*r['clean_sample_sd']:.1f} | {100*r['plus_mean']:.1f} ± {100*r['plus_sample_sd']:.1f} | {100*r['matched_clean_init0_minus_plus_mean']:.1f} |")
        lines+=['','Seed/category details are in `formal_seed_statistics.csv`. Paired task-cluster bootstrap differences are in `formal_uncertainty.json`, conditional on these seeds and selected variants. These do not measure repeated-rollout variance.']
    lines+=['','Per-case outcomes and automatic termination reasons are in `formal_by_case.csv`. Human semantic failure labels remain pending until reviewed; simulator timeouts count as failures. Inference latency reports distinguish warm clean prompt caches from Plus timings that include first instruction encodings.']
    return lines


if __name__=='__main__':print('\n'.join(summarize()))
