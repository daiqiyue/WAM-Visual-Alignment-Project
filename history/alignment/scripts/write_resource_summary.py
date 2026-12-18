"""Exact direct allocations, without inventing splits of shared legacy jobs."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def read(p):return json.loads(p.read_text()) if p.exists() else {}


def write_resources():
    costs={r['job_id']:r for r in read(ROOT/'alignment/evidence/slurm_costs.json').get('jobs',[])}
    jobs=read(ROOT/'alignment/evidence/formal_jobs.json');multi=read(ROOT/'alignment/evidence/multiseed_jobs.json');rows=[]
    seed0={'continued_baseline':['6614620'],'frozen_video_baseline':['6614734'],'svam_cosmos':['6614735'],
           'svam_structure_control':['6614736'],'robustwam_cosmos':['6614039','6614737'],'agra_cosmos':['6614356','6614738']}
    for entry in jobs:
        mode=entry['mode'];seed=entry['seed'];ids={entry['job_id']}
        if entry.get('attempt0_job_id'):ids.add(entry['attempt0_job_id'])
        ids.update(r['job_id'] for r in entry.get('additional_archived_attempts',[]))
        samples=[costs[j] for j in ids if j in costs]
        training_ids=seed0.get(mode,[]) if seed==0 else [r['job_id'] for r in multi if r['mode']==mode and r['seed']==seed]
        rows.append({'method':mode,'training_seed':seed if mode not in ['released','C0_lora_interface'] else '',
                     'direct_training_GPU_hours':sum(costs[j]['allocated_gpu_hours'] for j in training_ids if j in costs),
                     'training_attribution_scope':'excludes shared seed0 optimization and legacy teacher/distillation jobs; those remain in global cost ledger',
                     'formal_GPU_hours_including_all_attempts':sum(r['allocated_gpu_hours'] for r in samples),
                     'previous_attempt_GPU_hours_including_salvaged_valid_trials':sum(r['allocated_gpu_hours'] for r in samples if r['job_id']!=entry['job_id']),
                     'sampled_full_job_GPU_peak_bytes_all_attempts':max((r.get('sampled_full_job_GPU_memory_peak_bytes',0) for r in samples),default=''),
                     'host_RSS_peak_bytes_all_attempts':max((r.get('max_host_RSS_bytes',0) for r in samples),default=''),
                     'final_job_state':costs.get(entry['job_id'],{}).get('state','not_accounted'),
                     'formal_job_ids':','.join(sorted(ids)),'direct_training_job_ids':','.join(training_ids),
                     'online_current_teachers':'DINOv2+DA3' if mode.startswith('svam_') else 'none'})
    if rows:
        with (ROOT/'alignment/resource_usage.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows


if __name__=='__main__':print('Resource rows',len(write_resources()))
