"""Collect only this experiment's recorded Slurm IDs, including failed attempts."""
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[2]


def memory_bytes(value):
    match=re.fullmatch(r'([0-9.]+)([KMGTPE]?)(?:i?B)?',value)
    if not match:return None
    return int(float(match.group(1))*1024**('KMGTPE'.index(match.group(2))+1 if match.group(2) else 0))


def main():
    path=ROOT/'alignment/evidence/slurm_costs.json'
    old=json.loads(path.read_text()) if path.exists() else {}
    ids={str(r['job_id']) for r in old.get('jobs',[])}
    for file in (ROOT/'alignment/evidence').glob('*.log'):
        match=re.search(r'-(\d{7})\.log$',file.name)
        if match:ids.add(match.group(1))
    for folder in [ROOT/'alignment/outputs',ROOT/'phase1/outputs']:
        for p in folder.rglob('status.json'):
            try:value=json.loads(p.read_text())
            except (ValueError,OSError):continue
            job=value.get('job_id',value.get('slurm_job_id'))
            if job and str(job).isdigit():ids.add(str(job))
    for name in ['multiseed_jobs.json','formal_jobs.json']:
        p=ROOT/'alignment/evidence'/name
        if p.exists():ids.update(str(r['job_id']) for r in json.loads(p.read_text()))
    command=['sacct','-j',','.join(sorted(ids)), '--allocations','-n','-P','--format=JobIDRaw,JobName%40,State%40,ElapsedRaw,AllocTRES%200']
    result=subprocess.run(command,text=True,capture_output=True,check=True)
    (ROOT/'alignment/evidence/slurm_costs_raw.txt').write_text(result.stdout)
    rows=[]
    for line in result.stdout.splitlines():
        if not line.strip():continue
        job,name,state,elapsed,tres,*_=line.split('|')
        match=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',tres)
        count=int(match.group(1)) if match else 0
        rows.append({'job_id':job,'name':name,'state':state,'elapsed_seconds':int(elapsed),'gpu_count':count,'allocated_gpu_hours':int(elapsed)*count/3600})
    samples=subprocess.run(['sacct','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State%40,MaxRSS,TRESUsageInMax%600'],capture_output=True,text=True,check=True)
    (ROOT/'alignment/evidence/slurm_full_job_resource_samples.txt').write_text(samples.stdout)
    by_id={r['job_id']:r for r in rows}
    for line in samples.stdout.splitlines():
        if not line.strip():continue
        job,state,rss,tres,*_=line.split('|');parent=job.split('.')[0]
        if parent not in by_id:continue
        row=by_id[parent]
        for key,value in [('sampled_full_job_GPU_memory_peak_bytes',next((x.split('=',1)[1] for x in tres.split(',') if x.startswith('gres/gpumem=')),'')),('max_host_RSS_bytes',rss)]:
            number=memory_bytes(value)
            if number is not None:row[key]=max(number,row.get(key,0))
        gpuutil=next((x.split('=',1)[1] for x in tres.split(',') if x.startswith('gres/gpuutil=')),'')
        if gpuutil.isdigit():row['sampled_GPU_utilization_peak_percent']=max(int(gpuutil),row.get('sampled_GPU_utilization_peak_percent',0))
    value={'collected_UTC':datetime.now(timezone.utc).isoformat(),'jobs':rows,
           'allocated_gpu_hours_including_failed_and_current_elapsed':sum(r['allocated_gpu_hours'] for r in rows),
           'initial_soft_limit_gpu_hours':8,'additional_bounded_comparison_soft_gpu_hours':14,
           'incomplete_jobs_are_not_training_results':True,'pending_jobs_allocate_zero_GPU_hours':True,
           'scope':'only recorded project jobs; unrelated binding jobs excluded; wall allocation includes setup, failures, teachers and evaluation'}
    value['GPU_memory_scope']='Slurm full-job samples, including model setup; separate from logged PyTorch action-update allocator peaks; not a continuous high-frequency peak measurement'
    path.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:v for k,v in value.items() if k!='jobs'},indent=2))


if __name__=='__main__':main()
