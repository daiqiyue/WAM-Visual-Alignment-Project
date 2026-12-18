"""Post-hoc descriptive decomposition of ALL fixed20 windows; no new measure."""
import csv
import json
import math
import os
from datetime import datetime,timezone
from pathlib import Path
from .common import HERE,BASE,read,sha,gate


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES','')
    gate();dest=HERE/'evidence/clean_regression02000';dest.mkdir(exist_ok=False)
    records={};hashes={}
    for mode in ('native_official_aug','native_official_memory'):
        for step in (1000,2000):
            path=BASE/'outputs/full_native5000_attempt0'/mode/'seed0'/f'validation_{step:05d}.json'
            value=read(path);assert value['windows']==20 and value['episodes']==10
            assert math.isclose(sum(r['action_loss'] for r in value['samples'])/20,value['mean_action_loss'],rel_tol=1e-12,abs_tol=1e-12)
            records[mode,step]={r['sample']:r for r in value['samples']};hashes[str(path)]=sha(path)
    keys=list(records['native_official_aug',1000]);assert all(set(v)==set(keys) for v in records.values())
    windows=[]
    for sample in keys:
        old_a,new_a=records['native_official_aug',1000][sample],records['native_official_aug',2000][sample]
        old_m,new_m=records['native_official_memory',1000][sample],records['native_official_memory',2000][sample]
        assert len({r['task_index'] for r in (old_a,new_a,old_m,new_m)})==1
        windows.append(dict(sample=sample,dataset_task_index=old_a['task_index'],
            aug_clean1000=old_a['action_loss'],aug_clean2000=new_a['action_loss'],
            memory_clean1000=old_m['action_loss'],memory_clean2000=new_m['action_loss'],
            aug_clean_change=new_a['action_loss']-old_a['action_loss'],
            memory_clean_change=new_m['action_loss']-old_m['action_loss'],
            memory_minus_aug2000_clean=new_m['action_loss']-new_a['action_loss'],
            memory_minus_aug2000_background=new_m['background_action_loss']-new_a['background_action_loss'],
            memory_minus_aug2000_optical=new_m['official_optical_action_loss']-new_a['official_optical_action_loss']))
    tasks=[];fields=[k for k in windows[0] if k not in ('sample','dataset_task_index')]
    for task in range(10):
        part=[r for r in windows if r['dataset_task_index']==task];assert len(part)==2
        tasks.append(dict(dataset_task_index=task,windows=2,**{field:sum(r[field] for r in part)/2 for field in fields}))
    for name,values in [('all20_windows.csv',windows),('all10_dataset_tasks.csv',tasks)]:
        with (dest/name).open('x') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    summaries=[]
    for label,field in [('full_aug','aug_clean_change'),('full_memory','memory_clean_change')]:
        total_positive=sum(max(t[field],0) for t in tasks)
        ordered=sorted(tasks,key=lambda r:r[field],reverse=True)
        summaries.append(dict(setting=label,mean_clean_change=sum(r[field] for r in windows)/20,
            windows_increased=sum(r[field]>0 for r in windows),windows_total=20,
            dataset_tasks_increased=sum(t[field]>0 for t in tasks),dataset_tasks_total=10,
            largest_positive_task=ordered[0]['dataset_task_index'],
            largest_share_of_positive_task_change=max(ordered[0][field],0)/total_positive if total_positive else None))
    result=dict(state='completed_CPU_existing_metrics_descriptive_decomposition',checked_UTC=datetime.now(timezone.utc).isoformat(),
        summaries=summaries,source_files_sha256=hashes,source_code_sha256=sha(Path(__file__)),
        windows=20,episodes=10,all_tasks_included=True,outcome_or_case_selection=False,new_measurements=0,
        new_training_updates=0,new_GPU_jobs=0,new_rollouts=0,success_rate=None,goal_achieved=False,
        limits='Post-hoc description of fixed20 validation windows, one episode/two correlated windows per dataset task. Dataset indices are not automatically policy benchmark case indices. No control failure or universal overfitting claim; no checkpoint/case selection.')
    with (dest/'summary.json').open('x') as f:json.dump(result,f,indent=2)
    print({k:v for k,v in result.items() if k!='source_files_sha256'},flush=True)


if __name__=='__main__':main()
