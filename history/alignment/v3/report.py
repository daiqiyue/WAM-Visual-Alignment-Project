from .common import *
import csv,re,subprocess

def csv_write(path,rows,columns=None):
 with path.open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=columns or list(dict.fromkeys(k for r in rows for k in r)));writer.writeheader();writer.writerows(rows)
def main():
 modes=['continued_baseline','frozen_video_baseline','svam_cosmos','svam_structure_control','robustwam_cosmos','agra_cosmos','robustwam_query_control']
 rows=[];curves=[];development=[]
 for status_path in sorted((BASE/'outputs/evaluation').glob('*/*/status.json')):
  value=json.loads(status_path.read_text());outcomes=value.get('results',[])
  for suite in ['clean','plus']:
   cases=[r for r in outcomes if r.get('suite_v3')==suite]
   categories=sorted({r.get('category','clean') for r in cases})
   for category in ['all']+categories:
    selected=[r for r in cases if category=='all' or r.get('category','clean')==category]
    valid=[r for r in selected if r.get('status')=='completed']
    development.append({'mode':value['mode'],'run_label':status_path.parent.name,'checkpoint_step':value.get('checkpoint_step',''),'evaluation_status':value['status'],'suite':suite,'category':category,'completed_episodes':len(valid),'successes':sum(bool(r['success']) for r in valid),'success_rate':sum(bool(r['success']) for r in valid)/len(valid) if valid else '', 'failures_timeout':sum(str(r.get('termination_reason','')).endswith('_step_limit') for r in valid),'infrastructure_errors':len(selected)-len(valid),'role':'exposed development subset, not final benchmark','median_neural_chunk_seconds':value.get('neural_chunk_latency_seconds',{}).get('median','')})
 for mode in modes:
  out=BASE/'outputs/pilot'/mode/'seed0';status=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
  correctness=list((BASE/'outputs/correctness'/mode).glob('*/status.json'));checks=[json.loads(x.read_text()) for x in correctness]
  row={'mode':mode,'seed':0,'training_status':status.get('status','not_run'),'updates':status.get('updates_completed',''),'actual_episodes':status.get('actual_unique_training_episodes',''),'actual_windows':status.get('actual_unique_windows',''),'correctness_status':';'.join(f"{x.parent.name}:{d['status']}" for x,d in zip(correctness,checks)) or 'not_run','development_clean_successes':'','development_Plus_successes':'','final_clean_successes':'','final_Plus_successes':''}
  if row['training_status']=='completed' and status.get('updates_completed',0)<5000:row['training_status']='stage_completed_total5000_not_finished'
  history=out/'updates.jsonl'
  if history.exists():
   with history.open('rb') as stream:
    stream.seek(max(0,history.stat().st_size-32768));last=stream.read().decode().splitlines()[-1]
   try:row['updates']=max(int(row['updates'] or 0),json.loads(last)['step'])
   except (ValueError,KeyError):pass
  selected=BASE/'outputs/selection'/mode/'selected.json'
  if selected.exists():
   chosen=json.loads(selected.read_text())['selected'];row.update(selected_checkpoint_step=chosen['step'],development_clean_successes=chosen['clean'],development_Plus_successes=chosen['plus'],development_clean_episodes=10,development_Plus_episodes=10)
  coverage=out/'coverage.json'
  if coverage.exists():
   cov=json.loads(coverage.read_text());row.update(actual_episodes=cov['unique_episodes'],actual_windows=cov['unique_windows'])
  for file in sorted(out.glob('validation_*.json')):
   if re.match(r'validation_\d+.json',file.name):
    value=json.loads(file.read_text());curves.append({'mode':mode,'seed':0,'step':int(file.stem.split('_')[-1]),'validation_action_loss':value['mean_action_loss'],'validation_windows':value['windows'],'validation_episodes':value['unique_episodes']})
  rows.append(row)
 csv_write(ROOT/'results_v3.csv',rows)
 csv_write(ROOT/'training_curves_v3.csv',curves,['mode','seed','step','validation_action_loss','validation_windows','validation_episodes'])
 csv_write(ROOT/'development_results_v3.csv',development,['mode','run_label','checkpoint_step','evaluation_status','suite','category','completed_episodes','successes','success_rate','failures_timeout','infrastructure_errors','role','median_neural_chunk_seconds'])
 ids={p.stem.split('-')[-1] for p in (BASE/'evidence').glob('job-*.log')}
 registry=BASE/'evidence/jobs.json'
 if registry.exists():ids.update(str(r['job_id']) for r in json.loads(registry.read_text()))
 staged=BASE/'evidence/staged_jobs.jsonl'
 if staged.exists():
  for line in staged.read_text().splitlines():
   try:ids.add(str(json.loads(line)['job_id']))
   except (ValueError,KeyError):pass
 for submissions in (BASE/'outputs/selection').glob('*/submissions.json'):
  ids.update(str(r['job_id']) for r in json.loads(submissions.read_text()).values())
 formal=BASE/'evidence/formal_submissions.json'
 if formal.exists():ids.update(str(r['job_id']) for r in json.loads(formal.read_text()).values())
 final_registry=BASE/'evidence/formal_evaluation_submissions.json'
 if final_registry.exists():ids.update(str(r['job_id']) for r in json.loads(final_registry.read_text()).values())
 staged_formal=BASE/'evidence/formal_staged_jobs.jsonl'
 if staged_formal.exists():
  for line in staged_formal.read_text().splitlines():ids.add(str(json.loads(line)['job_id']))
 pipeline_jobs=BASE/'evidence/pipeline_jobs.jsonl'
 if pipeline_jobs.exists():
  for line in pipeline_jobs.read_text().splitlines():ids.add(str(json.loads(line)['job_id']))
 ids=sorted(ids)
 resources=[]
 if ids:
  command=['sacct','-j',','.join(ids),'-n','-P','--format=JobIDRaw,JobName,State,ElapsedRaw,AllocTRES,MaxRSS,TRESUsageInMax']
  raw=subprocess.check_output(command,text=True);(BASE/'evidence/slurm_accounting.txt').write_text(raw)
  for line in raw.splitlines():
   parts=line.split('|')
   if len(parts)<7 or '.' in parts[0]:continue
   job,name,state,elapsed,tres,rss,usage=parts[:7]
   count=next((int(x.split('=')[1]) for x in tres.split(',') if x.startswith('gres/gpu=')),0)
   phase='formal_evaluation' if name.startswith('v3-formal-eval') else ('formal_training' if name.startswith('v3-formal-') else 'pilot_audit_development')
   resources.append({'job_id':job,'name':name,'state':state,'elapsed_seconds':int(elapsed),'GPU_count':count,'allocated_GPU_hours':count*int(elapsed)/3600,'phase':phase,'scope':'includes setup, failures, diagnostics; pending jobs zero allocation'})
 csv_write(ROOT/'resource_usage_v3.csv',resources,['job_id','name','state','elapsed_seconds','GPU_count','allocated_GPU_hours','phase','scope'])
 write(BASE/'evidence/progress.json',{'updated_UTC':utc(),'methods':rows,'recorded_GPU_hours':sum(r['allocated_GPU_hours'] for r in resources),'final_results_not_imputed':True})
 print('Updated actual-only v3 tables; total GPUh',sum(r['allocated_GPU_hours'] for r in resources))
if __name__=='__main__':main()
