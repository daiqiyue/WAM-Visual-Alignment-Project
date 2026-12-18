"""Preserve valid trials and retry diagnosed renderer exits on other H100 nodes."""
from .common import *
from .pipeline import states,submit_next,refresh
import shutil,subprocess

def main():
 registry=BASE/'evidence/formal_evaluation_submissions.json';jobs=json.loads(registry.read_text());failed={};complete=0
 for name in ['formal_config_v3.json','formal_evaluator_lock_v3.json']:
  for source,sha in json.loads((ROOT/name).read_text())['source_sha256'].items():assert hashlib.sha256((BASE/source).read_bytes()).hexdigest()==sha
 for key,row in jobs.items():
  label,seed=key.rsplit('_seed',1);folder=BASE/'outputs/formal_evaluation'/label/f'seed{seed}/attempt0';status=json.loads((folder/'status.json').read_text())
  if status['status']=='completed' and len(status['results'])==149:complete+=1;continue
  if row.get('renderer_recovery_history'):continue
  assert status['status']=='infrastructure_error' and len(status['results'])==61
  assert 'EOFError' in status['error'] and 'BrokenPipeError' in status['error']
  binding=json.loads((folder/'plus/binding/EGL_CUDA_binding.json').read_text());assert binding['SLURM_JOB_GPUS']=='4'
  failed[key]=(row,folder,status,binding)
 assert complete==18 and len(failed)==4,(complete,list(failed))
 observed=states([row['job_id'] for row,_,_,_ in failed.values()]);new=[];evidence=[]
 for key,(row,folder,status,binding) in failed.items():
  assert observed[row['job_id']]=='FAILED'
  log=(BASE/f'evidence/job-{row["job_id"]}.log').read_text();assert 'compute-node' in log
  archive=folder/f'status_before_renderer_recovery_job{row["job_id"]}.json';assert not archive.exists();shutil.copy2(folder/'status.json',archive)
  command=row['command'].copy();script_i=command.index(str(BASE/'formal_evaluate.sbatch'))
  # Resource-only override: keep the locked batch/evaluator/policy files intact.
  exclusions='compute-node,compute-node,compute-node,compute-node,compute-node,compute-node,compute-node'
  command.insert(script_i,'--exclude='+exclusions);assert '--resume' in command
  job=subprocess.check_output(command,text=True).strip();detail={'previous_job_id':row['job_id'],'completed_trials_preserved':61,'previous_node':'compute-node','previous_SLURM_JOB_GPUS':'4','observed_error':'renderer pipe EOF followed by cleanup BrokenPipe','root_cause':'unknown; all4 exits correlated with the same node and physical GPU; no Slurm OOM signal','resource_only_change':'exclude this node; still H100 and same locked code/checkpoint/protocol','resubmitted_UTC':utc()}
  jobs[key]={**row,'job_id':job,'command':command,'renderer_recovery_history':[detail],'status':'renderer_recovery_resume_submitted_not_completed'};write(registry,jobs);new.append(job);evidence.append({'model':key,'new_job_id':job,**detail});print('RESUME',key,job,flush=True)
 next_cpu=submit_next('evaluation',new)
 attention=BASE/'evidence/pipeline_attention.json'
 if attention.exists():attention.rename(BASE/'evidence/pipeline_attention_before_renderer_recovery.json')
 write(BASE/'evidence/renderer_recovery.json',{'created_UTC':utc(),'models_complete':18,'complete_episodes_preserved':2926,'clean_complete':1320,'Plus_complete':1606,'remaining_episodes':352,'jobs':evidence,'completion_CPU_job':next_cpu,'no_final_configuration_or_case_changes':True})
 refresh('four_renderer_failures_resumed_on_other_H100_nodes')
if __name__=='__main__':main()
