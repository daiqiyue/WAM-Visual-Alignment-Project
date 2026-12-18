"""Resume the unchanged final evaluator after verified official asset completion."""
from .common import *
from .pipeline import submit_next,refresh,states
import shutil,subprocess

def main():
 proof=json.loads((BASE/'evidence/final_asset_preflight_latest.json').read_text());assert proof['status']=='completed' and proof['cases_completed']==89,'All89 scenes must initialize/render before resubmission'
 preflight=json.loads((ROOT/proof['status_path']).read_text());assert preflight['no_policy_loaded'] and preflight['no_control_outcomes_or_success_scores']
 assets=BASE/'evidence/final_asset_manifest.json';asset_sha=hashlib.sha256(assets.read_bytes()).hexdigest();assert asset_sha==preflight['asset_manifest_sha256']
 integrity=json.loads((BASE/'evidence/formal_clean_integrity.json').read_text());assert integrity['status']=='passed' and integrity['complete_clean_episodes']==1320
 for name in ['formal_config_v3.json','formal_evaluator_lock_v3.json']:
  for source,sha in json.loads((ROOT/name).read_text())['source_sha256'].items():assert hashlib.sha256((BASE/source).read_bytes()).hexdigest()==sha
 registry=BASE/'evidence/formal_evaluation_submissions.json';jobs=json.loads(registry.read_text());assert len(jobs)==22
 observed=states([r['job_id'] for r in jobs.values()])
 for key,row in jobs.items():
  history=row.get('asset_repair_history',[])
  if history and history[-1]['asset_manifest_sha256']==asset_sha:continue
  assert observed[row['job_id']]=='FAILED',(key,observed[row['job_id']])
  label,seed=key.rsplit('_seed',1);folder=BASE/'outputs/formal_evaluation'/label/f'seed{seed}/attempt0';status=json.loads((folder/'status.json').read_text())
  assert len(status['results'])==60 and all(r['suite_v3']=='clean' and r['status']=='completed' for r in status['results'])
  assert 'FileNotFoundError' in status['error'] and 'assets/scenes/lights/liv_light_sync_modified_232.xml' in status['error']
  archive=folder/f'status_before_asset_repair_job{row["job_id"]}.json'
  if not archive.exists():shutil.copy2(folder/'status.json',archive)
  command=row['command'].copy()
  if '--resume' not in command:command.append('--resume')
  job=subprocess.check_output(command,text=True).strip()
  history.append({'previous_job_id':row['job_id'],'previous_state':'FAILED','reason':'missing official v3 final scene assets; all89 preflight now passed','completed_clean_trials_preserved':60,'asset_manifest_sha256':asset_sha,'preflight_job_id':proof['job_id'],'resubmitted_UTC':utc()})
  jobs[key]={**row,'job_id':job,'command':command,'status':'asset_repair_resume_submitted_not_completed','asset_repair_history':history};write(registry,jobs);print('RESUME',key,job,flush=True)
 submit_next('evaluation',[r['job_id'] for r in jobs.values()])
 attention=BASE/'evidence/pipeline_attention.json'
 if attention.exists():attention.rename(BASE/'evidence/pipeline_attention_before_asset_repair.json')
 write(BASE/'evidence/asset_repair_resolution.json',{'resolved_UTC':utc(),'official_resources_completed':True,'unique_scenes':62,'all89_cases_initialized_rendered':True,'preflight_job_id':proof['job_id'],'complete_clean_trials_preserved':1320,'same_checkpoints_source_protocol':True,'resumed_jobs':{k:r['job_id'] for k,r in jobs.items()},'final_results_still_incomplete':True})
 refresh('official_assets_repaired_final_evaluation_resumed')
if __name__=='__main__':main()
