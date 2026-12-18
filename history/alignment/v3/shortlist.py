"""Lock the predeclared offline shortlist only after a real5000-update endpoint."""
from .common import *
import argparse,subprocess,math

MODES=['continued_baseline','frozen_video_baseline','svam_cosmos','svam_structure_control','robustwam_cosmos','agra_cosmos','robustwam_query_control']
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');args=p.parse_args();protocol=json.loads((ROOT/'model_selection_v3.json').read_text());all_selected={}
 for mode in MODES:
  run=BASE/'outputs/pilot'/mode/'seed0';status_path=run/'status.json'
  if not status_path.exists():continue
  status=json.loads(status_path.read_text())
  if status['status']!='completed' or status['updates_completed']<5000:continue
  assert status['resume_test']['passed']
  candidates=[]
  for step in protocol['trained_checkpoint_candidates']:
   value=json.loads((run/f'validation_{step:05d}.json').read_text());assert value['windows']==142 and value['unique_episodes']==71 and math.isfinite(value['mean_action_loss'])
   candidates.append({'step':step,'validation_action_loss':value['mean_action_loss']})
  best=min(candidates,key=lambda r:(r['validation_action_loss'],r['step']))['step'];steps=sorted({best,5000});selection_dir=BASE/'outputs/selection'/mode;selection_dir.mkdir(parents=True,exist_ok=True);shortlist_path=selection_dir/'shortlist.json'
  if shortlist_path.exists():
   old=json.loads(shortlist_path.read_text());assert old['steps']==steps and old['candidates']==candidates
  else:freeze(shortlist_path,{'created_UTC':utc(),'mode':mode,'training_seed':0,'protocol':protocol['identity_sha256'],'candidates':candidates,'steps':steps,'rule':protocol['shortlist_rule'],'checkpoints':{str(s):{'path':str((run/f'step_{s:05d}.pt').relative_to(ROOT)),'sha256':sha(run/f'step_{s:05d}.pt')} for s in steps}})
  evaluations={}
  for path in (BASE/'outputs/evaluation'/mode).glob('*/status.json'):
   d=json.loads(path.read_text())
   if d['status']=='completed' and len(d.get('results',[]))==20 and d.get('checkpoint_step') in steps:
    assert d['checkpoint_sha256']==json.loads(shortlist_path.read_text())['checkpoints'][str(d['checkpoint_step'])]['sha256'];evaluations[d['checkpoint_step']]=(path,d)
  submissions_path=selection_dir/'submissions.json';submissions=json.loads(submissions_path.read_text()) if submissions_path.exists() else {}
  if args.submit:
   for step in steps:
    key='evaluate_'+str(step)
    if step in evaluations or key in submissions:continue
    script='evaluate_svam.sbatch' if mode.startswith('svam_') else 'evaluate.sbatch'
    command=['sbatch','--parsable','--job-name',f'v3-dev-{mode}-{step}',str(BASE/script),'--mode',mode,'--checkpoint',str(run/f'step_{step:05d}.pt'),'--run-label',f'step{step}']
    job=subprocess.check_output(command,text=True).strip();submissions[key]={'job_id':job,'command':command,'status':'submitted_not_completed'};write(submissions_path,submissions);print('SUBMITTED',mode,key,job)
   key='post5000';post=BASE/'outputs/post_training'/mode/'step5000/status.json'
   if key not in submissions and not post.exists():
    command=['sbatch','--parsable','--time=00:15:00','--job-name',f'v3-post-{mode}',str(BASE/'run.sbatch'),'post_training','--mode',mode,'--checkpoint',str(run/'step_05000.pt'),'--run-label','step5000']
    if mode in ['continued_baseline','robustwam_cosmos','agra_cosmos','robustwam_query_control']:command.append('--video')
    job=subprocess.check_output(command,text=True).strip();submissions[key]={'job_id':job,'command':command,'status':'submitted_not_completed'};write(submissions_path,submissions);print('SUBMITTED',mode,key,job)
  if set(evaluations)==set(steps):
   scores=[]
   for step,(path,d) in evaluations.items():
    rs=d['results'];counts={s:sum(bool(r['success']) for r in rs if r['suite_v3']==s) for s in ['clean','plus']};assert all(sum(r['suite_v3']==s for r in rs)==10 for s in counts)
    loss=next(r['validation_action_loss'] for r in candidates if r['step']==step);scores.append({'step':step,**counts,'validation_action_loss':loss,'evaluation':str(path.relative_to(ROOT))})
   chosen=max(scores,key=lambda r:(r['clean'],r['plus'],-r['validation_action_loss']));payload={'mode':mode,'training_seed':0,'selected':chosen,'all_shortlisted_scores':sorted(scores,key=lambda r:r['step']),'protocol':protocol['identity_sha256'],'final_outcomes_used':False}
   selected=selection_dir/'selected.json'
   if selected.exists():assert json.loads(selected.read_text())['selected']==chosen
   else:freeze(selected,payload)
   all_selected[mode]=json.loads(selected.read_text());print('SELECTED',mode,chosen)
  else:print('WAITING_EVALUATION',mode,'shortlist',steps,'completed',sorted(evaluations))
 if set(all_selected)==set(MODES):
  lock=ROOT/'pilot_selection_v3.json'
  if not lock.exists():freeze(lock,{'created_UTC':utc(),'single_seed_complete':True,'methods':all_selected,'selection_protocol':protocol['identity_sha256'],'final_protocol':json.loads((ROOT/'final_protocol_v3.json').read_text())['identity_sha256'],'final_outcomes_used':False,'formal_training_not_implied_by_this_lock':True})
if __name__=='__main__':main()
