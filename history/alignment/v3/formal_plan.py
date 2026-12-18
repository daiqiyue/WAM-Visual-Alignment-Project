"""Lock all methods, including negative pilots, before independent formal training."""
from .common import *
import argparse,subprocess,csv
from .shortlist import MODES

REUSE_H100=['continued_baseline','robustwam_cosmos','agra_cosmos','robustwam_query_control']
def main():
 p=argparse.ArgumentParser();p.add_argument('--submit',action='store_true');args=p.parse_args()
 selection=ROOT/'pilot_selection_v3.json';assert selection.exists(),'Complete every single-seed shortlist first'
 chosen=json.loads(selection.read_text());assert chosen['single_seed_complete'] and set(chosen['methods'])==set(MODES)
 for mode in MODES:
  train=json.loads((BASE/'outputs/pilot'/mode/'seed0/status.json').read_text());assert train['status']=='completed' and train['updates_completed']==5000 and train['resume_test']['passed']
  assert json.loads((BASE/'outputs/post_training'/mode/'step5000/status.json').read_text())['status']=='completed'
  assert json.loads((BASE/'outputs/component_gradients'/mode/'gradients.json').read_text())['passed']
 semantics=json.loads((BASE/'outputs/robust_deployed_semantics/result.json').read_text());assert semantics['windows']==142
 calibration=json.loads((BASE/'outputs/query_LR_calibration/result.json').read_text())
 assert json.loads((BASE/'outputs/query_LR_calibration/status.json').read_text())['status']=='completed'
 assert json.loads((BASE/'evidence/formal_clone_equivalence.json').read_text())['formal_training_body_exact_except_output_namespace_config_gate_and_extra_snapshot']
 source_names=['common.py','runtime.py','data.py','methods.py','teachers.py','checkpoint.py','engine.py','train.py','svam_factory.py','svam_entry.py','formal_train.py','formal_svam_train.py','formal_distill.py','formal_train.sbatch','formal_plan.py']
 sources={name:hashlib.sha256((BASE/name).read_bytes()).hexdigest() for name in source_names}
 fixed_steps={mode:chosen['methods'][mode]['selected']['step'] for mode in MODES}
 lock=ROOT/'formal_config_v3.json'
 if lock.exists():
  old=json.loads(lock.read_text());assert old['source_sha256']==sources and old['fixed_checkpoint_steps']==fixed_steps
 else:freeze(lock,{'created_UTC':utc(),'pilot_selection':chosen['identity_sha256'],'C0':json.loads((ROOT/'alignment/configs/C0.json').read_text())['identity_sha256'],'data':json.loads((ROOT/'dataset_split_v3.json').read_text())['identity_sha256'],'final_protocol':json.loads((ROOT/'final_protocol_v3.json').read_text())['identity_sha256'],'methods':MODES,'training_seeds':[0,1,2],'action_updates_each':5000,'fixed_checkpoint_steps':fixed_steps,'checkpoint_rule':'stage chosen in seed0 exposed development, now fixed across all formal seeds; all train to5000 and retain all stages','optimizer':'unchanged AdamW1e-5,rank8 Q/V action/video LoRA, original per-method freezing','alignment_weight':.1,'video_FM_weight':1.,'S_VAM_distillation':{'updates':8000,'initialization_seed':'100+training_seed, matched to untrained decoder control','targets':'same fixed300 C0 self-generated train cases;30 episode-disjoint validation clips','selection':'lowest held-out semantic+geometry future MSE through8000; no simulator outcomes'},'training_GPU':'H100 only for formal cohort','reuse_seed0_H100_pilots':REUSE_H100,'rerun_seed0_on_H100':['frozen_video_baseline','svam_cosmos','svam_structure_control'],'hardware_reason':'these pilot paths used H200 or mixed GPUs; rerun to standardize formal training hardware','source_sha256':sources,'all_negative_pilots_retained':True,'positive_development_gain_not_required_for_inclusion':True,'teacher_limitations':semantics['aggregate'],'LR_calibration':calibration,'LR_decision':'higher new-module LR improves four-window noisy-action fit but worsens heldout/deployed teacher prediction; retain original1e-5, do not infer OOD gains from overfit','final_results_used':False,'formal_evaluation_cases':149,'clean_new_initializations':50,'clean_exposed_paired_references':10,'Plus_unused_variants':89})
 # Existing all-H100 seed0 work remains at its original path, with no copied training.
 reused={mode:{'role':'reuse actual completed all-H100 seed0 training','checkpoint':str((BASE/'outputs/pilot'/mode/'seed0'/f'step_{fixed_steps[mode]:05d}.pt').relative_to(ROOT)),'selected_step':fixed_steps[mode]} for mode in REUSE_H100}
 write(BASE/'evidence/formal_seed0_reuse.json',reused)
 manifest_path=BASE/'evidence/formal_submissions.json';manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
 if args.submit:
  def submit(key,command):
   if key in manifest:return manifest[key]['job_id']
   job=subprocess.check_output(command,text=True).strip();manifest[key]={'job_id':job,'command':command,'status':'submitted_not_completed'};write(manifest_path,manifest);print('SUBMITTED',key,job);return job
  dec_jobs={}
  for seed in [1,2]:
   dec_jobs[seed]=submit(f'decoder_seed{seed}',['sbatch','--parsable','--gres=gpu:h100:1','--time=00:15:00','--job-name',f'v3-formal-decoder-s{seed}',str(BASE/'light.sbatch'),'formal_distill','--seed',str(seed),'--updates','8000'])
  for seed in [0,1,2]:
   for mode in MODES:
    if seed==0 and mode in REUSE_H100:continue
    command=['sbatch','--parsable','--job-name',f'v3-formal-{mode}-s{seed}']
    if mode=='svam_cosmos' and seed in dec_jobs:command+=['--dependency','afterok:'+dec_jobs[seed]]
    command += [str(BASE/'formal_train.sbatch'),mode,str(seed),'1000']
    submit(f'{mode}_seed{seed}',command)
 print('Formal configuration locked; submissions are not completed training. Final outcomes remain unread.')
if __name__=='__main__':main()
