"""Initialize/render every frozen Plus case; no policy or success scoring."""
from .common import *
import gc,time,traceback
import numpy as np

def main():
 import torch
 assert os.environ.get('SLURM_JOB_ID') and 'login' not in __import__('socket').gethostname()
 os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'alignment/configs/libero_plus')
 os.environ['MUJOCO_GL']='egl';os.environ['PYOPENGL_PLATFORM']='egl'
 sys.path.insert(0,str(ROOT/'alignment/vendor/LIBERO-plus'))
 from bind_egl_cuda import bind_egl_to_current_cuda
 out=BASE/'outputs/final_asset_preflight'/os.environ['SLURM_JOB_ID'];out.mkdir(parents=True,exist_ok=True)
 bind_egl_to_current_cuda(out/'binding')
 from libero.libero.envs import OffScreenRenderEnv
 source=ROOT/'alignment/vendor/LIBERO-plus/libero/libero';protocol=json.loads((ROOT/'final_protocol_v3.json').read_text())
 manifest=json.loads((BASE/'evidence/final_asset_manifest.json').read_text());assert manifest['status']=='completed' and manifest['protocol']==protocol['identity_sha256']
 status={'status':'running','job_id':os.environ['SLURM_JOB_ID'],'protocol':protocol['identity_sha256'],'asset_manifest_sha256':hashlib.sha256((BASE/'evidence/final_asset_manifest.json').read_bytes()).hexdigest(),'no_policy_loaded':True,'no_control_outcomes_or_success_scores':True,'cases':[]};write(out/'status.json',status)
 try:
  for i,spec in enumerate(protocol['plus']):
   env=None;start=time.perf_counter()
   try:
    np.random.seed(spec['policy_seed']);torch.manual_seed(spec['policy_seed']);torch.cuda.manual_seed_all(spec['policy_seed'])
    env=OffScreenRenderEnv(bddl_file_name=str(source/'bddl_files/libero_10'/(spec['name']+'.bddl')),camera_heights=256,camera_widths=256)
    env.seed(spec['policy_seed']);env.reset()
    initial=torch.load(source/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init'),map_location='cpu',weights_only=False)
    obs=env.set_init_state(initial[spec['init_state_id']])
    for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    images=[obs[key] for key in ('agentview_image','robot0_eye_in_hand_image')];assert all(x.shape==(256,256,3) and np.isfinite(x).all() for x in images)
    state=env.sim.get_state().flatten();assert np.isfinite(state).all()
    row={'index':i,'id':spec['id'],'name':spec['name'],'status':'initialized_and_rendered','RGB_sha256':[hashlib.sha256(x.tobytes()).hexdigest() for x in images],'initial_sim_state_sha256':hashlib.sha256(state.tobytes()).hexdigest(),'seconds':time.perf_counter()-start}
    status['cases'].append(row);write(out/'status.json',status);print(json.dumps({'case':i,'id':spec['id'],'asset_preflight':'passed'}),flush=True)
   finally:
    if env is not None:env.close()
    del env;gc.collect()
  status.update(status='completed',cases_completed=len(status['cases']),completed_UTC=utc());assert len(status['cases'])==89
 except Exception:status.update(status='infrastructure_error',error=traceback.format_exc());raise
 finally:
  write(out/'status.json',status);write(BASE/'evidence/final_asset_preflight_latest.json',{'status':status['status'],'job_id':status['job_id'],'status_path':str((out/'status.json').relative_to(ROOT)),'cases_completed':len(status['cases']),'error':status.get('error'),'no_policy_success_scores_created':True})
if __name__=='__main__':main()
