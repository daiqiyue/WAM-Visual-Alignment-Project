"""Same-state image pairs from old development assets and saved executed actions."""
from .common import *
import gc,re,time,traceback
import numpy as np

def main():
 import torch
 verify_v3();assert os.environ.get('SLURM_JOB_ID') and 'login' not in __import__('socket').gethostname()
 os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'alignment/configs/libero_plus');sys.path.insert(0,str(ROOT/'alignment/vendor/LIBERO-plus'))
 from bind_egl_cuda import bind_egl_to_current_cuda
 out=BASE/'outputs/replay_pairs';out.mkdir(parents=True,exist_ok=True);assert not (out/'status.json').exists()
 bind_egl_to_current_cuda(out/'binding')
 from libero.libero.envs import OffScreenRenderEnv
 source=ROOT/'alignment/vendor/LIBERO-plus/libero/libero';plan=json.loads((BASE/'plan.json').read_text());status={'status':'running','job_id':os.environ['SLURM_JOB_ID'],'no_policy_loaded':True,'no_new_control_success_scores':True,'plan':plan['identity_sha256'],'cases':[]};write(out/'status.json',status)
 def capture(spec,actions,start):
  env=None
  try:
   np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
   name=spec.get('name',spec['base_task_name']);env=OffScreenRenderEnv(bddl_file_name=str(source/'bddl_files/libero_10'/(name+'.bddl')),camera_heights=256,camera_widths=256)
   env.seed(7);env.reset();initial=torch.load(source/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init'),weights_only=False,map_location='cpu');obs=env.set_init_state(initial[0])
   for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
   for action in actions[:start]:obs,_,_,_=env.step(action.tolist())
   images=[];states=[];proprio=[];cameras=[]
   from robosuite.utils.transform_utils import quat2axisangle
   for t in range(9):
    if t in [0,2,4,6,8]:
     images.append(np.stack([np.ascontiguousarray(obs[k][::-1,::-1]) for k in ['agentview_image','robot0_eye_in_hand_image']]))
     states.append(env.sim.get_state().flatten().copy());proprio.append(np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]))
     camera=[]
     for c in ['agentview','robot0_eye_in_hand']:
      index=env.sim.model.camera_name2id(c);camera.append(np.concatenate([env.sim.data.cam_xpos[index],env.sim.data.cam_xmat[index],np.array([env.sim.model.cam_fovy[index]])]))
     cameras.append(camera)
    if t<8:obs,_,_,_=env.step(actions[start+t].tolist())
   path=source/'bddl_files/libero_10'/(name.split('_view_')[0]+'.bddl');instruction=re.search(r'\(:language\s+(.*?)\)',path.read_text()).group(1)
   return {'rgb':np.stack(images),'states':np.stack(states),'proprio':np.stack(proprio),'camera_geometry':np.asarray(cameras),'instruction':instruction}
  finally:
   if env is not None:env.close()
   del env;gc.collect()
 try:
  clean_cache={}
  for spec in plan['paired_render_replay']:
   started=time.perf_counter();actions=np.load(ROOT/spec['source_executed_actions']);start=spec['replay_start_step'];assert start+8<=len(actions)
   key=(spec['task_index'],start)
   if key not in clean_cache:clean_cache[key]=capture(spec['clean'],actions,start)
   clean=clean_cache[key];changed=capture(spec['plus'],actions,start)
   same_shape=clean['states'].shape==changed['states'].shape;state_error=float(np.max(np.abs(clean['states']-changed['states']))) if same_shape else None
   camera_error=float(np.max(np.abs(clean['camera_geometry']-changed['camera_geometry'])));proprio_error=float(np.max(np.abs(clean['proprio']-changed['proprio'])))
   valid=same_shape and state_error<=1e-12 and camera_error<=1e-12 and proprio_error<=1e-12 and clean['instruction']==changed['instruction']
   path=out/(spec['pair_id']+'.npz');np.savez_compressed(path,clean_rgb=clean['rgb'],perturbed_rgb=changed['rgb'],clean_states=clean['states'],perturbed_states=changed['states'],camera_geometry=clean['camera_geometry'],perturbed_camera_geometry=changed['camera_geometry'],proprio=clean['proprio'],perturbed_proprio=changed['proprio'],instruction=np.array(clean['instruction']),replayed_actions=actions[start:start+8])
   row={'pair_id':spec['pair_id'],'task_index':spec['task_index'],'category':spec['plus']['category'],'source':'old development; recorded action replay only','replay_start_step':start,'RGB_offsets':[0,2,4,6,8],'state_max_abs_difference':state_error,'proprio_max_abs_difference':proprio_error,'camera_geometry_max_abs_difference':camera_error,'instruction_equal':clean['instruction']==changed['instruction'],'valid_same_state_pair':bool(valid),'npz':str(path.relative_to(ROOT)),'sha256':sha(path),'seconds':time.perf_counter()-started};status['cases'].append(row);write(out/'status.json',status);print(json.dumps(row),flush=True)
  status.update(status='completed',valid_pairs=sum(r['valid_same_state_pair'] for r in status['cases']),completed_UTC=utc());verify_v3()
 except Exception:status.update(status='failed',error=traceback.format_exc());raise
 finally:write(out/'status.json',status)
if __name__=='__main__':main()
