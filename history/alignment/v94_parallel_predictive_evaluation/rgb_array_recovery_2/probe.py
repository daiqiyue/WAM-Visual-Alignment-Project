"""Unscored, original-seed resets on allocated devices; collect renderer state."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import numpy as np
import torch
from v33.common import ROOT, SHARED, write, now, sha

BASE=Path(__file__).resolve().parent
ASSETS=SHARED/'assets/cosmos_visual_alignment/v94_parallel_predictive_evaluation/rgb_array_recovery_2'


def ah(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def devices():
    driver=ctypes.CDLL('libcuda.so.1');assert driver.cuInit(0)==0;rows=[]
    for ordinal in range(torch.cuda.device_count()):
        dev=ctypes.c_int();assert driver.cuDeviceGet(ctypes.byref(dev),ordinal)==0
        raw=(ctypes.c_ubyte*16)()
        fn=getattr(driver,'cuDeviceGetUuid_v2',driver.cuDeviceGetUuid)
        assert fn(ctypes.byref(raw),dev)==0
        pci=ctypes.create_string_buffer(64);assert driver.cuDeviceGetPCIBusId(pci,64,dev)==0
        rows.append(dict(ordinal=ordinal,uuid='GPU-'+str(uuid.UUID(bytes=bytes(raw))),PCI=pci.value.decode()))
    return rows


def fingerprints(owner,fields):
    result={}
    for name in fields:
        if hasattr(owner,name):
            value=np.asarray(getattr(owner,name))
            result[name]=dict(shape=list(value.shape),dtype=str(value.dtype),sha256=ah(value))
    return result


def child(label):
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count()==1
    torch.set_num_threads(8)
    out=BASE/('GPU_'+os.environ['SLURM_JOB_ID'])/label;out.mkdir(parents=True,exist_ok=False)
    assets=ASSETS/('GPU_'+os.environ['SLURM_JOB_ID'])/label;assets.mkdir(parents=True,exist_ok=False)
    from simulator_logging import prepare_simulator_logging
    prepare_simulator_logging(out/'logging')
    from bind_egl_cuda import bind_egl_to_current_cuda
    binding=bind_egl_to_current_cuda(out/'binding')
    sys.path.insert(0,str(ROOT/'phase1/vendor/LIBERO'))
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    from OpenGL import GL
    suite=benchmark.get_benchmark_dict()['libero_10']()
    protocol=json.loads((ROOT/'alignment/v93_parallel_predictive_main/evaluation_protocol.json').read_text())
    rows=[]
    for cid in ['clean_t00_i07','clean_t05_i07']:
        case=next(c for c in protocol['cases'] if c['case_id']==cid)
        task=next(suite.get_task(i) for i in range(suite.n_tasks) if suite.get_task(i).name==case['spec']['base_task_name'])
        expected=json.loads(Path(case['canonical_start_reference']).read_text())
        for repeat in range(2):
            # Exactly the existing reset probe seeds, with no new Python/hash seed.
            np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
            env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),camera_heights=256,camera_widths=256)
            try:
                env.seed(7);env.reset()
                init=Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file
                obs=env.set_init_state(torch.load(init,map_location='cpu',weights_only=False)[case['spec']['init_state_id']])
                for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                sim=env.sim.get_state().flatten().copy()
                image=np.ascontiguousarray(obs['agentview_image'][::-1,::-1])
                wrist=np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])
                proprio=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
                actual=dict(image_sha256=ah(image),wrist_sha256=ah(wrist),proprio_sha256=ah(proprio),instruction=task.language,post_warmup_simulator_state_sha256=ah(sim))
                filename=assets/f'{cid}_{repeat}.npz'
                np.savez_compressed(filename,image=image,wrist_image=wrist,proprio=proprio,simulator_state=sim)
                model=fingerprints(env.sim.model,['geom_rgba','geom_size','geom_pos','geom_quat','geom_type','geom_matid','geom_dataid','mat_rgba','mat_reflectance','mat_specular','mat_texid','mesh_vert','mesh_normal','mesh_face','mesh_texcoord','tex_rgb','tex_width','tex_height','light_pos','light_dir','light_diffuse','light_specular','cam_pos','cam_quat','cam_fovy'])
                dynamic=fingerprints(env.sim.data,['qpos','qvel','xpos','xquat','geom_xpos','geom_xmat','cam_xpos','cam_xmat','light_xpos','light_xdir'])
                gl={name:(GL.glGetString(value) or b'').decode(errors='replace') for name,value in [('vendor',GL.GL_VENDOR),('renderer',GL.GL_RENDERER),('version',GL.GL_VERSION)]}
                rerender={}
                for camera in ('agentview','robot0_eye_in_hand'):
                    hashes=[]
                    for _ in range(3):
                        rgb=env.sim.render(camera_name=camera,width=256,height=256)
                        hashes.append(ah(np.ascontiguousarray(rgb[::-1,::-1])))
                    rerender[camera]=hashes
                assert np.array_equal(sim,env.sim.get_state().flatten()),'Rendering changed physical state'
                row=dict(case_id=cid,repeat=repeat,actual=actual,expected=expected,fields_exact={k:actual[k]==v for k,v in expected.items()},
                    model_arrays=model,dynamic_arrays=dynamic,GL=gl,static_rerender_sha256=rerender,
                    array_path=str(filename),array_sha256=sha(filename),physical_state_unchanged_by_renders=True)
                try:row['compiled_XML_sha256']=hashlib.sha256(env.sim.model.get_xml().encode()).hexdigest()
                except (AttributeError,TypeError):row['compiled_XML_sha256']='unavailable'
                rows.append(row);write(out/'progress.json',dict(rows=rows,policy_actions=0,new_rollouts=0))
            finally:env.close()
    result=dict(status='completed_unscored_repeated_reset_and_static_render_measurements',label=label,utc=now(),
        GPU_job=os.environ['SLURM_JOB_ID'],physical_GPU=devices(),binding=binding,
        PYTHONHASHSEED=os.environ.get('PYTHONHASHSEED'),Python_random_seed='unchanged, matching original probe',
        rows=rows,policy_actions=0,new_rollouts=0,new_training_updates=0,
        interpretation='Mismatch is retained as a measurement, never admitted to policy scoring.')
    write(out/'completed.json',result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--child');args=parser.parse_args()
    if args.child:child(args.child);return
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.device_count()==2
    torch.set_num_threads(8)
    from v94_parallel_predictive_evaluation.budget import Budget
    from v94_parallel_predictive_evaluation.atomic_scan_recovery.scan import used_bytes
    budget=Budget(BASE.parent,ASSETS.parent)
    with budget.locked() as ledger:
        used=used_bytes(ASSETS.parent)
        assert used+4*224_000_000+20_000_000<=2_100_000_000
    allocated=devices();assert len({r['uuid'] for r in allocated})==2
    out=BASE/('GPU_'+os.environ['SLURM_JOB_ID']);out.mkdir(exist_ok=False)
    write(out/'allocation.json',dict(utc=now(),devices=allocated,SLURM_JOB_GPUS=os.environ.get('SLURM_JOB_GPUS'),
        parent_CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),new_training_updates=0,new_rollouts=0))
    for repeat in range(2):
        processes=[]
        for device in allocated:
            label=f"device{device['ordinal']}_process{repeat}"
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device['uuid'])
            log=(out/(label+'.log')).open('w')
            process=subprocess.Popen([sys.executable,'-u','-m','v94_parallel_predictive_evaluation.rgb_array_recovery_2.probe','--child',label],env=env,stdout=log,stderr=subprocess.STDOUT)
            processes.append((process,log,label))
        for process,log,label in processes:
            code=process.wait();log.close();assert code==0,(label,code)
    reports=[json.loads((out/f"device{d['ordinal']}_process{r}/completed.json").read_text()) for d in allocated for r in range(2)]
    assert all(len(r['rows'])==4 for r in reports)
    assert used_bytes(ASSETS/('GPU_'+os.environ['SLURM_JOB_ID']))<=20_000_000
    write(out/'completed.json',dict(status='completed_two_allocated_GPU_two_process_renderer_diagnostic',utc=now(),
        allocated_devices=allocated,reports=reports,unscored_resets=16,policy_actions=0,new_rollouts=0,new_training_updates=0))


if __name__=='__main__':main()
