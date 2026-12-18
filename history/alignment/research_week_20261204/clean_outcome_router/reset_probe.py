"""Compare headless and camera reset fields on the two rejected clean episodes."""

import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import traceback

import h5py
import numpy as np

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write
from research_week_20261204.scene_visual.validate import RangeFile, labels
from .renderer import digest

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'donor_transfer_prior'
FIELDS = ('state','actuator_control','qacc_warmstart','proprio','goal_position','goal_orientation','gripper_action')
CASES = ((1,1),(2,2))


def inputs(cases):
    plan = labels.checked()
    rows = []
    for task,e in cases:
        t = plan['tasks'][str(task)]
        rec, = [r for r in t['records'] if r['episode']==e and r['split']=='train']
        p = PRIOR/'train_7580293'/f'task_{task}/verified.json'
        assert sha(p)==read(PRIOR/'weights_7580296.json')['sources'][str(p)]
        prior, = [g for g in read(p)['rows'] if g['episode']==e]
        with RangeFile(t['url'],byte_limit=32*1024**2) as stream,h5py.File(stream,'r') as db:
            group = db['data'][rec['raw_demo']]
            xml = group.attrs['model_file']
            xml = xml.decode() if isinstance(xml,bytes) else xml
            s0,s1 = group['states'][:2]
            actions = group['actions'][:218]
        rows.append(dict(task=task,episode=e,expected=prior['init_sha256'],bddl=t['bddl'],xml=xml,states=(s0,s1),actions=actions))
    return rows


def worker(pipe,rows,mode,output,vendor,config):
    try:
        if mode=='gpu':
            from bind_egl_cuda import bind_egl_to_current_cuda
            bind_egl_to_current_cuda(output/'binding')
        else:
            os.environ['MUJOCO_GL']='disable'
        os.environ['LIBERO_CONFIG_PATH']=config
        sys.path.insert(0,vendor)
        from libero.libero.envs.env_wrapper import ControlEnv
        from robosuite.utils.transform_utils import quat2axisangle
        from v308_clean_xml_fixture_registration.probe import relocated

        def capture(env,obs):
            d=env.sim.data
            robot=env.robots[0]
            pose=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
            values=[np.asarray(v).copy() for v in (env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,pose,
                                                     robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)]
            if mode!='gpu':
                return values,[],[]
            frames=[np.asarray(obs[n]).copy() for n in ('agentview_image','robot0_eye_in_hand_image')]
            env.env._update_observables(force=True)
            refreshed=env.env._get_observations(force_update=True)
            refresh=[np.asarray(refreshed[n]).copy() for n in ('agentview_image','robot0_eye_in_hand_image')]
            return values,frames,refresh

        output_rows=[]
        for r in rows:
            xml=relocated(r['xml'],Path(vendor)/'libero/libero')
            saved=[]
            images=[]
            s0,s1=r['states']
            for rep in range(2 if mode=='gpu' else 1):
                random.seed(7)
                np.random.seed(7)
                env=ControlEnv(r['bddl'],has_renderer=False,has_offscreen_renderer=mode=='gpu',use_camera_obs=mode=='gpu',
                               camera_heights=256,camera_widths=256)
                try:
                    env.seed(7)
                    env.reset()
                    env.reset_from_xml_string(xml)
                    env.set_init_state(s0)
                    env.step(r['actions'][0].tolist())
                    obs=env.set_init_state(s1)
                    env.robots[0].controller.update(force=True)
                    physical,frames,refresh=capture(env,obs)
                    saved.append(dict(digests=list(map(digest,physical)),physical=physical,
                                      frame_hashes=list(map(digest,frames)),refreshed_hashes=list(map(digest,refresh))))
                    images.append((frames,refresh))
                    if rep==0 and r['episode']==1 and mode=='gpu':
                        for action in r['actions'][1:217]:
                            env.step(action.tolist())
                finally:
                    env.close()
            pixels=[]
            if len(images)==2:
                for a,b in zip(images[0],images[1],strict=True):
                    pixels.append([dict(max=int(diff.max()),mean=float(diff.mean()),changed=int(np.count_nonzero(diff)))
                                   for diff in (abs(x.astype(np.int16)-y.astype(np.int16)) for x,y in zip(a,b,strict=True))])
            output_rows.append(dict(task=r['task'],episode=r['episode'],trials=saved,between_reset_camera_delta=pixels))
            print(mode,r['task'],r['episode'],[x['digests']==r['expected'] for x in saved],flush=True)
        pipe.send(('result',output_rows))
    except BaseException:
        pipe.send(('error',traceback.format_exc()))
    finally:
        pipe.close()


def main():
    job=os.environ['SLURM_JOB_ID']
    out=HERE/f'reset_probe_{job}'
    out.mkdir()
    case_args=sys.argv[1:]
    cases=tuple((int(t),int(e)) for t,e in (v.split(':') for v in case_args)) if case_args else CASES
    rows=inputs(cases)
    data={}
    ctx=mp.get_context('spawn')
    for mode in ('cpu','gpu'):
        parent,child=ctx.Pipe(duplex=False)
        child_process=ctx.Process(target=worker,args=(child,rows,mode,out,str(labels.probe.mine.VENDOR),str(labels.ROOT/'phase1/configs/libero')))
        child_process.start()
        child.close()
        if not parent.poll(720):
            child_process.terminate()
            child_process.join()
            raise TimeoutError(f'{mode} reset probe did not finish')
        kind,msg=parent.recv()
        parent.close()
        child_process.join()
        if kind=='error':
            raise RuntimeError(msg)
        data[mode]=msg
    reports=[]
    for expected,cpu,gpu in zip(rows,data['cpu'],data['gpu'],strict=True):
        b,=cpu['trials']
        values=[]
        for g in gpu['trials']:
            delta={key:float(abs(x-y).max()) for key,x,y in zip(FIELDS,b['physical'],g['physical'],strict=True)}
            values.append(dict(archive_fields={n:a==h for n,a,h in zip(FIELDS,g['digests'],expected['expected'],strict=True)},
                               numeric_delta=delta,frame_hashes=g['frame_hashes'],refreshed_hashes=g['refreshed_hashes']))
        reports.append(dict(task=expected['task'],episode=expected['episode'],gpu=values,
                            between_reset_camera_delta=gpu['between_reset_camera_delta'],
                            cpu_archive_fields={n:a==h for n,a,h in zip(FIELDS,b['digests'],expected['expected'],strict=True)}))
    write(out/'verified.json',dict(job=job,results=reports,scored_rollouts=0,code=sha(Path(__file__))))
    print(reports,flush=True)


if __name__=='__main__':
    main()
