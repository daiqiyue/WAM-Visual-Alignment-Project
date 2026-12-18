import csv
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from PIL import Image
from wrappers.models import CurrentObservation
from v33.evaluate import array_hash
from v499_authorized_ice_evaluation.dispatch import live_allocation
from research_week_20261204.local_grasp_likelihood.run import Extractor,descriptors,prediction_rows,read,save_csv,sha

HERE=Path(__file__).resolve().parent
ALIGN=HERE.parents[1]
ROOT=ALIGN.parent
LOCAL=HERE.parent/'local_grasp_likelihood'

@torch.no_grad()
def main(stage):
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging
    alloc=live_allocation()
    locked=read(HERE/'lock.json')
    assert all(sha(p)==h for p,h in locked['sources'].items())
    evidence=read(LOCAL/'GPU_7550064/completed.json')
    assert evidence['qualified'] and evidence['maximum_original_px_difference']<1e-4
    folder=HERE/('GPU_'+alloc['JobId']);folder.mkdir()
    vendor=ROOT/('phase1/vendor/LIBERO' if stage=='clean' else 'alignment/vendor/LIBERO-plus')
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/('phase1/configs/libero' if stage=='clean' else 'alignment/configs/libero_plus'))
    sys.path.insert(0,str(vendor));prepare_simulator_logging(folder);bind_egl_to_current_cuda(folder/'binding')
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs import env_wrapper
    from robosuite.utils.transform_utils import quat2axisangle
    from v149_background_contact_replay.replay import Trace
    assert Path(env_wrapper.__file__).resolve().is_relative_to(vendor.resolve())
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    trained=read(LOCAL/'GPU_7549991/clean_readout.json')
    cal=read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
    train=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    subjects={}
    for t,d in train.items():
        subject,={r['target'] for r in d['samples'] if r['split']=='train'}
        subjects[t]=subject
    by_name={e['instruction']:str(e['task_index']) for e in read(ROOT/'dataset_split_v3.json')['episodes'] if e['split']=='train'}
    cfg={r['case_id']:r for r in read(ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json')['cases']}
    archive=read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')
    records=[r for r in archive['rows'] if r['arm']=='query_free_wrist_alignment' and r['category']==('Clean' if stage=='clean' else 'Background Textures')]
    with (HERE.parent/'acquisition_release/CPU_7555539/deadline_cases.csv').open() as f:
        warnings={r['case']:int(r['warning']) for r in csv.DictReader(f) if r['warning']}
    with (HERE.parent/'acquisition_release/CPU_7555539/cases.csv').open() as f:
        starts={r['case']:int(r['onset']) for r in csv.DictReader(f) if r['method']=='observed'}
    records=[r for r in records if r['case_id'] in warnings]
    assert len(records)==len(warnings)==27
    assets=vendor/'libero/libero'
    allrows=[]; checks=[]
    with TemporaryDirectory() as tmp:
        extra=Extractor(Path(tmp)/'runtime')
        for r in records:
            cid=r['case_id']; spec=cfg[cid]['spec']; dest=Path(r['metadata']).parent
            assert r['steps']>warnings[cid]>starts[cid]>=0 and sha(r['metadata'])==r['metadata_sha256'] and r['policy_seed']==7
            commands=np.load(dest/'actions.npy',allow_pickle=False)
            assert sha(dest/'actions.npy')==r['executed_action_array_sha256']
            chunks=[json.loads(line) for line in (dest/'action_trace.jsonl').read_text().splitlines()]
            first=read(dest/'first_input.json');instruction=first['instruction']
            task=by_name[instruction];p=trained[task]
            np.random.seed(7);torch.manual_seed(7);torch.cuda.manual_seed_all(7)
            env=OffScreenRenderEnv(bddl_file_name=str(assets/'bddl_files/libero_10'/(spec.get('name',spec['base_task_name'])+'.bddl')),camera_heights=256,camera_widths=256)
            try:
                env.seed(7);env.reset()
                state=torch.load(assets/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init'),map_location='cpu',weights_only=False)[spec['init_state_id']]
                assert array_hash(np.asarray(state,dtype=np.float64))==read(dest/'raw_initial_state_guard.json')['canonical_float64_sha256']
                obs=env.set_init_state(state)
                for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                np.testing.assert_array_equal(env.sim.get_state().flatten(),np.load(dest/'initial_sim_state.npy'))
                trace=Trace(env)
                body=trace.bodies[trace.names.index(subjects[task])]
                initial=env.sim.data.body_xpos[body].copy()
                for step in range(warnings[cid]+1):
                    if step in (0,starts[cid],warnings[cid]):
                        imgs=[np.ascontiguousarray(obs[k][::-1,::-1]) for k in ('agentview_image','robot0_eye_in_hand_image')]
                        pose=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']].astype(np.float32)
                        cur=CurrentObservation(*imgs,pose,instruction)
                        if step==0:
                            for val,key in zip([*imgs,pose],('image_sha256','wrist_sha256','proprio_sha256')):assert array_hash(val)==first[key]
                        if step in (starts[cid],warnings[cid]):
                            k=step//8;seed=chunks[k]['video_seed'];assert seed==7+k and chunks[k]['chunk']==k
                            act=extra.rt.predict_action(cur,seed)
                            assert array_hash(act)==chunks[k]['action_sha256'],(cid,step,'action mismatch')
                            small=[np.asarray(Image.fromarray(im).resize((128,128),Image.Resampling.BOX)) for im in imgs]
                            grids,_=extra.grids(CurrentObservation(*small,pose,instruction),seed,False)
                            x,vis=descriptors(grids,pose,cal[instruction]['geometry'],np.asarray(p['points']))
                            point=env.sim.data.body_xpos[body].copy()
                            moved_cm=100*np.linalg.norm(point-initial)
                            rows=prediction_rows((int(task),stage,cid,point,x,vis),p)
                            allrows.extend(dict(v,step=step,moved_cm=moved_cm,outcome=r['success'],phase='onset' if step==starts[cid] else 'warning',target=subjects[task],truth_x=float(point[0]),truth_y=float(point[1]),truth_z=float(point[2])) for v in rows)
                            checks.append(dict(case=cid,step=step,action_seed=seed+1,actual_action_sha256=array_hash(act),
                                physics=array_hash(env.sim.get_state().flatten()),image=array_hash(imgs[0]),wrist=array_hash(imgs[1])))
                    if step<warnings[cid]:
                        obs,_,done,_=env.step(commands[step].tolist());assert not done
                print('Verified on-policy snapshots',cid,flush=True)
            finally:env.close()
        extra.verify()
    assert len(records)==27
    assert len(checks)==len(records)*2 and len(allrows)==len(checks)*5
    save_csv(folder/'cases.csv',allrows);save_csv(folder/'action_hashes.csv',checks)
    (folder/'completed.json').write_text(json.dumps(dict(group=stage,episodes=len(records),exact_archived_chunks=len(checks),
        lock=sha(HERE/'lock.json'),cases_sha256=sha(folder/'cases.csv'),action_hashes_sha256=sha(folder/'action_hashes.csv'),
        new_rollouts=0,policy_updates=0),indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plus']);main(parser.parse_args().stage)
