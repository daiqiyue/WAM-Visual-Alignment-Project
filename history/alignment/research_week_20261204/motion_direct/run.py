"""Actual paired LIBERO policy execution with a single time-locked motion correction."""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from wrappers.models import CurrentObservation
from v3.evaluate import Policy, run_trial
from v33.evaluate import array_hash
from v315_raw_camera_probe_recovery.extract import teacher_grid
from v499_authorized_ice_evaluation.dispatch import live_allocation
from v125_plus_glass_replay.production_renderer import render_server, CONTRACT, checked as checked_renderer
from research_week_20261204.local_grasp_likelihood.run import Extractor,project,read,sha
from research_week_20261204.local_grasp_likelihood.geometry import sample_grid,predict
from .export import command

HERE=Path(__file__).resolve().parent
W=HERE.parent
ALIGN=W.parent
ARMS=('state_only','dino','dino_shuffled')

def numerical_renderer(pipe,suite,root,mode):
    import bind_egl_cuda
    original=bind_egl_cuda.bind_egl_to_current_cuda
    def setup(directory):
        binding=original(directory)
        import run_diagnostic
        def no_video(path,frames,fps):
            assert fps==20 and len(frames)>0
        run_diagnostic.mp4=no_video
        if suite=='plus':
            import evaluate_plus
            evaluate_plus.mp4=no_video
        return binding
    bind_egl_cuda.bind_egl_to_current_cuda=setup
    try:render_server(pipe,suite,root,mode,str(CONTRACT))
    finally:bind_egl_cuda.bind_egl_to_current_cuda=original

class MotionPolicy(Policy):
    def __init__(self,runtime,extractor,weights,localizer,calibration):
        super().__init__(runtime)
        self.extractor=extractor; self.weights=weights
        self.localizer=localizer; self.calibration=calibration
    def reset(self):
        self.changed=None
        return super().reset()
    def action(self,current,seed):
        k=self.calls
        t=self.weights['instruction_map'][current.instruction]
        trigger=self.weights['tasks'][str(t)]['trigger']
        if k==0:
            obs={k:array_hash(v) for k,v in zip(('image_sha256','wrist_sha256','proprio_sha256'),(current.image,current.wrist_image,current.proprio))}
            assert dict(obs,instruction=current.instruction)==self.start
            assert array_hash(np.load(self.dest/'initial_sim_state.npy'))==self.physics
            assert read(self.dest/'raw_initial_state_guard.json')['canonical_float64_sha256']==self.raw
        native=super().action(current,seed)
        if k*8<=trigger:
            assert array_hash(native)==self.trace[k]['action_sha256'],(self.dest,k,'native prefix')
        if k*8!=trigger:return native
        p=None
        start=time.perf_counter()
        if self.arm!='state_only':
            geom=self.calibration[current.instruction]['geometry']
            coef=self.localizer[str(t)];pts=np.asarray(coef['points'])
            small=[np.asarray(Image.fromarray(im).resize((128,128),Image.Resampling.BOX)) for im in (current.image,current.wrist_image)]
            obs=CurrentObservation(*small,current.proprio,current.instruction)
            rt=self.extractor
            grid=(teacher_grid(rt.teacher,obs,rt.dino_proj)@rt.dino_out).reshape(2,14,14,32).cpu().numpy()
            feat=[]
            for c,cam in enumerate(('external','wrist')):
                uv,good=project(pts,obs.proprio,geom,cam)
                feat.append(sample_grid(grid[c],uv,good))
            p=predict(np.column_stack(feat),coef['prior'],coef[self.arm])@pts
        act,clips=command(self.weights,self.arm,t,current.proprio,native,p)
        self.changed=dict(step=trigger,native=array_hash(native),changed=array_hash(act),clipped=clips,
                          mean_abs_delta=float(np.abs(act[:4,:3]-native[:4,:3]).mean()),
                          added_seconds=time.perf_counter()-start,position=None if p is None else p.tolist())
        return act

@torch.no_grad()
def main(category):
    allocation=live_allocation();lock=read(HERE/'lock.json')
    assert all(sha(p)==h for p,h in lock['sources'].items())
    assert checked_renderer(CONTRACT)['identity_sha256']==read(ALIGN/'v184_query_free_wrist_policy/development/plan.json')['renderer']
    folder=HERE/('GPU_'+allocation['JobId']);folder.mkdir()
    reference={r['case_id']:r for r in read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    cases=[r for r in lock['cases'] if r['category']==category]
    assert len(cases)==10
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    weights=read(HERE/'clean_motion_weights.json')
    localizer=read(W/'local_grasp_likelihood/GPU_7549991/clean_readout.json')
    calibration=read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
    rows=[]
    with TemporaryDirectory() as temp:
        extract=Extractor(Path(temp)/'runtime')
        policy=MotionPolicy(extract.rt,extract,weights,localizer,calibration)
        # The original renderer runs in an independent process, as in the historical trials.
        suite=cases[0]['suite']
        context=mp.get_context('spawn');parent,child=context.Pipe()
        process=context.Process(target=numerical_renderer,args=(child,suite,str(folder),extract.rt.mode))
        process.start();child.close()
        try:
            for case in cases:
                cid=case['case_id'];base=reference[cid];src=Path(base['metadata']).parent
                assert sha(src/'metadata.json')==base['metadata_sha256']
                assert sha(src/'actions.npy')==base['executed_action_array_sha256']
                assert base['policy_seed']==7 and base['checkpoint_sha256']==lock['checkpoint_sha256']
                policy.start=read(src/'first_input.json');policy.physics=array_hash(np.load(src/'initial_sim_state.npy'))
                policy.raw=read(src/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.trace=[json.loads(v) for v in (src/'action_trace.jsonl').read_text().splitlines()]
                for arm in ARMS:
                    dest=folder/arm/cid;dest.mkdir(parents=True)
                    policy.arm=arm;policy.dest=dest
                    result=run_trial(policy,process,parent,case['spec'],dest)
                    assert result['status']=='completed' and result['success'] is not None
                    trigger=weights['tasks'][str(weights['instruction_map'][policy.start['instruction']])]['trigger']
                    assert (result['steps']>trigger)==(policy.changed is not None)
                    acts=np.load(dest/'actions.npy')
                    historical=np.load(src/'actions.npy')
                    prefix=min(trigger,len(acts))
                    np.testing.assert_array_equal(acts[:prefix],historical[:prefix])
                    assert acts.shape==(result['steps'],7)
                    row=dict(case=cid,category=category,arm=arm,task=case['task_index'],success=int(result['success']),
                             native_success=int(base['success']),steps=result['steps'],end=result['termination_reason'],
                             intervention=policy.changed,actions_sha256=sha(dest/'actions.npy'),native_metadata=base['metadata_sha256'],
                             metadata_sha256=sha(dest/'metadata.json'),prefix_steps_verified=prefix)
                    (dest/'verified.json').write_text(json.dumps(row,indent=2))
                    rows.append(row);print('Verified direct',cid,arm,'steps',result['steps'],flush=True)
            extract.verify()
        finally:
            if process.is_alive():parent.send(('stop',))
            parent.close();process.join(timeout=12)
            if process.is_alive():process.terminate();process.join()
    assert len(rows)==30 and len({(r['arm'],r['case']) for r in rows})==30
    (folder/'completed.json').write_text(json.dumps(dict(rows=rows,category=category,lock=sha(HERE/'lock.json'),
            new_rollouts=len(rows),allocation=allocation['JobId']),indent=2))
if __name__=='__main__':main(sys.argv[1])
