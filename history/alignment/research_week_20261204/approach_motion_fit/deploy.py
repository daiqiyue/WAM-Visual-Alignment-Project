"""Pair clean-trained three-block policies under the original LIBERO renderer."""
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
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as checked_renderer
from v315_raw_camera_probe_recovery.extract import teacher_grid
from v499_authorized_ice_evaluation.dispatch import live_allocation
from research_week_20261204.causal_approach.gate import OnlineGate
from research_week_20261204.local_grasp_likelihood.geometry import project, sample_grid, predict
from research_week_20261204.local_grasp_likelihood.run import Extractor
from research_week_20261204.motion_direct.run import numerical_renderer
from .fit import HERE, read, sha, action

WEEK = HERE.parent
ALIGN = WEEK.parent
ARMS = ('state_only','dino','dino_shuffled')


class StagePolicy(Policy):
    def __init__(self, extractor, weights, localizers, calibrations):
        super().__init__(extractor.rt)
        self.extractor = extractor
        self.weights = weights
        self.localizers = localizers
        self.calibrations = calibrations

    def reset(self):
        self.gate = OnlineGate(self.gate_params)
        self.interventions = []
        return super().reset()

    def location(self, current):
        geo = self.calibrations[current.instruction]['geometry']
        p = self.localizers[str(self.task)]
        points = np.asarray(p['points'])
        images = [np.asarray(Image.fromarray(im).resize((128,128),Image.Resampling.BOX))
                  for im in (current.image,current.wrist_image)]
        obs = CurrentObservation(*images,current.proprio,current.instruction)
        ext = self.extractor
        grid = (teacher_grid(ext.teacher,obs,ext.dino_proj)@ext.dino_out).reshape(2,14,14,32).cpu().numpy()
        sampled = []
        for i,camera in enumerate(('external','wrist')):
            uv, good = project(points,obs.proprio,geo,camera)
            sampled.append(sample_grid(grid[i],uv,good))
        return predict(np.column_stack(sampled),p['prior'],p[self.arm])@points

    def action(self,current,seed):
        k = self.calls
        if k==0:
            hashes = {key:array_hash(value) for key,value in zip(('image_sha256','wrist_sha256','proprio_sha256'),
                                                          (current.image,current.wrist_image,current.proprio))}
            assert dict(hashes,instruction=current.instruction)==self.start
            assert array_hash(np.load(self.dest/'initial_sim_state.npy'))==self.physics
            assert read(self.dest/'raw_initial_state_guard.json')['canonical_float64_sha256']==self.raw
        native = super().action(current,seed)
        if self.gate.trigger is None:
            assert array_hash(native)==self.trace[k]['action_sha256']
        probability, active = self.gate.advance(current.proprio)
        if not active:
            return native
        block = (k*8-self.gate.trigger)//8
        start = time.perf_counter()
        position = None if self.arm=='state_only' else self.location(current)
        act, clips = action(self.weights,self.arm,self.task,block,current.proprio,native,position)
        self.interventions.append(dict(step=k*8,block=block,probability=probability,clipped=clips,
                    added_seconds=time.perf_counter()-start,native=native[:4,:3].tolist(),
                    emitted=act[:4,:3].tolist(),command_sha256=array_hash(act)))
        return act


@torch.no_grad()
def main(category):
    alloc = live_allocation()
    fitproof = read(HERE/'results/completed.json')
    assert fitproof['qualified'] and all(fitproof['checks'].values()) and fitproof['protocol']==sha(HERE/'protocol.md')
    assert all(sha(path)==h for path,h in read(HERE/'sources.json').items())
    weightsfile = HERE/'results/clean_motion_weights.json'
    assert sha(weightsfile)==fitproof['checkpoint']
    lock = read(WEEK/'motion_direct/lock.json')
    renderer = read(ALIGN/'v184_query_free_wrist_policy/development/plan.json')['renderer']
    assert checked_renderer(CONTRACT)['identity_sha256']==renderer
    hist = read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows']
    reference = {r['case_id']:r for r in hist if r['arm']=='query_free_wrist_alignment'}
    cases = [c for c in lock['cases'] if c['category']==category]
    assert len(cases)==10
    out = HERE/('direct_'+alloc['JobId'])
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    gates = read(WEEK/'causal_approach/stage_7551412/parameters.json')
    local = read(WEEK/'local_grasp_likelihood/GPU_7549991/clean_readout.json')
    cal = read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
    names = read(WEEK/'motion_direct/clean_motion_weights.json')['instruction_map']
    rows = []
    with TemporaryDirectory() as temp:
        ext = Extractor(Path(temp)/'runtime')
        policy = StagePolicy(ext,read(weightsfile),local,cal)
        context = mp.get_context('spawn')
        parent,child = context.Pipe()
        process = context.Process(target=numerical_renderer,args=(child,cases[0]['suite'],str(out),ext.rt.mode))
        process.start()
        child.close()
        try:
            for c in cases:
                cid = c['case_id']
                ref = reference[cid]
                old = Path(ref['metadata']).parent
                assert sha(old/'metadata.json')==ref['metadata_sha256'] and sha(old/'actions.npy')==ref['executed_action_array_sha256']
                assert ref['policy_seed']==7 and ref['checkpoint_sha256']==lock['checkpoint_sha256']
                policy.start = read(old/'first_input.json')
                policy.task = names[policy.start['instruction']]
                policy.gate_params = gates[str(policy.task)]
                policy.raw = read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics = array_hash(np.load(old/'initial_sim_state.npy'))
                policy.trace = [json.loads(line) for line in (old/'action_trace.jsonl').read_text().splitlines()]
                historical = np.load(old/'actions.npy')
                for arm in ARMS:
                    dest = out/arm/cid
                    dest.mkdir(parents=True)
                    policy.dest,policy.arm = dest,arm
                    result = run_trial(policy,process,parent,c['spec'],dest)
                    assert result['status']=='completed' and result['success'] is not None
                    acts = np.load(dest/'actions.npy')
                    trigger = policy.gate.trigger
                    prefix = len(acts) if trigger is None else trigger
                    np.testing.assert_array_equal(acts[:prefix],historical[:prefix])
                    assert acts.shape==(result['steps'],7)
                    if trigger is None:
                        assert int(result['success'])==int(ref['success']) and len(acts)==len(historical)
                    for j,item in enumerate(policy.interventions):
                        assert item['block']==j and item['step']==trigger+8*j
                        length = min(4,len(acts)-item['step'])
                        emitted = np.array(item['emitted'])[:length]
                        np.testing.assert_allclose(acts[item['step']:item['step']+length,:3],emitted,atol=1e-6,rtol=0)
                    row = dict(case=cid,arm=arm,category=category,task=c['task_index'],success=int(result['success']),
                               native_success=int(ref['success']),steps=len(acts),end=result['termination_reason'],
                               trigger=trigger,interventions=policy.interventions,actions=sha(dest/'actions.npy'),
                               metadata=sha(dest/'metadata.json'),prefix_steps_verified=prefix)
                    (dest/'verified.json').write_text(json.dumps(row,indent=2))
                    rows.append(row)
                    print('Verified',cid,arm,len(acts),flush=True)
            ext.verify()
        finally:
            if process.is_alive():parent.send(('stop',))
            parent.close()
            process.join(timeout=12)
            if process.is_alive():
                process.terminate()
                process.join()
    assert len(rows)==30
    (out/'completed.json').write_text(json.dumps(dict(rows=rows,job=alloc['JobId'],weights=sha(weightsfile),
                                            protocol=sha(HERE/'control_protocol.md')),indent=2))
if __name__=='__main__':main(sys.argv[1])
