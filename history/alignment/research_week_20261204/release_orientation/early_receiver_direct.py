"""Evaluate the clean-trained early receiver policy on the locked exposed starts."""

import json
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image
import torch

from research_week_20261204.grasp_handoff.model import load_policy
from research_week_20261204.local_grasp_likelihood.geometry import predict
from research_week_20261204.placement_settle.packet_control import SettleClock
from research_week_20261204.scene_retrieval_alignment import direct as original
from research_week_20261204.scene_registered_demo.run import choose, displacement
from v33.common import write
from .early_receiver import CAMERA_SOURCE, rim_features
from .early_receiver_clean import possible_windows
from .early_receiver_clock import ReceiverClock
from .early_receiver_direct_plan import ARMS, BASE, CATEGORIES, HERE, W

read,sha = original.read,original.sha


class EarlyPlatePolicy(original.Policy):
    def __init__(self,extractor,scene,shape,calibration,bank):
        super().__init__(extractor.rt)
        self.ext = extractor
        self.scene = scene
        self.shape = shape
        self.calibration = calibration
        self.bank = bank
        self.windows = {t:possible_windows(t) for t in bank}
        self.indices = {t:[c['name'] for c in scene[str(t)]].index('plate_1') for t in bank}
        self.floor = load_policy()['floor']

    def reset(self):
        self.clock = None
        self.chunks = []
        self.early_plate = None
        return super().reset()

    def start_clock(self,current,seed):
        fields = ('image_sha256','wrist_sha256','proprio_sha256')
        actual = dict(zip(fields,map(original.array_hash,(current.image,current.wrist_image,current.proprio))),
                      instruction=current.instruction)
        if actual!=self.start:
            write(self.dest/'start_comparison.json',dict(actual=actual,expected=self.start))
        assert actual==self.start
        assert original.array_hash(np.load(self.dest/'initial_sim_state.npy'))==self.physics
        assert read(self.dest/'raw_initial_state_guard.json')['canonical_float64_sha256']==self.raw
        assert original.array_hash(self.runtime.predict_action(current,seed))==self.first_native
        t = self.task
        camera = self.calibration[current.instruction]['geometry']
        images = [np.asarray(Image.fromarray(x).resize((128,128),Image.Resampling.BOX))
                  for x in (current.image,current.wrist_image)]
        obs = original.CurrentObservation(*images,current.proprio,current.instruction)
        grid = (original.teacher_grid(self.ext.teacher,obs,self.ext.dino_proj)@self.ext.dino_out)
        layout,_ = original.posterior(grid.reshape(2,14,14,32).cpu().numpy(),current.proprio,camera,self.scene[str(t)])
        start = np.asarray(current.proprio,dtype=float).copy()
        self.donor = choose(self.bank[t],start,layout)
        ref = self.donor['pose'][:,:3]
        shift = displacement(ref,np.vstack([ref[0],self.donor['points']]),np.vstack([start[:3],layout]))
        self.events = self.windows[t].get(self.donor['e'],{})
        if self.arm in ('base','matched_hold'):
            self.clock = SettleClock(self.donor,shift,{k:x['name'] for k,x in self.events.items()},self.floor,
                                     'base' if self.arm=='base' else 'timed_packet')
        else:
            if self.arm=='scene_receiver':
                self.early_plate = layout[self.indices[t]].copy()
            else:
                item = self.shape['groups'][f'{t}/plate_1']
                cloud = np.asarray(item['xyz'])
                feature = rim_features(images[0],current.proprio,camera,cloud,self.shape['radius'],self.shape['height'])
                self.early_plate = predict(feature,np.array(item['prior']),self.shape['coeff'])@cloud
            self.clock = ReceiverClock(self.donor,shift,self.events,self.floor,lambda name:self.early_plate)

    def action(self,current,seed):
        assert seed==7
        chunk = self.calls
        torch.cuda.synchronize()
        started = time.perf_counter()
        if chunk==0:
            self.start_clock(current,seed)
        packet = self.clock.packet(current.proprio,8*chunk)
        count = len(packet) if packet is not None else 0
        sampled = (seed+chunk if count<8 else None)
        if count<8:
            value = self.runtime.predict_action(current,sampled).copy()
            if count:
                value[:count] = packet
        else:
            value = packet.astype(np.float64)
        self.calls+=1
        torch.cuda.synchronize()
        self.latencies.append(time.perf_counter()-started)
        self.chunks.append(dict(k=8*chunk,skill=count,sha=original.array_hash(value),native_seed=sampled))
        return value


def verified_previous(lockpath,cid,arm):
    files = sorted(HERE.glob(f'early_direct_*/{cid}/{arm}/verified.json'))
    if not files:
        return None
    assert len(files)==1
    p = files[0]
    row = read(p)
    assert row['lock']==sha(lockpath) and row['case']==cid and row['arm']==arm
    assert all(sha(p.parent/f)==row[k] for f,k in [('actions.npy','actions'),('metadata.json','metadata')])
    return p.parent,row


def run_case(policy,c,process,pipe,out,lockpath):
    cid = c['case_id']
    ref = c['reference']
    old = Path(ref['metadata']).parent
    policy.start = read(old/'first_input.json')
    policy.raw = read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
    policy.physics = original.array_hash(np.load(old/'initial_sim_state.npy'))
    policy.first_native = json.loads((old/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
    policy.task = c['bank_task']
    results = []
    for arm in ARMS:
        new = False
        previous = verified_previous(lockpath,cid,arm)
        if previous is not None:
            dest,row = previous
            actions = np.load(dest/'actions.npy')
        elif arm!='base' and (not baseline['available'] or baseline['steps']<=min(baseline['available'])):
            # Every variant has the identical policy through this terminal step.
            row = dict(baseline,arm=arm,reused_from_base=True)
            actions = base_actions
        else:
            new = True
            dest = out/cid/arm
            dest.mkdir(parents=True)
            policy.arm,policy.dest = arm,dest
            result = original.run_trial(policy,process,pipe,c['spec'],dest)
            assert result['status']=='completed' and result['success'] is not None
            actions = np.load(dest/'actions.npy')
            assert original.array_hash(np.load(dest/'initial_sim_state.npy'))==policy.physics
            trace = [json.loads(x) for x in (dest/'action_trace.jsonl').read_text().splitlines()]
            assert [r['sha'] for r in policy.chunks]==[r['action_sha256'] for r in trace]
            holds = policy.clock.insertions
            for event in holds:
                k = event['physical']+16
                event['source_opening_executed'] = bool(k<len(actions) and actions[k,6]<0)
            row = dict(case=cid,arm=arm,task=c['bank_task'],category=c['category'],suite=c['suite'],
                        source=policy.donor['e'],steps=len(actions),success=int(result['success']),
                        native_success=int(ref['success']),available=sorted(policy.events),holds=holds,
                        plate=(policy.early_plate.tolist() if policy.early_plate is not None else None),
                        reused_from_base=False,initial=sha(dest/'initial_sim_state.npy'),
                        actions=sha(dest/'actions.npy'),metadata=sha(dest/'metadata.json'),lock=sha(lockpath),
                        seconds=float(sum(policy.latencies)),data_dir=str(dest))
        if arm=='base':
            baseline,base_actions = row,actions
            if 'matched_scene' in c:
                p = Path(c['matched_scene'])
                old_row = read(p)
                assert row['success']==old_row['success'] and row['source']==old_row['source']
                np.testing.assert_array_equal(actions,np.load(p.parent/'actions.npy'))
        else:
            n = row['holds'][0]['physical'] if row['holds'] else len(base_actions)
            assert row['initial']==baseline['initial'] and row['source']==baseline['source']
            np.testing.assert_array_equal(actions[:n],base_actions[:n])
            if not row['holds']:
                np.testing.assert_array_equal(actions,base_actions)
                assert row['success']==baseline['success']
        if new:
            write(dest/'verified.json',row)
        results.append(row)
        print(cid,arm,row['success'],row['steps'],row['reused_from_base'],flush=True)
    return results


@torch.no_grad()
def main(category_index,artifact,clean_dir):
    alloc = original.live_allocation()
    lockpath = HERE/'early_receiver_direct_lock.json'
    lock = read(lockpath)
    assert all(sha(f)==h for f,h in lock['sources'].items())
    gate = read(clean_dir/'verified.json')
    assert gate['plus_inputs']==gate['plus_rollouts']==0 and gate['clean_episodes']==14
    assert read(artifact/'verified.json')['eligible']
    clean_scores = gate['scores']
    assert clean_scores['mesh_receiver']>=max(clean_scores['base'],clean_scores['matched_hold']) \
        and len(gate['losses']['mesh_receiver'])<=1
    gate_mode = 'original_clean_promotion' if gate['eligible_plus'] else 'exploratory_clean_tie'
    cases = [r for r in lock['cases'] if r['category']==CATEGORIES[category_index]]
    assert len(cases)==(4 if category_index==0 else 8)
    assert original.checked_renderer(original.CONTRACT)['identity_sha256']==read(BASE/'plan.json')['renderer']
    out = HERE/f"early_direct_{alloc['JobId']}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    scene_root = W/'scene_visual/GPU_7557977'
    coeff = scene_root/'models.json'
    assert sha(coeff)==read(scene_root/'verified.json')['assets'][str(coeff)]
    scene = read(coeff)
    shape = read(artifact/'model.json')
    bank = {t:original.load(t)[1] for t in (0,1)}
    rows = []
    with TemporaryDirectory() as tmp:
        ext = original.Extractor(Path(tmp)/'rt')
        assert ext.point['receipt']['sha256']==read(W/'motion_direct/lock.json')['checkpoint_sha256']
        policy = EarlyPlatePolicy(ext,scene,shape,read(CAMERA_SOURCE)['camera_calibration'],bank)
        ctx = mp.get_context('spawn')
        pipe,child = ctx.Pipe()
        process = ctx.Process(target=original.numerical_renderer,args=(child,cases[0]['suite'],str(out),ext.rt.mode))
        process.start()
        child.close()
        try:
            for case in cases:
                rows.extend(run_case(policy,case,process,pipe,out,lockpath))
            ext.verify()
        finally:
            if process.is_alive():
                pipe.send(('stop',))
            pipe.close()
            process.join(timeout=12)
            if process.is_alive():
                process.terminate()
                process.join()
    assert len(rows)==len(cases)*len(ARMS)
    write(out/'completed.json',dict(category=CATEGORIES[category_index],lock=sha(lockpath),rows=rows,
                                    training_plus_inputs=0,clean_gate=sha(clean_dir/'verified.json'),gate_mode=gate_mode))


if __name__ == '__main__':
    main(int(sys.argv[1]),*(Path(p).absolute() for p in sys.argv[2:]))
