"""Deploy two fixed clean-fitted readouts using the same early correction."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from research_week_20261204.background_placement_geometry import canonical
from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.placement_pose_retrieval import expanded as placement
from research_week_20261204.grasp_handoff.model import load_policy, opening as aperture
from research_week_20261204.heldout_reporting import confirm_execution as confirmation
from research_week_20261204.heldout_reporting.confirm_policy import ConfirmationPolicy
from research_week_20261204.relative_placement_alignment.fit import apply
from .clean_readout import state
from .early_visual import HERE, PLAN, TRAIN, visual_features
from .run import cap, ramp


LOCK = HERE/'early_feedback_execution.json'
FIT = HERE/'early_visual_GPU_7594924'
OUT = HERE/'early_feedback_runs'
ARMS = ('proprio','visual')
LEAD = 48


def frozen_readout():
    proof = read(FIT/'verified.json')
    assert proof['controls_qualification_supported'] and proof['plan']==sha(PLAN)
    assert proof['heads']==sha(FIT/'heads.json') and proof['plus_training_inputs']==0
    data = read(FIT/'heads.json')['heads'][str(LEAD)]
    roles = np.asarray(data['roles'],dtype=str)
    priors = {tuple(r):np.asarray(p) for r,p in zip(roles,data['priors'],strict=True)}
    heads = {arm:{key:np.asarray(v) for key,v in data['heads'][arm].items()} for arm in ARMS}
    return roles,priors,heads


def schedule(priors):
    proof = read(TRAIN)
    records = {}
    for path,digest in proof['files'].items():
        assert sha(Path(path))==digest
        part = read(Path(path))
        task = part['task']
        library = placement.original.LIBRARY/f'task_{task}'/'verified.json'
        split = read(library)
        windows,_ = placement.expanded_exemplars(task,split)
        donors = defaultdict(dict)
        for row in part['rows']:
            if row['lead']!=LEAD:
                continue
            e,j = row['episode'],row['opening']
            key = (str(task),*row['goal'])
            if key in priors:
                event = windows[e][j]
                assert event['goal']==row['goal'] and e in split['train_ids'] and j>=LEAD
                donors[e][j] = dict(event,prior_key=key,receiver_index=split['names'].index(event['goal'][2]),
                                     replan=((j-LEAD+7)//8)*8)
        records[task] = dict(donors)
    return records


def freeze():
    assert not LOCK.exists()
    original = confirmation.original
    old,identity = original.inputs()
    checkpoint = old['checkpoints']['0']
    cases = {cid:r['case'] for cid,r in old['records'].items() if r['case']['category'] in ('Clean','Background Textures')}
    assert len(cases)==40 and not set(cases)&{r['case_id'] for r in read(confirmation.SOURCE)['cases']}
    readout = frozen_readout()
    schedules = schedule(readout[1])
    diagnostic = read(canonical.PLAN)
    matches = diagnostic['first_prefix_differences_versus_order_two']
    usable = []
    for cid, clean in sorted(diagnostic['pairs'].items()):
        evidence = matches[cid]['0']
        if any(schedules[diagnostic['clean_task_by_case'][cid]].get(e) for e in evidence['matching_donor_ids']):
            usable.append((clean,cid))
    assert usable
    pilot = list(usable[0])
    paths = (*confirmation.shared_sources(), Path(__file__), HERE/'EARLY_FEEDBACK.sbatch',HERE/'early_feedback.md',
             FIT/'verified.json',FIT/'heads.json',TRAIN,PLAN,canonical.PLAN,placement.LOCK,
             placement.TERMINAL,HERE.parent/'grasp_handoff/fit/verified.json')
    write(LOCK,dict(sources={str(p):sha(p) for p in paths}, cases=cases, pilot=pilot, parent=identity,
                     checkpoint=checkpoint, arms=list(ARMS), plus_training_inputs=0))
    print('Locked early feedback development',pilot,sha(LOCK),flush=True)


def correct(packet, donor, shifts, pose, k, release, delta):
    j = min(len(packet),release-k)
    assert 0<j<=8 and np.all(packet[:j,6]==0)
    altered = packet.copy()
    for step in range(j):
        # The old packet adds wrist pose feedback to each command. Only replace its horizontal terms.
        release_shift = ramp(k+step,release,LEAD)*delta
        error = donor['pose'][k,:2]+shifts[k,:2]+release_shift-pose[:2]
        horizontal = donor['cmd'][k+step,:2]+np.clip(.25*error/.05,-.4,.4)
        change = cap(np.clip(horizontal,-1,1)-packet[step,:2],.25)
        altered[step,:2] = np.clip(packet[step,:2]+change,-1,1)
    assert np.array_equal(altered[:,2:],packet[:,2:]) and np.array_equal(altered[j:],packet[j:])
    return altered


class EarlyFeedbackPolicy(ConfirmationPolicy):
    def reset(self):
        self.correction = {}
        self.interventions = []
        return super().reset()

    def estimate(self, current, task, event):
        from research_week_20261204.two_view_layout_guard import deploy

        prior = self.priors[event['prior_key']]
        vector = state(dict(task=task,goal=event['goal'],pose=current.proprio),self.roles)
        if self.treatment=='visual':
            images = [np.asarray(Image.fromarray(x).resize((128,128),Image.Resampling.BOX))
                      for x in (current.image,current.wrist_image)]
            obs = deploy.CurrentObservation(*images,current.proprio,current.instruction)
            grid = (deploy.teacher_grid(self.ext.teacher,obs,self.ext.dino_proj) @ self.ext.dino_out
                    ).reshape(2,14,14,32).cpu().numpy()
            vector = np.r_[vector,visual_features(grid,current.proprio,prior,self.cal[current.instruction]['geometry'])]
        return prior+apply(self.heads[self.treatment],vector)

    def action(self,current,seed):
        packet = super().action(current,seed)
        if self.choice!='retrieval':
            return packet
        k = 8*(self.calls-1)
        task = self.names[current.instruction]
        events = self.schedule[task].get(self.selected['e'],{})
        in_range = [(j,event) for j,event in events.items() if event['replan']<=k<j<len(self.shifts)]
        if len(in_range)!=1:
            return packet
        release,event = in_range[0]
        stop = min(8,release-k)
        if k<4 or not np.all(self.selected['cmd'][k-4:k,6]>0) or not np.all(packet[:stop,6]==0):
            return packet
        reference = aperture(self.selected['pose'][k])
        actual = aperture(current.proprio)
        if reference<self.floor+.006 or actual<.5*(self.floor+reference):
            return packet
        if k==event['replan']:
            local = self.estimate(current,task,event)
            endpoint = self.selected['pose'][release]
            estimated = endpoint[:3]+self.shifts[release]+Rotation.from_rotvec(endpoint[3:6]).apply(local)
            target = self.target[event['receiver_index']]+event['object_relative']
            self.correction[release] = cap((target-estimated)[:2],.05)
        if release not in self.correction:
            return packet
        delta = self.correction[release]
        altered = correct(packet,self.selected,self.shifts,current.proprio,k,release,delta)
        changed = np.flatnonzero(np.any(altered!=packet,axis=1))
        if changed.size:
            self.interventions.append(dict(first=k+int(changed[0]),release=release,donor=int(self.selected['e']),
                                           translation_cm=(100*delta).tolist(),role=event['goal']))
        return altered


def run(which):
    lock = confirmation.checked(LOCK)
    original,renderer = confirmation.original,confirmation.renderer
    lock_id = sha(LOCK)
    checkpoint = lock['checkpoint']
    roles,priors,heads = frozen_readout()
    donor_schedule = schedule(priors)
    floor = load_policy()['floor']
    out = OUT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir(parents=True)
    listed = lock['pilot'] if which=='pilot' else sorted(set(lock['cases'])-set(lock['pilot']))[int(which)::4]
    with (OUT/f'{which}.lock').open('a') as guard, confirmation.live(checkpoint,out) as (alloc,base,reg):
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        policy = EarlyFeedbackPolicy(base.ext,base.coeff,base.cal,base.bank,base.names)
        policy.arm,policy.params,policy.threshold = base.arm,base.params,base.threshold
        policy.roles,policy.priors,policy.heads = roles,priors,heads
        policy.floor,policy.schedule = floor,donor_schedule
        rows = []
        with renderer.renderer(out/'renderer',policy.ext.rt.mode) as (process,pipe):
            for cid in listed:
                case = lock['cases'][cid]
                before = original.checked_group(original.RUNS/'order_0',case,lock['parent'],0,checkpoint['digest'])
                canonical = confirmation.pre_action(pipe,case,before['router']['first'])
                assert canonical==before['router']['first']
                expected = np.load(Path(before['router']['receipt']).with_name('actions.npy'),allow_pickle=False)
                for arm in ARMS:
                    policy.treatment = arm
                    dest = confirmation.condition_directory(out/cid,arm)
                    result = confirmation.run_arm(case,canonical,arm,'router',before['native']['first_packet'],policy,reg,
                                                  process,pipe,dest,lock_id,checkpoint['digest'])
                    assert result['choice']==before['router']['choice']
                    action = np.load(dest/'actions.npy',allow_pickle=False)
                    changes = [r for r in policy.interventions if r['first']<len(action)]
                    prefix = changes[0]['first'] if changes else len(expected)
                    np.testing.assert_array_equal(action[:prefix],expected[:prefix])
                    if not changes:
                        np.testing.assert_array_equal(action,expected)
                    row = dict(case=cid,task=case['task_index'],category=case['category'],arm=arm,
                               success=result['success'],original=before['router']['success'],changes=changes,
                               receipt=result['receipt'])
                    rows.append(row)
                    write(dest/'feedback.json',row)
                    print('Qualified early feedback',cid,arm,len(changes),flush=True)
    assert len(rows)==len(listed)*len(ARMS)
    write(out/'verified.json',dict(lock=lock_id,rows=rows,scope=which,plus_training_inputs=0,job=alloc['JobId']))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('scope',choices=('freeze','pilot','0','1','2','3'))
    scope = cli.parse_args().scope
    freeze() if scope=='freeze' else run(scope)
