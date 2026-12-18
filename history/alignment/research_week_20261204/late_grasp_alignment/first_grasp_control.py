"""Compare two visual target refreshes before the retrieved skill's first grasp."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import softmax

from research_week_20261204.background_carry_correction.run import cap
from research_week_20261204.heldout_reporting import confirm_execution as confirm
from research_week_20261204.heldout_reporting.confirm_policy import ConfirmationPolicy
from research_week_20261204.local_grasp_likelihood.geometry import OFFSETS, predict
from research_week_20261204.scene_retrieval_alignment.direct import CurrentObservation, array_hash, teacher_grid
from research_week_20261204.scene_visual.vision import features
from . import fit as phase_fit, shared_readout as shared
from .plan import BANK, CONTACT, HERE, LEAD, RELEASE, WEEK, read, sha, write


LOCK = HERE/'first_grasp_control_execution.json'
OUT = HERE/'first_grasp_control_runs'
MODEL = HERE/'shared_GPU_7595799'
FEATURE_CONTROL = HERE/'first_phase_GPU_7595904/verified.json'
COVERAGE = WEEK/'background_carry_correction/early_feedback_archived_coverage.json'
ARMS = ('late_frozen', 'shared')
CATEGORIES = ('Clean', 'Background Textures')
SHARDS = 4


def clean_schedules(scene):
    contact_proof = read(CONTACT/'verified.json')['sources']
    records, inputs = {}, [CONTACT/'verified.json']
    for task in range(10):
        contact, = CONTACT.glob(f'CPU_*_t{task}/completed.json')
        assert sha(contact) == contact_proof[str(contact)]
        release = RELEASE/f'task_{task}'/'records.json'
        library = BANK/f'task_{task}'/'verified.json'
        data, bank = read(contact), read(library)
        archive = library.with_name('library.npz')
        assert sha(archive) == bank['bank']
        inputs.extend((contact, release, library, archive))
        assert data['task'] == task and data['original_clean_only'] and not data['new_rollouts']
        roles = {item['name']: j for j,item in enumerate(scene[str(task)]) if not item['fixed']}
        assert bank['names'] == [item['name'] for item in scene[str(task)]]
        training = set(bank['train_ids'])
        placements = defaultdict(list)
        for event in read(release)['events']:
            if event['episode'] in training and event['label'] == 'placed':
                assert event['split'] == 'train'
                placements[event['episode']].append(event)
        task_schedule = {}
        with np.load(archive,allow_pickle=False) as arrays:
            for row in data['rows']:
                eid = row['episode']
                if eid not in training or not row['labels']:
                    continue
                assert row['split'] == 'train'
                acquisition = min(r['contact_step'] for r in row['labels'])
                names = {r['target'] for r in row['labels'] if r['contact_step'] == acquisition}
                if len(names) != 1:
                    continue
                name, = names
                replan = ((acquisition-LEAD)//8)*8
                if name not in roles or replan < 8 or not placements[eid]:
                    continue
                event = min(placements[eid], key=lambda p:p['release'])
                assert event['raw_demo'] == row['raw_demo']
                opening = event['release']-1
                jaw = arrays[f'e{eid}_cmd'][:,6]
                if event['goal'][1] != name or not acquisition+16 <= opening < len(jaw):
                    continue
                if jaw[opening] >= 0 or not np.all(jaw[acquisition:opening]>0):
                    continue
                task_schedule[str(eid)] = dict(role=name,index=roles[name],replan=replan,contact=acquisition,
                                               hold=acquisition+8,release=opening)
        records[str(task)] = task_schedule
    return records, inputs


def freeze():
    assert not LOCK.exists()
    proof = read(MODEL/'verified.json')
    assert proof['plus_training_inputs'] == 0 and proof['lock'] == sha(shared.LOCK)
    assert proof['models_sha256'] == sha(MODEL/'models.json')
    scene_path = phase_fit.SCENE/'models.json'
    assert read(phase_fit.SCENE/'verified.json')['assets'][str(scene_path)] == sha(scene_path)
    schedules, inputs = clean_schedules(read(scene_path))
    original, identity = confirm.original.inputs()
    cases = {cid:r['case'] for cid,r in original['records'].items() if r['case']['category'] in CATEGORIES}
    assert len(cases) == 40 and not set(cases)&{r['case_id'] for r in read(confirm.SOURCE)['cases']}
    names_path = Path(confirm.renderer.checked_lock()['instruction_map'])
    names = read(names_path)['instruction_map']
    coverage = {r['case']:r for r in read(COVERAGE)['rows']}
    assert cases.keys() == coverage.keys()
    eligible, checkpoint = {}, original['checkpoints']['0']
    for cid, case in sorted(cases.items()):
        row = coverage[cid]
        donors = row['matched_donors']
        if row['actor'] != 'retrieval' or not donors:
            continue
        router = confirm.original.checked_group(confirm.original.RUNS/'order_0',case,identity,0,checkpoint['digest'])['router']
        task = str(names[router['first']['instruction']])
        if all(str(e) in schedules[task] for e in donors):
            eligible[cid] = donors
    pilot = [next(cid for cid in eligible if cases[cid]['category']==cat) for cat in CATEGORIES]
    paths = (*confirm.shared_sources(), *inputs, Path(__file__), HERE/'FIRST_GRASP_CONTROL.sbatch',
             HERE/'first_grasp_control_protocol.md', Path(shared.__file__), shared.LOCK, FEATURE_CONTROL,
             MODEL/'verified.json', MODEL/'models.json', scene_path, COVERAGE, names_path, confirm.SOURCE)
    write(LOCK,dict(sources={str(p):sha(p) for p in paths},cases=cases,pilot=pilot,archived_eligible=eligible,
                    clean_schedules=schedules,parent=identity,checkpoint=checkpoint,arms=list(ARMS),plus_training_inputs=0))
    print('Frozen first-grasp development',pilot,len(eligible),sum(map(len,schedules.values())),sha(LOCK),flush=True)


def smooth(u):
    t = np.clip(u,0.,1.)
    return t*t*(3.-2.*t)


def apply_xy(packet, donor, shift, live_pose, k, event, delta):
    """Change only the retrieved skill's horizontal pose correction."""
    steps = np.arange(k,k+min(len(packet),len(donor['cmd'])-k))
    r, c, h, o = (event[f] for f in ('replan','contact','hold','release'))
    active = steps[(steps>r)&(steps<o)]
    if not active.size or not np.any(delta):
        return packet
    blend = smooth((active-r)/(c-r))*(1.-smooth((active-h)/(o-h)))
    position_error = donor['pose'][k,:2]+shift[k,:2]-live_pose[:2]
    correction = np.clip(.25*(position_error+blend[:,None]*delta)/.05,-.4,.4)
    result = packet.copy()
    result[active-k,:2] = np.clip(donor['cmd'][active,:2]+correction,-1,1)
    return result


class FirstGraspPolicy(ConfirmationPolicy):
    def reset(self):
        self.initial_observation = None
        self.effect = None
        self.changed = []
        return super().reset()

    def grid(self, current):
        images = [np.asarray(Image.fromarray(x).resize((128,128),Image.Resampling.BOX))
                  for x in (current.image,current.wrist_image)]
        obs = CurrentObservation(*images,current.proprio,current.instruction)
        return (teacher_grid(self.ext.teacher,obs,self.ext.dino_proj) @ self.ext.dino_out).reshape(2,14,14,32).cpu().numpy()

    def refresh(self, current, task, event):
        role = event['index']
        item = self.coeff[task][role]
        assert item['name'] == event['role'] and not item['fixed']
        points = self.target[role]+OFFSETS
        geometry = self.cal[current.instruction]['geometry']
        first = self.initial_observation
        initial = features(self.grid(first),first.proprio,geometry,points)
        late = features(self.grid(current),current.proprio,geometry,points)
        evidence = shared.evidence(dict(current=late,difference=late-initial),item)
        if self.treatment == 'late_frozen':
            weights = softmax(evidence[:,2:4].sum(1)+np.log(shared.PRIOR))
        else:
            weights = predict(evidence,shared.PRIOR,self.shared_fit)
        estimate = weights@points
        assert np.isfinite(estimate).all()
        delta = cap((estimate-self.target[role])[:2],.03)
        refresh_input = [array_hash(x) for x in (current.image,current.wrist_image,current.proprio)]
        self.effect = dict(event,donor=int(self.selected['e']),refresh_input=refresh_input,initial_xyz=self.target[role].tolist(),
                           refreshed_xyz=estimate.tolist(),translation_cm=(100*delta).tolist())
        self.initial_observation = None

    def action(self, current, seed):
        k = 8*self.calls
        packet = super().action(current,seed)
        if self.choice != 'retrieval':
            return packet
        task = str(self.names[current.instruction])
        event = self.clean_schedules[task].get(str(self.selected['e']))
        if event is None:
            return packet
        if k == 0:
            self.initial_observation = CurrentObservation(current.image.copy(),current.wrist_image.copy(),
                                                          current.proprio.copy(),current.instruction)
        if k == event['replan']:
            self.refresh(current,task,event)
        if self.effect is None or k>=event['release']:
            return packet
        delta = np.asarray(self.effect['translation_cm'])/100
        altered = apply_xy(packet,self.selected,self.shifts,current.proprio,k,event,delta)
        assert np.array_equal(altered[:,2:],packet[:,2:])
        self.changed.extend((k+np.flatnonzero(np.any(packet!=altered,axis=1))).tolist())
        return altered


def run(scope):
    lock = confirm.checked(LOCK)
    original, renderer, identity = confirm.original, confirm.renderer, sha(LOCK)
    listed = lock['pilot'] if scope=='pilot' else sorted(set(lock['cases'])-set(lock['pilot']))[int(scope)::SHARDS]
    checkpoint = lock['checkpoint']
    output = OUT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir(parents=True)
    rows = []
    with (OUT/f'{scope}.lock').open('a') as guard, confirm.live(checkpoint,output) as (allocation,base,registration):
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        policy = FirstGraspPolicy(base.ext,base.coeff,base.cal,base.bank,base.names)
        policy.arm, policy.params, policy.threshold = base.arm,base.params,base.threshold
        policy.clean_schedules = lock['clean_schedules']
        fit = read(MODEL/'models.json')
        np.testing.assert_array_equal(fit['prior'],shared.PRIOR)
        policy.shared_fit = fit['pooled']
        with renderer.renderer(output/'renderer',policy.ext.rt.mode) as (process,pipe):
            for cid in listed:
                case = lock['cases'][cid]
                before = original.checked_group(original.RUNS/'order_0',case,lock['parent'],0,checkpoint['digest'])
                anchor = before['router']
                canonical = confirm.pre_action(pipe,case,anchor['first'])
                assert canonical == anchor['first']
                reference = np.load(Path(anchor['receipt']).with_name('actions.npy'),allow_pickle=False)
                case_rows = []
                for arm in ARMS:
                    policy.treatment = arm
                    dest = confirm.condition_directory(output/cid,arm)
                    result = confirm.run_arm(case,canonical,arm,'router',before['native']['first_packet'],policy,registration,
                                             process,pipe,dest,identity,checkpoint['digest'])
                    assert result['choice'] == anchor['choice']
                    actions = np.load(dest/'actions.npy',allow_pickle=False)
                    changed = [j for j in policy.changed if j<len(actions)]
                    if changed:
                        np.testing.assert_array_equal(actions[:changed[0]],reference[:changed[0]])
                        assert all(policy.effect['replan']<j<policy.effect['release'] for j in changed)
                        assert np.any(actions[changed[0],:2]!=reference[changed[0],:2])
                    else:
                        np.testing.assert_array_equal(actions,reference)
                    if scope=='pilot':
                        assert policy.effect is not None and changed, (cid,arm,'No executed horizontal change')
                    row = dict(case=cid,category=case['category'],task=case['task_index'],arm=arm,
                               receipt=result['receipt'],reference_receipt=anchor['receipt'],
                               success=result['success'],original=anchor['success'],choice=result['choice'],
                               effect=policy.effect,changed_commands=changed)
                    case_rows.append(row)
                    write(dest/'refresh.json',row)
                    print('Verified first-grasp refresh',cid,arm,len(changed),flush=True)
                effects = [row['effect'] for row in case_rows]
                assert all(e is None for e in effects) or all(e is not None for e in effects)
                if effects[0] is not None:
                    for key in ('donor','role','replan','contact','release','initial_xyz','refresh_input'):
                        assert effects[0][key]==effects[1][key]
                rows.extend(case_rows)
    assert len(rows) == len(listed)*len(ARMS)
    write(output/'verified.json',dict(lock=identity,rows=rows,scope=scope,plus_training_inputs=0,job=allocation['JobId']))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('scope',choices=('freeze','pilot',*(str(i) for i in range(SHARDS))))
    scope = cli.parse_args().scope
    freeze() if scope=='freeze' else run(scope)
