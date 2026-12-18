"""Direct comparison of scheduled vision gates on the exposed development panel."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import shadow as panel
from ..later_grasp_gate import direct as later
from ..layout_support_diagnostic.closure_timing import read_bank
from ..residual_goal_readout import extract as clean
from ..scene_visual.vision import features
from .extract import HERE, LOCK as CLEAN, PACKET, schedule
from .fit import ARMS, MAX_VALIDATION_ALERTS, position


LOCK = HERE/'development_lock.json'
FIT = HERE/'clean_fit_verified.json'
TIMING = HERE/'timing_review.json'
MODELS = HERE/'heads.json'
PARENT = later.HERE/'direct_verified.json'
SHARDS = 12


def freeze():
    fit, timing, broad = read(FIT), read(TIMING), panel.checked()
    assert fit['lock']==sha(CLEAN) and fit['heads']==sha(MODELS)
    assert fit['source']==sha(HERE/'fit.py') and fit['plus_training_inputs']==fit['simulator_policy_scoring']==0
    assert timing['plus_training_inputs']==timing['new_policy_rollouts']==0 and timing['metrics']['cases']==16
    arms = []
    if fit['fit']['clean_coverage_valid']:
        assert fit['fit']['accounted_validation']==fit['episodes']['validation']
        if len(fit['fit']['arms'][ARMS[1]]['alerted_episodes'])<=MAX_VALIDATION_ALERTS:
            arms.append(ARMS[1])
        if fit['fit']['qualifies']:
            arms.append(ARMS[2])
    if not arms:
        write(HERE/'development_admission.json',dict(fit=sha(FIT),admitted=[],plus_training_inputs=0))
        return
    refs, first = read(PARENT), read(later.EARLIER)
    assert refs['lock']==sha(later.LOCK) and refs['plus_training_inputs']==0
    assert first['lock']==sha(later.first.LOCK) and first['plus_training_inputs']==0
    earlier = {r['case']:r['receipt'] for r in first['rows']}
    assert len(broad['records'])==len(refs['rows'])==len(earlier)==320
    files = [Path(__file__),HERE/'DEVELOPMENT_GPU.sbatch',HERE/'DEVELOPMENT_CPU.sbatch',HERE/'protocol.md',
             FIT,TIMING,CLEAN,MODELS,PARENT,later.EARLIER,later.LOCK,later.CALIBRATION,clean.SCENE,
             panel.PLAN,panel.RECEIPTS,Path(later.__file__),Path(later.first.__file__)]
    native = {}
    for name,digest in read(panel.RECEIPTS)['receipts'].items():
        p = Path(name)
        r = read(p)
        if r['condition']=='native':
            assert sha(p)==digest and r['case'] not in native
            native[r['case']] = p
    cases, groups = {}, [[] for _ in range(SHARDS+1)]
    retrieval = []
    for row in refs['rows']:
        cid = row['case']
        record = broad['records'][cid]
        marker = row['new_direct_receipt'] or earlier[cid]
        parent = Path(marker).with_name('verified.json') if marker else Path(record['receipt'])
        if marker:
            proof = read(Path(marker))
            assert sha(parent)==(proof.get('receipt') or proof['source'])
            files.append(Path(marker))
        else:
            assert sha(parent)==record['digest']
        r, n = read(parent), read(native[cid])
        assert r['case']==cid and r['success']==bool(row['later_grasp']) and r['first']==n['first']
        files.extend([parent, native[cid], parent.with_name('actions.npy')])
        cases[cid] = dict(case=record['case'],reference=str(parent),native=str(native[cid]),
                          choice=r['choice'],success=r['success'],category=row['category'])
        if r['choice']=='retrieval':
            retrieval.append(cid)
    assert set(cases)==set(broad['records']) and retrieval
    ordered = sorted(retrieval,key=lambda cid:(cases[cid]['case']['expected_noise_code']>=41,cases[cid]['category']!='Clean',cid))
    groups[0] = ordered[:1]
    for i,cid in enumerate(ordered[1:]):
        groups[1+i%SHARDS].append(cid)
    write(LOCK,dict(sources={str(p):sha(p) for p in files}, cases=cases, groups=groups, arms=arms,
                    checkpoint=broad['checkpoint'], plus_training_inputs=0, step_limit=520,
                    scope='All 320 previously exposed official Long development cases'))
    write(HERE/'development_admission.json',dict(fit=sha(FIT),admitted=arms,plus_training_inputs=0,lock=sha(LOCK)))
    print('Locked development cases',len(cases),'retrieval',len(retrieval),'arms',arms,flush=True)


def checked():
    plan = read(LOCK)
    assert plan['step_limit']==520 and plan['plus_training_inputs']==0
    assert all(sha(Path(p))==d for p,d in plan['sources'].items())
    return plan


class Reobserve:
    def __init__(self,policy,fallback,native,phases,models,scene,arm):
        self.policy, self.fallback, self.native = policy,fallback,native
        self.phases, self.models, self.scene, self.arm = phases,models,scene,arm
        self.fallback.reset()
        self.schedule, self.initial, self.trace = {}, {}, []
        self.switch = None

    def grid(self,current):
        from PIL import Image
        from ..scene_retrieval_alignment.direct import CurrentObservation, teacher_grid

        rgb = [np.asarray(Image.fromarray(s).resize((128,128),Image.Resampling.BOX))
               for s in (current.image,current.wrist_image)]
        obs = CurrentObservation(*rgb,current.proprio,current.instruction)
        ext = self.policy.ext
        encoded = teacher_grid(ext.teacher,obs,ext.dino_proj) @ ext.dino_out
        return encoded.reshape(2,14,14,32).cpu().numpy().astype(np.float16)

    def target(self,grid,pose,cameras,head):
        points = np.asarray(head['points'])
        return position(features(grid,pose,cameras,points),points,head)

    def __call__(self,current,seed):
        tick = PACKET*self.policy.calls
        task = str(self.policy.names.get(current.instruction))
        if self.switch is not None:
            return self.native(self.policy,current,seed)
        if not tick:
            action = self.fallback(current,seed)
            if self.policy.choice=='retrieval':
                donor = self.policy.selected
                self.schedule = schedule(donor['cmd'][:,6],self.phases[task][str(donor['e'])])
                self.old = {i['name']:i for i in self.scene[task] if not i['fixed']}
                self.current = self.old if self.arm==ARMS[1] else self.models['models'][task]
                active = {e['role'] for e in self.schedule.values()} & self.current.keys()
                if active:
                    grid = self.grid(current)
                    camera = self.policy.cal[current.instruction]['geometry']
                    self.initial = {role:self.target(grid,current.proprio,camera,self.old[role])
                                    for role in sorted(active)}
            return action
        event = self.schedule.get(tick)
        if event and event['role'] in self.initial and self.fallback.switch is None and self.fallback.early.switch is None:
            role = event['role']
            camera = self.policy.cal[current.instruction]['geometry']
            point = self.target(self.grid(current),current.proprio,camera,self.current[role])
            discrepancy = float(np.linalg.norm(point[:2]-self.initial[role][:2]))
            limit = self.models['thresholds'][self.arm]
            self.trace.append(dict(event,offset_m=discrepancy,limit_m=limit))
            if discrepancy > limit:
                self.switch = tick
                return self.native(self.policy,current,seed)
        return self.fallback(current,seed)


def trials():
    """Read verified case records, including intact partial shards from infrastructure failures."""
    evidence = {}
    for p in sorted(HERE.glob('development_GPU_*/actions.zip')):
        with ZipFile(p,'r') as archive:
            for name in archive.namelist():
                if not name.endswith('/comparison.json'):
                    continue
                row = json.loads(archive.read(name))
                key = row['case'],row['arm']
                assert row['lock']==sha(LOCK) and key not in evidence
                base = name.rsplit('/',1)[0]
                for asset,h in row['assets'].items():
                    assert hashlib.sha256(archive.read(f'{base}/{asset}')).hexdigest()==h
                evidence[key] = dict(row,archive=str(p),entry=name)
    return evidence


def run(slot):
    from ..heldout_reporting import confirm_execution as actor

    plan = checked()
    archived = trials()
    if slot:
        assert all((cid,k) in archived for cid in plan['groups'][0] for k in plan['arms'])
    bank,_,_ = read_bank()
    calib = read(later.CALIBRATION)
    floors = {t:calib['floors'][str(t)] for t in read(later.shadow.LOCK)['qualified_clean_tasks']}
    attempts = defaultdict(dict)
    for row in calib['attempts']:
        attempts[row['task']][row['episode']] = row
    scene, models, phases = read(clean.SCENE), read(MODELS), read(CLEAN)['events']
    dest = HERE/f'development_GPU_{os.environ["SLURM_JOB_ID"]}'
    dest.mkdir()
    with TemporaryDirectory(dir=os.environ.get('SLURM_TMPDIR')) as workspace:
        root = Path(workspace)
        with actor.live(plan['checkpoint'],root) as (_,policy,registration):
            native = actor.renderer.old.Policy.action
            with actor.renderer.renderer(root/'renderer',policy.ext.rt.mode) as (process,pipe):
                for cid in plan['groups'][slot]:
                    item = plan['cases'][cid]
                    assert item['choice']=='retrieval'
                    case, ref, same_start = item['case'],Path(item['reference']),Path(item['native'])
                    old = read(ref)
                    first = actor.pre_action(pipe,case,old['first'])
                    before_path = ref.with_name('actions.npy')
                    assert sha(before_path)==old['assets']['actions.npy']
                    before = np.load(before_path,allow_pickle=False)
                    for arm in plan['arms']:
                        if (cid,arm) in archived:
                            continue
                        fallback = later.LaterGuard(policy,native,bank,floors,attempts)
                        guard = Reobserve(policy,fallback,native,phases,models,scene,arm)
                        location = actor.condition_directory(root/cid,arm)
                        with patch.object(policy,'action',guard):
                            result = actor.run_arm(case,first,arm,'router',read(same_start)['first_packet'],policy,
                                                   registration,process,pipe,location,sha(LOCK),plan['checkpoint']['digest'])
                        assert result['choice']=='retrieval' and result['first']==first
                        chosen = location/'actions.npy'
                        after = np.load(chosen,allow_pickle=False)
                        if guard.switch is None:
                            np.testing.assert_array_equal(after,before)
                            assert result['success']==item['success']
                        else:
                            assert min(len(after),len(before))>guard.switch
                            np.testing.assert_array_equal(after[:guard.switch],before[:guard.switch])
                        assets = {n:sha(location/n) for n in ('actions.npy','initial_sim_state.npy','verified.json')}
                        assert all(result['assets'][n]==assets[n] for n in ('actions.npy','initial_sim_state.npy'))
                        summary = dict(lock=sha(LOCK),case=cid,arm=arm,success=result['success'],
                                       switch=guard.switch,reason=result['reason'],checks=guard.trace,assets=assets)
                        prefix = f'{cid}/{arm}'
                        with ZipFile(dest/'actions.zip','a',ZIP_DEFLATED) as archive:
                            for name in assets:
                                archive.write(location/name,f'{prefix}/{name}')
                            archive.writestr(f'{prefix}/comparison.json',json.dumps(summary))
                        print('Live pre-closure control',cid,arm,guard.switch,item['success'],result['success'],flush=True)
    write(dest/'completed.json',dict(lock=sha(LOCK),slot=slot,cases=plan['groups'][slot]))


def report():
    plan, existing = checked(), trials()
    expected = {(cid,k) for cid,item in plan['cases'].items() if item['choice']=='retrieval' for k in plan['arms']}
    assert expected==existing.keys()
    rows, summary = [], defaultdict(Counter)
    for cid,item in plan['cases'].items():
        category = item['category']
        summary[category]['cases'] += 1
        summary[category]['original'] += int(item['success'])
        outcomes = {}
        for arm in plan['arms']:
            new = existing.get((cid,arm))
            scored = new['success'] if new is not None else item['success']
            summary[category][arm] += int(scored)
            summary[category][f'{arm}_gain'] += int(scored and not item['success'])
            summary[category][f'{arm}_loss'] += int(item['success'] and not scored)
            outcomes[arm] = dict(success=scored,source=new)
        rows.append(dict(case=cid,category=category,original=item['success'],arms=outcomes))
    ood = sum((v for k,v in summary.items() if k!='Clean'),Counter())
    write(HERE/'development_verified.json',dict(lock=sha(LOCK),rows=rows,categories=summary,ood=ood,
                                                 direct=len(existing),plus_training_inputs=0))
    print('Exposed development closed-loop',dict(summary), 'OOD',dict(ood),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run','report'))
    cli.add_argument('slot',type=int,nargs='?')
    args = cli.parse_args()
    if args.mode=='run':
        run(args.slot)
    else:
        {'freeze':freeze,'report':report}[args.mode]()
