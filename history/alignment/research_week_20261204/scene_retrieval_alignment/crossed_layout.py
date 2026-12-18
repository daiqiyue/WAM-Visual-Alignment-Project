"""Cross the donor and execution geometry on frozen discordant cases."""

import csv
import json
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import direct as original
from . import full_panel as panel
from . import mean_control
from research_week_20261204.scene_registered_demo.run import choose,displacement
from research_week_20261204.scene_visual.commands import commands

HERE = panel.HERE
LOCK = HERE/'crossed_layout_lock.json'
BASE = HERE/'mean_control_results/verified.json'
DIAG = HERE/'mean_only_physics_7579524/verified.json'
ARMS = ('visual_donor_mean_layout','mean_donor_visual_layout')
TASKS = (4,6,8)


class CrossedPolicy(original.ApproachPolicy):
    def action(self,current,seed):
        rules = super().action(current,seed)
        if self.calls!=1:
            return rules
        case_task = self.names[current.instruction]
        visual = self.target
        mean = np.asarray([m['mean'] for m in self.coeff[str(case_task)]])
        mean_donor = choose(self.bank[case_task],self.initial_pose,mean)
        assert self.selected['e']==self.reference_donors['visual'] and mean_donor['e']==self.reference_donors['mean']
        if self.condition==ARMS[0]:
            self.target = mean
        else:
            assert self.condition==ARMS[1]
            self.selected = mean_donor
        ref = self.selected['pose'][:,:3]
        self.shifts = displacement(ref,np.vstack([ref[0],self.selected['points']]),
                                   np.vstack([self.initial_pose[:3],self.target]))
        first = commands(self.selected,self.shifts,current.proprio,0).astype(np.float64)
        assert first.shape==(8,7) and self.trace[0]['native_seed'] is None
        self.trace[0]['sha'] = original.array_hash(first)
        return first


def freeze():
    assert not LOCK.exists()
    old = panel.checked_lock()
    misses = set(panel.read(BASE)['tables']['OOD']['vision_vs_mean']['losses'])
    diagnosis = panel.read(DIAG)
    assert len(misses)==9 and misses=={r['case'] for r in diagnosis['rows']}
    selected = {(r['task_index'],r['spec']['init_state_id']) for r in old['cases'] if r['case_id'] in misses}
    matched = [r for r in old['cases'] if r['case_id'] in misses or
               (r['suite']=='clean' and (r['task_index'],r['spec']['init_state_id']) in selected)]
    assert len(matched)==12 and len(selected)==3
    files = [Path(__file__), HERE/'crossed_layout_protocol.md', HERE/'CROSSED_LAYOUT.sbatch',
             panel.LOCK,BASE,DIAG, HERE/'direct.py',mean_control.LOCK]
    panel.write(LOCK,dict(cases=[r['case_id'] for r in matched],arms=ARMS,
                           sources={str(p):panel.sha(p) for p in files},plus_training_inputs=0))
    print('sealed diagnosis',len(matched),panel.sha(LOCK),flush=True)


def checked():
    lock = panel.read(LOCK)
    assert lock['plus_training_inputs']==0 and tuple(lock['arms'])==ARMS
    assert all(panel.sha(Path(p))==h for p,h in lock['sources'].items())
    return lock


def existing(cid, arm):
    p = list(HERE.glob(f'crossed_run_*/{cid}/{arm}/verified.json'))
    if not p:
        return None
    p, = p
    record = panel.read(p)
    assert record['lock']==panel.sha(LOCK) and record['case']==cid and record['arm']==arm
    for key,name in [('actions','actions.npy'),('metadata','metadata.json'),('initial','initial_sim_state.npy')]:
        assert panel.sha(p.parent/name)==record[key]
    return record,p.parent


@torch.no_grad()
def run(task):
    lock = checked()
    db = panel.checked_lock()
    cases = [r for r in db['cases'] if r['case_id'] in lock['cases'] and r['task_index']==task]
    assert len(cases)=={4:3,6:2,8:7}[task]
    alloc = original.live_allocation()
    assert original.checked_renderer(original.CONTRACT)['identity_sha256']==panel.read(panel.BASE/'plan.json')['renderer']
    out = HERE/f"crossed_run_{alloc['JobId']}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    models = panel.read(Path(db['models']))
    calibration = panel.read(Path(db['calibration']))['camera_calibration']
    names = panel.read(Path(db['names']))['instruction_map']
    task_banks = {k:original.load(k) for k in range(10)}
    assert all(cfg['names']==[x['name'] for x in models[str(t)]] for t,(cfg,_) in task_banks.items())
    bank = {k:v[1] for k,v in task_banks.items()}
    completed = []
    with TemporaryDirectory() as tmp:
        ext = original.Extractor(Path(tmp)/'rt')
        assert ext.point['receipt']['sha256']==panel.read(panel.W/'motion_direct/lock.json')['checkpoint_sha256']
        policy = CrossedPolicy(ext,models,calibration,bank,names)
        policy.arm = 'base'
        for suite in ('clean','plus'):
            ctx = mp.get_context('spawn')
            parent,child = ctx.Pipe()
            proc = ctx.Process(target=original.numerical_renderer,args=(child,suite,str(out/suite),ext.rt.mode))
            (out/suite).mkdir()
            proc.start()
            child.close()
            try:
                for c in [item for item in cases if item['suite']==suite]:
                    cid, ref = c['case_id'], c['reference']
                    previous = Path(ref['metadata']).parent
                    assert all(panel.sha(previous/name)==h for name,h in c['start_files'].items())
                    _, visual = panel.locate(c)
                    _, mean = mean_control.verified(c)
                    assert visual['initial']==mean['initial']==c['start_files']['initial_sim_state.npy']
                    policy.reference_donors = dict(visual=visual['source'],mean=mean['source'])
                    policy.start = panel.read(previous/'first_input.json')
                    policy.raw = panel.read(previous/'raw_initial_state_guard.json')['canonical_float64_sha256']
                    policy.physics = original.array_hash(np.load(previous/'initial_sim_state.npy'))
                    policy.first_native = json.loads((previous/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
                    for arm in ARMS:
                        if existing(cid,arm) is not None:
                            continue
                        folder = out/cid/arm
                        folder.mkdir(parents=True)
                        policy.dest = folder
                        policy.condition = arm
                        res = original.run_trial(policy,proc,parent,c['spec'],folder)
                        assert res['status']=='completed' and res['success'] is not None
                        actions = np.load(folder/'actions.npy',allow_pickle=False)
                        trace = [json.loads(l) for l in (folder/'action_trace.jsonl').read_text().splitlines()]
                        assert [x['sha'] for x in policy.trace]==[x['action_sha256'] for x in trace]
                        row = dict(case=cid,arm=arm,task=task,suite=suite, donor=policy.selected['e'],
                                   success=int(res['success']),steps=len(actions),
                                   initial=panel.sha(folder/'initial_sim_state.npy'),
                                   actions=panel.sha(folder/'actions.npy'),metadata=panel.sha(folder/'metadata.json'),
                                   lock=panel.sha(LOCK))
                        assert row['initial']==visual['initial'] and row['donor']==policy.reference_donors[
                            'visual' if arm==ARMS[0] else 'mean']
                        panel.write(folder/'verified.json',row)
                        completed.append(row)
                        print(cid,arm,row['success'],flush=True)
            finally:
                if proc.is_alive():
                    parent.send(('stop',))
                parent.close()
                proc.join(timeout=12)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
        ext.verify()
    panel.write(out/'completed.json',dict(rows=completed,lock=panel.sha(LOCK)))


def summarize():
    lock = checked()
    cases = {r['case_id']:r for r in panel.checked_lock()['cases']}
    rows,assets = [],{}
    for cid in lock['cases']:
        c = cases[cid]
        _, vis = panel.locate(c)
        _, mean = mean_control.verified(c)
        x = dict(case=cid,task=c['task_index'],suite=c['suite'],image=vis['success'],mean=mean['success'])
        for a in ARMS:
            doc, folder = existing(cid,a)
            x[a] = doc['success']
            assets[str(folder/'actions.npy')] = doc['actions']
        rows.append(x)
    assert len(rows)==12 and len(assets)==24
    out = HERE/'crossed_layout_results'
    out.mkdir(exist_ok=True)
    counts = {}
    for suite in ('clean','plus'):
        subset = [r for r in rows if r['suite']==suite]
        counts[suite] = dict(n=len(subset), **{a:sum(r[a] for r in subset) for a in ('image','mean',*ARMS)})
    csv_file = out/'cases.csv'
    with csv_file.open('w',newline='') as f:
        table = csv.DictWriter(f,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    panel.write(out/'verified.json',dict(rows=rows,counts=counts,assets=assets, csv=panel.sha(csv_file),
                                         lock=panel.sha(LOCK),unseen_test_inputs=0,plus_training_inputs=0))
    print(counts,flush=True)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='freeze':
        freeze()
    elif mode=='summary':
        summarize()
    else:
        run(int(mode))
