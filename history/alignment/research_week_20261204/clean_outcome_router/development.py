"""Direct closed-loop evaluation of an admitted clean-only selector."""

import csv
import json
from pathlib import Path
import sys

from research_week_20261204.scene_retrieval_alignment import full_panel as panel

HERE = Path(__file__).resolve().parent
LOCK = HERE/'development_lock.json'


def freeze(weights, clean_validation):
    assert not LOCK.exists()
    train,check = panel.read(weights),panel.read(clean_validation)
    assert check['eligible'] and check['starts']==70 and check['weights']==panel.sha(weights)
    assert not train['plus_training_inputs'] and not check['plus_training_inputs']
    plan = panel.checked_lock()
    assert len(plan['cases'])==140
    shards = []
    for category, expected in zip(panel.CATEGORIES,(20,40,40,40),strict=True):
        cases = [c['case_id'] for c in plan['cases'] if c['category']==category]
        assert len(cases)==expected
        shards.extend(cases[i:i+20] for i in range(0,expected,20))
    assert len(shards)==7 and len(set(case for group in shards for case in group))==140
    sources = (weights,clean_validation,Path(__file__),HERE/'signals.py',HERE/'fit.py',panel.LOCK)
    panel.write(LOCK,dict(weights=str(weights),checked=str(clean_validation),cases=140,
                          shards=shards,sources={str(p):panel.sha(p) for p in sources},plus_training_inputs=0))


def contract():
    lock = panel.read(LOCK)
    assert not lock['plus_training_inputs'] and all(panel.sha(Path(p))==h for p,h in lock['sources'].items())
    assert panel.read(Path(lock['checked']))['eligible']
    return lock


def located(c):
    cid = c['case_id']
    hits = list(HERE.glob(f'development_*/{cid}/verified.json'))
    if hits:
        path, = hits
        d = panel.read(path)
        assert d['case']==cid and d['lock']==panel.sha(LOCK) and d['init']==c['start_files']['initial_sim_state.npy']
        assert all(panel.sha(path.parent/n)==h for n,h in d['assets'].items())
        return d


def run(shard):
    import multiprocessing as mp
    from tempfile import TemporaryDirectory

    import numpy as np
    import torch

    from research_week_20261204.scene_retrieval_alignment import direct as old
    from research_week_20261204.scene_visual.commands import commands
    from .fit import score
    from .signals import proposal

    lock, plan = contract(),panel.checked_lock()
    weight = panel.read(Path(lock['weights']))['models']['visual_and_action']
    assert weight['route']['enabled']
    tasks = lock['shards'][shard]
    cases = [x for x in plan['cases'] if x['case_id'] in tasks and located(x) is None]
    if not cases:
        return
    alloc = old.live_allocation()
    assert old.checked_renderer(old.CONTRACT)['identity_sha256']==panel.read(panel.BASE/'plan.json')['renderer']
    out = HERE/f"development_{alloc['JobId']}"
    out.mkdir()
    visual = panel.read(Path(plan['models']))
    camera = panel.read(Path(plan['calibration']))['camera_calibration']
    instructions = panel.read(Path(plan['names']))['instruction_map']
    banks = {}
    for task in range(10):
        split,banks[task] = old.load(task)
        assert split['names']==[v['name'] for v in visual[str(task)]]

    class Router(old.Policy):
        def __init__(self, ext):
            super().__init__(ext.rt)
            self.ext = ext

        def reset(self):
            self.choice = None
            self.decision_score = None
            self.donor = None
            return super().reset()

        def action(self, current, seed):
            k = self.calls
            if not k:
                values = (current.image,current.wrist_image,current.proprio)
                fields = ('image_sha256','wrist_sha256','proprio_sha256')
                assert dict(zip(fields,map(old.array_hash,values)),instruction=current.instruction)==self.start
                raw = panel.read(self.dest/'raw_initial_state_guard.json')['canonical_float64_sha256']
                assert raw==self.raw and old.array_hash(np.load(self.dest/'initial_sim_state.npy'))==self.physics
                native = super().action(current,seed)
                assert old.array_hash(native)==self.native_first
                t = instructions[current.instruction]
                self.donor,self.shift,first,action,picture = proposal(self.ext,current,banks[t],
                    camera[current.instruction]['geometry'],visual[str(t)],native)
                assert self.donor['e']==self.expected_donor
                self.decision_score = score(weight['readout'],dict(task=t,action=action,visual=picture),'visual_and_action')
                self.choice = 'retrieval' if self.decision_score>weight['route']['threshold'] else 'native'
                return first.astype(np.float64) if self.choice=='retrieval' else native
            if self.choice=='native' or k*8>=len(self.donor['cmd']):
                return super().action(current,seed)
            prefix = commands(self.donor,self.shift,current.proprio,k*8)
            if len(prefix)<8:
                packet = super().action(current,seed).copy()
                packet[:len(prefix)] = prefix
                return packet
            self.calls += 1
            return prefix.astype(np.float64)

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    with torch.no_grad(), TemporaryDirectory() as tmp:
        ext = old.Extractor(Path(tmp)/'runtime')
        assert ext.point['receipt']['sha256']==panel.read(panel.W/'motion_direct/lock.json')['checkpoint_sha256']
        policy = Router(ext)
        ctx = mp.get_context('spawn')
        parent,child = ctx.Pipe()
        renderer = ctx.Process(target=old.numerical_renderer,args=(child,cases[0]['suite'],str(out),ext.rt.mode))
        renderer.start()
        child.close()
        try:
            for c in cases:
                cid,ref = c['case_id'],c['reference']
                src = Path(ref['metadata']).parent
                assert all(panel.sha(src/path)==h for path,h in c['start_files'].items())
                _, lookup = panel.locate(c)
                policy.expected_donor = lookup['source']
                policy.start = panel.read(src/'first_input.json')
                policy.raw = panel.read(src/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics = old.array_hash(np.load(src/'initial_sim_state.npy'))
                policy.native_first = json.loads((src/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
                folder = out/cid
                folder.mkdir()
                policy.dest = folder
                result = old.run_trial(policy,renderer,parent,c['spec'],folder)
                assert result['status']=='completed' and result['success'] is not None
                reference_digest = (lookup['actions'] if policy.choice=='retrieval' else panel.sha(src/'actions.npy'))
                reference_success = lookup['success'] if policy.choice=='retrieval' else ref['success']
                assets = {n:panel.sha(folder/n) for n in ('actions.npy','initial_sim_state.npy','metadata.json')}
                assert assets['actions.npy']==reference_digest and int(result['success'])==int(reference_success)
                assert assets['initial_sim_state.npy']==c['start_files']['initial_sim_state.npy']
                record = dict(case=cid,category=c['category'],task=c['task_index'],choice=policy.choice,
                              score=policy.decision_score,steps=result['steps'],success=int(result['success']),
                              init=assets['initial_sim_state.npy'],assets=assets,lock=panel.sha(LOCK))
                panel.write(folder/'verified.json',record)
                print(cid,policy.choice,result['success'],flush=True)
            ext.verify()
        finally:
            if renderer.is_alive():
                parent.send(('stop',))
            parent.close()
            renderer.join(timeout=12)
            if renderer.is_alive():
                renderer.terminate()
                renderer.join()


def report():
    contract()
    plan = panel.checked_lock()
    rows = []
    for c in plan['cases']:
        row = located(c)
        if row is None:
            continue
        _, ref = panel.locate(c)
        rows.append(dict(case=row['case'],category=row['category'],task=row['task'],choice=row['choice'],
                         score=row['score'],success=row['success'],native=c['reference']['success'],retrieval=ref['success']))
    out = HERE/'development_results'
    out.mkdir(exist_ok=True)
    panel.write(out/'progress.json',dict(rows=len(rows),expected=140,lock=panel.sha(LOCK)))
    if len(rows)!=len(plan['cases']):
        return
    tables = {}
    for cat in (*panel.CATEGORIES,'OOD'):
        group = [r for r in rows if r['category']==cat or (cat=='OOD' and r['category']!='Clean')]
        tables[cat] = dict(n=len(group),**{key:sum(r[key] for r in group) for key in ('success','native','retrieval')},
                           vision_choices=sum(r['choice']=='retrieval' for r in group))
    file = out/'cases.csv'
    with file.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    panel.write(out/'verified.json',dict(tables=tables,rows=rows,csv=panel.sha(file),lock=panel.sha(LOCK),plus_training_inputs=0))
    print(tables,flush=True)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='freeze':
        freeze(*(Path(p).absolute() for p in sys.argv[2:]))
    elif mode=='report':
        report()
    else:
        run(int(mode))
