"""Run the appearance-routed policy at all locked development starts."""

import csv
import json
from pathlib import Path
import sys

from research_week_20261204.scene_retrieval_alignment import full_panel as panel

HERE=Path(__file__).resolve().parent
LOCK=HERE/'development_lock.json'


def freeze(fitdir):
    assert not LOCK.exists()
    weights,check=fitdir/'weights.json',fitdir/'verified.json'
    data,verified=panel.read(weights),panel.read(check)
    assert data['clean_train']==308 and verified['heldout_clean']==70 and verified['eligible']
    assert verified['weights']==panel.sha(weights) and data['code']==panel.sha(HERE/'appearance.py')
    assert not data['plus_training_inputs'] and not verified['plus_training_inputs']
    plan=panel.checked_lock()
    groups=[]
    for cat,expected in zip(panel.CATEGORIES,(20,40,40,40),strict=True):
        cases=[x['case_id'] for x in plan['cases'] if x['category']==cat]
        assert len(cases)==expected
        groups.extend(cases[i:i+20] for i in range(0,expected,20))
    assert len(groups)==7 and len({c for g in groups for c in g})==140
    sources=(weights,check,Path(__file__),HERE/'appearance.py',HERE/'protocol.md',panel.LOCK)
    panel.write(LOCK,dict(weights=str(weights),validation=str(check),shards=groups,sources={str(p):panel.sha(p) for p in sources},plus_training_inputs=0))


def contract():
    lock=panel.read(LOCK)
    assert not lock['plus_training_inputs'] and all(panel.sha(Path(p))==h for p,h in lock['sources'].items())
    assert panel.read(Path(lock['validation']))['eligible']
    return lock


def located(c):
    hits=list(HERE.glob(f"development_*/{c['case_id']}/verified.json"))
    if hits:
        path,=hits
        d=panel.read(path)
        assert d['case']==c['case_id'] and d['lock']==panel.sha(LOCK) and d['category']==c['category']
        assert d['assets']['initial_sim_state.npy']==c['start_files']['initial_sim_state.npy']
        assert all(panel.sha(path.parent/n)==h for n,h in d['assets'].items())
        return d


def run(shard):
    import multiprocessing as mp
    from tempfile import TemporaryDirectory

    import numpy as np
    import torch

    from research_week_20261204.scene_retrieval_alignment import direct as old
    from .appearance import evaluate, pack

    lock,plan=contract(),panel.checked_lock()
    target_ids=set(lock['shards'][shard])
    cases=[c for c in plan['cases'] if c['case_id'] in target_ids and located(c) is None]
    if not cases:
        return
    alloc=old.live_allocation()
    assert old.checked_renderer(old.CONTRACT)['identity_sha256']==panel.read(panel.BASE/'plan.json')['renderer']
    out=HERE/f"development_{alloc['JobId']}"
    out.mkdir()
    state=panel.read(Path(lock['weights']))
    params={k:pack(v) for k,v in state['models'].items()}
    visual=panel.read(Path(plan['models']))
    cameras=panel.read(Path(plan['calibration']))['camera_calibration']
    names=panel.read(Path(plan['names']))['instruction_map']
    banks={}
    for task in range(10):
        split,banks[task]=old.load(task)
        assert split['names']==[v['name'] for v in visual[str(task)]]

    class Router(old.ApproachPolicy):
        def reset(self):
            self.choice=None
            self.decision_score=None
            return super().reset()

        def action(self,current,seed):
            k=self.calls
            if not k:
                values=(current.image,current.wrist_image,current.proprio)
                fields=('image_sha256','wrist_sha256','proprio_sha256')
                assert dict(zip(fields,map(old.array_hash,values)),instruction=current.instruction)==self.start
                assert old.array_hash(np.load(self.dest/'initial_sim_state.npy'))==self.physics
                assert panel.read(self.dest/'raw_initial_state_guard.json')['canonical_float64_sha256']==self.raw
                self.decision_score=evaluate(values[:2],params[str(self.names[current.instruction])])
                self.choice='retrieval' if self.decision_score>state['threshold'] else 'native'
                print('route',self.dest.name,self.choice,f'{self.decision_score:.6f}',flush=True)
            if self.choice=='retrieval':
                return super().action(current,seed)
            assert self.choice=='native'
            result=old.Policy.action(self,current,seed)
            if not k:
                assert old.array_hash(result)==self.first_native
            return result

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    with torch.no_grad(),TemporaryDirectory() as tmp:
        ext=old.Extractor(Path(tmp)/'runtime')
        assert ext.point['receipt']['sha256']==panel.read(panel.W/'motion_direct/lock.json')['checkpoint_sha256']
        policy=Router(ext,visual,cameras,banks,names)
        policy.arm='base'
        ctx=mp.get_context('spawn')
        parent,child=ctx.Pipe()
        renderer=ctx.Process(target=old.numerical_renderer,args=(child,cases[0]['suite'],str(out),ext.rt.mode))
        renderer.start()
        child.close()
        try:
            for c in cases:
                cid,ref=c['case_id'],c['reference']
                src=Path(ref['metadata']).parent
                assert all(panel.sha(src/p)==h for p,h in c['start_files'].items())
                _,ret=panel.locate(c)
                policy.start=panel.read(src/'first_input.json')
                policy.raw=panel.read(src/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics=old.array_hash(np.load(src/'initial_sim_state.npy'))
                policy.first_native=json.loads((src/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
                folder=out/cid
                folder.mkdir()
                policy.dest=folder
                result=old.run_trial(policy,renderer,parent,c['spec'],folder)
                assert result['status']=='completed' and result['success'] is not None
                assets={n:panel.sha(folder/n) for n in ('initial_sim_state.npy','actions.npy','metadata.json')}
                if policy.choice=='retrieval':
                    assert policy.selected['e']==ret['source']
                    expected_action,expected_success=ret['actions'],ret['success']
                else:
                    expected_action,expected_success=ref['executed_action_array_sha256'],ref['success']
                assert assets['actions.npy']==expected_action and int(result['success'])==int(expected_success)
                assert assets['initial_sim_state.npy']==c['start_files']['initial_sim_state.npy']
                panel.write(folder/'verified.json',dict(case=cid,category=c['category'],task=c['task_index'],choice=policy.choice,
                    score=policy.decision_score,success=int(result['success']),steps=result['steps'],assets=assets,lock=panel.sha(LOCK)))
                print('verified',cid,policy.choice,result['success'],flush=True)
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
    plan=panel.checked_lock()
    rows=[]
    for c in plan['cases']:
        row=located(c)
        if row is None:
            continue
        _,ret=panel.locate(c)
        rows.append(dict(case=row['case'],category=row['category'],task=row['task'],choice=row['choice'],
                         score=row['score'],success=row['success'],native=int(c['reference']['success']),retrieval=int(ret['success'])))
    out=HERE/'development_results'
    out.mkdir(exist_ok=True)
    panel.write(out/'progress.json',dict(verified=len(rows),expected=140,lock=panel.sha(LOCK)))
    if len(rows)!=140:
        print(f'Verified {len(rows)}/140',flush=True)
        return
    tables={}
    for cat in (*panel.CATEGORIES,'OOD'):
        group=[r for r in rows if r['category']==cat or (cat=='OOD' and r['category']!='Clean')]
        tables[cat]=dict(n=len(group),**{k:sum(r[k] for r in group) for k in ('success','native','retrieval')},
                         routed_retrieval=sum(r['choice']=='retrieval' for r in group),
                         paired_wins=sum(r['success']>r['native'] for r in group),paired_losses=sum(r['success']<r['native'] for r in group))
    file=out/'cases.csv'
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    panel.write(out/'verified.json',dict(tables=tables,rows=rows,csv=panel.sha(file),lock=panel.sha(LOCK),plus_training_inputs=0))
    print(tables,flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze':
        freeze(Path(sys.argv[2]).absolute())
    elif mode=='report':
        report()
    else:
        run(int(mode))
