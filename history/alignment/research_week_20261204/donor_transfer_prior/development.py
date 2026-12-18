"""Run an admitted clean-only ranker on the unchanged exposed development panel."""

import csv
import json
from pathlib import Path
import sys
from time import perf_counter

from research_week_20261204.scene_retrieval_alignment import full_panel as panel

HERE = Path(__file__).resolve().parent
LOCK = HERE/'development_lock.json'


def freeze(weights, clean_result):
    assert not LOCK.exists()
    validation = panel.read(clean_result)
    model = panel.read(weights)
    assert validation['eligible'] and validation['weights']==panel.sha(weights)
    assert validation['coverage']['starts']==70 and not validation['plus_training_inputs']
    assert model['protocol']==panel.sha(HERE/'protocol.md') and not model['plus_training_inputs']
    d = panel.checked_lock()
    assert len(d['cases'])==140
    paths = [weights,clean_result,Path(__file__),HERE/'rank.py',HERE/'DEVELOPMENT.sbatch',panel.LOCK]
    panel.write(LOCK,dict(weights=str(weights),sources={str(p):panel.sha(p) for p in paths},
                          clean_result=str(clean_result),plus_training_inputs=0,case_count=140))


def checked_lock():
    d = panel.read(LOCK)
    assert not d['plus_training_inputs'] and all(panel.sha(Path(p))==h for p,h in d['sources'].items())
    assert panel.read(Path(d['clean_result']))['eligible']
    return d


def located(c):
    cid = c['case_id']
    paths = list(HERE.glob(f'development_*/{cid}/verified.json'))
    if paths:
        path, = paths
        row = panel.read(path)
        assert row['lock']==panel.sha(LOCK) and row['case']==cid and row['category']==c['category']
        assert row['initial']==c['start_files']['initial_sim_state.npy']
        for filename,key in (('metadata.json','metadata'),('actions.npy','actions'),('initial_sim_state.npy','initial')):
            assert panel.sha(path.parent/filename)==row[key]
        meta = panel.read(path.parent/'metadata.json')
        assert meta['status']=='completed' and meta['steps']==row['steps'] and int(meta['success'])==row['success']
        return row


def run(shard):
    import multiprocessing as mp
    from tempfile import TemporaryDirectory

    import numpy as np
    import torch

    from research_week_20261204.clean_transfer_rank.features import candidates, prepare
    from research_week_20261204.scene_registered_demo.run import choose
    from research_week_20261204.scene_retrieval_alignment import direct as original
    from research_week_20261204.scene_visual.commands import commands
    from research_week_20261204.transport_warp.control import load_annotations
    from .rank import score

    lock = checked_lock()
    d = panel.checked_lock()
    ids = d['shards'][shard]
    cases = [c for c in d['cases'] if c['case_id'] in ids and located(c) is None]
    if not cases:
        return
    alloc = original.live_allocation()
    assert original.checked_renderer(original.CONTRACT)['identity_sha256']==panel.read(panel.BASE/'plan.json')['renderer']
    state = panel.read(Path(lock['weights']))
    model = state['donor_prior']
    banks, means, annotations = {}, {}, {}
    models = panel.read(Path(d['models']))
    for task in range(10):
        proof,banks[task] = original.load(task)
        assert proof['names']==[m['name'] for m in models[str(task)]]
        assert all(b['e'] in state['train_ids'] and len(b['cmd'])>=8 for b in banks[task])
        means[task] = np.stack([b['points'] for b in banks[task]]).mean(axis=0)
        annotations[task],_ = load_annotations(task)

    class PriorPolicy(original.ApproachPolicy):
        def action(self, current, seed):
            action = super().action(current,seed)
            if self.calls != 1:
                return action
            start_time = perf_counter()
            task = self.names[current.instruction]
            choices = candidates(self.bank[task],None,self.initial_pose,self.target)
            assert choices[0]['e']==self.selected['e']==self.original_donor
            alternate = choose(self.bank[task],self.initial_pose,means[task])
            if alternate['e'] not in {b['e'] for b in choices}:
                choices.append(alternate)
            scores, offsets = {}, {}
            for donor in choices:
                e = donor['e']
                offsets[e], features = prepare(donor,self.initial_pose,self.target,annotations[task].get(e,[]))
                scores[e] = score(model,e,features)
            winner = max(choices,key=lambda b:scores[b['e']])
            self.prior_trace = dict(scores=scores,geometry_donor=self.original_donor,mean_donor=alternate['e'],choice=winner['e'])
            if self.selected['e']==winner['e']:
                self.prior_trace['rank_ms'] = 1000.*(perf_counter()-start_time)
                return action
            self.selected=winner
            self.shifts=offsets[winner['e']]
            replacement=commands(winner,self.shifts,current.proprio,0).astype(np.float64)
            assert replacement.shape==action.shape==(8,7) and self.trace[0]['native_seed'] is None
            self.trace[0]['sha']=original.array_hash(replacement)
            self.prior_trace['rank_ms'] = 1000.*(perf_counter()-start_time)
            return replacement

    out = HERE/f"development_{alloc['JobId']}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    calibration = panel.read(Path(d['calibration']))['camera_calibration']
    names = panel.read(Path(d['names']))['instruction_map']
    with torch.no_grad(), TemporaryDirectory() as tmp:
        ext = original.Extractor(Path(tmp)/'rt')
        assert ext.point['receipt']['sha256']==panel.read(panel.W/'motion_direct/lock.json')['checkpoint_sha256']
        policy = PriorPolicy(ext,models,calibration,banks,names)
        policy.arm = 'base'
        ctx = mp.get_context('spawn')
        parent,child = ctx.Pipe()
        renderer = ctx.Process(target=original.numerical_renderer,args=(child,cases[0]['suite'],str(out),ext.rt.mode))
        renderer.start()
        child.close()
        try:
            for c in cases:
                cid,ref = c['case_id'],c['reference']
                source = Path(ref['metadata']).parent
                assert all(panel.sha(source/name)==h for name,h in c['start_files'].items())
                _, prior = panel.locate(c)
                policy.original_donor = prior['source']
                policy.start = panel.read(source/'first_input.json')
                policy.raw = panel.read(source/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics = original.array_hash(np.load(source/'initial_sim_state.npy'))
                policy.first_native = json.loads((source/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
                folder = out/cid
                folder.mkdir()
                policy.dest = folder
                result = original.run_trial(policy,renderer,parent,c['spec'],folder)
                assert result['status']=='completed' and result['success'] is not None
                trace = [json.loads(line) for line in (folder/'action_trace.jsonl').read_text().splitlines()]
                actions = np.load(folder/'actions.npy',allow_pickle=False)
                assert [r['sha'] for r in policy.trace]==[r['action_sha256'] for r in trace]
                assert sum(min(r['skill_commands'],len(actions)-r['k']) for r in policy.trace)==min(len(policy.selected['cmd']),len(actions))
                record = dict(case=cid,task=c['task_index'],category=c['category'],success=int(result['success']),
                              steps=len(actions),lock=panel.sha(LOCK),choice=policy.prior_trace,
                              metadata=panel.sha(folder/'metadata.json'),actions=panel.sha(folder/'actions.npy'),
                              initial=panel.sha(folder/'initial_sim_state.npy'))
                assert record['initial']==prior['initial']
                if policy.selected['e']==policy.original_donor:
                    assert (record['success'],record['steps'],record['actions'])==(prior['success'],prior['steps'],prior['actions'])
                panel.write(folder/'verified.json',record)
                print(cid,record['success'],policy.prior_trace['choice'],flush=True)
            ext.verify()
        finally:
            if renderer.is_alive():
                parent.send(('stop',))
            parent.close()
            renderer.join(timeout=12)
            if renderer.is_alive():
                renderer.terminate()
                renderer.join()


def summarize():
    checked_lock()
    cases = panel.checked_lock()['cases']
    rows = []
    for c in cases:
        r = located(c)
        if r is None:
            continue
        _, comparison = panel.locate(c)
        rows.append(dict(case=r['case'],task=r['task'],category=r['category'],learned=r['success'],
                         geometry=comparison['success'],native=c['reference']['success'],
                         donor=r['choice']['choice'],geometry_donor=comparison['source']))
    out = HERE/'development_results'
    out.mkdir(exist_ok=True)
    panel.write(out/'progress.json',dict(scored=len(rows),expected=140,lock=panel.sha(LOCK)))
    if len(rows)!=140:
        return
    groups = {}
    for cat in (*panel.CATEGORIES,'OOD'):
        subset = [r for r in rows if r['category']==cat or (cat=='OOD' and r['category']!='Clean')]
        groups[cat] = dict(n=len(subset),**{arm:sum(r[arm] for r in subset) for arm in ('learned','geometry','native')},
                           gains=[r['case'] for r in subset if r['learned']>r['geometry']],
                           losses=[r['case'] for r in subset if r['learned']<r['geometry']])
    table = out/'cases.csv'
    with table.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    panel.write(out/'verified.json',dict(groups=groups,rows=rows,cases=panel.sha(table),lock=panel.sha(LOCK),plus_training_inputs=0))
    print(groups,flush=True)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='freeze':
        freeze(*(Path(x).absolute() for x in sys.argv[2:]))
    elif mode=='report':
        summarize()
    else:
        run(int(mode))
