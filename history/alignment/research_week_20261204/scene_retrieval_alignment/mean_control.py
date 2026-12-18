"""Run an exact no-image-layout control alongside the frozen breadth evaluation."""

import csv
import json
from pathlib import Path
import sys

from . import full_panel as panel

HERE = panel.HERE
LOCK = HERE/'mean_control_lock.json'
ARMS = ('native', 'mean', 'retrieval')


def freeze():
    assert not LOCK.exists()
    old = panel.checked_lock()
    result = HERE/'full_panel_results/verified.json'
    assert len(panel.read(result)['rows']) == 140
    cases = []
    for category in panel.CATEGORIES:
        subset = [r['case_id'] for r in old['cases'] if r['category'] == category]
        cases.extend(subset[i:i+20] for i in range(0,len(subset),20))
    assert len(cases)==7 and all(len(subset)==20 for subset in cases)
    sources = [Path(__file__), HERE/'mean_control_protocol.md', HERE/'MEAN_CONTROL.sbatch',
               panel.LOCK, result, panel.W/'scene_visual/direct.py', panel.W/'scene_visual/vision.py',
               panel.W/'scene_visual/commands.py', HERE/'direct.py']
    panel.write(LOCK, dict(shards=cases, sources={str(p):panel.sha(p) for p in sources},
                           plus_training_inputs=0, note='Supplemental exposed development mechanism control'))
    print('Locked mean control', panel.sha(LOCK), flush=True)


def checked():
    lock = panel.read(LOCK)
    assert lock['plus_training_inputs']==0
    assert all(panel.sha(Path(p))==h for p,h in lock['sources'].items())
    return lock


def verified(case):
    cid = case['case_id']
    paths = list(HERE.glob(f'mean_run_*/{cid}/verified.json'))
    if not paths:
        return None
    path, = paths
    row = panel.read(path)
    assert row['case']==cid and row['arm']=='mean' and row['lock']==panel.sha(LOCK)
    assert row['category']==case['category'] and row['anchor']==case['reference']['metadata_sha256']
    for filename,key in [('actions.npy','actions'),('initial_sim_state.npy','initial'),('metadata.json','metadata')]:
        assert panel.sha(path.parent/filename)==row[key]
    m = panel.read(path.parent/'metadata.json')
    assert m['status']=='completed' and m['steps']==row['steps'] and int(m['success'])==row['success']
    assert row['initial']==case['start_files']['initial_sim_state.npy']
    return path,row


def run(index):
    import multiprocessing as mp
    from tempfile import TemporaryDirectory

    import numpy as np
    import torch

    from research_week_20261204.scene_visual import direct as evaluator

    design = checked()
    original = panel.checked_lock()
    by_id = {r['case_id']:r for r in original['cases']}
    cases = [by_id[c] for c in design['shards'][index] if verified(by_id[c]) is None]
    if not cases:
        return
    alloc = evaluator.live_allocation()
    out = HERE/f"mean_run_{alloc['JobId']}"
    out.mkdir()
    assert evaluator.checked_renderer(evaluator.CONTRACT)['identity_sha256']==panel.read(panel.BASE/'plan.json')['renderer']
    models = panel.read(Path(original['models']))
    calibration = panel.read(Path(original['calibration']))['camera_calibration']
    names = panel.read(Path(original['names']))['instruction_map']
    bank = {}
    for task in range(10):
        config, bank[task] = evaluator.load(task)
        assert config['names']==[m['name'] for m in models[str(task)]]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    with torch.no_grad(), TemporaryDirectory() as tmp:
        ext = evaluator.Extractor(Path(tmp)/'rt')
        assert ext.point['receipt']['sha256']==panel.read(panel.W/'motion_direct/lock.json')['checkpoint_sha256']
        policy = evaluator.ApproachPolicy(ext,models,calibration,bank,names)
        policy.arm = 'mean'
        ctx = mp.get_context('spawn')
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=evaluator.numerical_renderer,
                           args=(child, cases[0]['suite'], str(out), ext.rt.mode))
        proc.start()
        child.close()
        try:
            for c in cases:
                cid, ref = c['case_id'], c['reference']
                previous = Path(ref['metadata']).parent
                assert all(panel.sha(previous/name)==h for name,h in c['start_files'].items())
                policy.start = panel.read(previous/'first_input.json')
                policy.raw = panel.read(previous/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics = evaluator.array_hash(np.load(previous/'initial_sim_state.npy'))
                policy.first_native = json.loads((previous/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
                folder = out/cid
                folder.mkdir()
                policy.dest = folder
                result = evaluator.run_trial(policy,proc,parent,c['spec'],folder)
                assert result['status']=='completed' and result['success'] is not None
                current = folder/'actions.npy'
                actions = np.load(current,allow_pickle=False)
                trace = [json.loads(record) for record in (folder/'action_trace.jsonl').read_text().splitlines()]
                assert [x['sha'] for x in policy.trace]==[x['action_sha256'] for x in trace]
                task = names[policy.start['instruction']]
                np.testing.assert_array_equal(policy.target,np.array([m['mean'] for m in models[str(task)]]))
                horizon = len(policy.selected['cmd'])
                assert sum(min(x['skill_commands'],len(actions)-x['k']) for x in policy.trace)==min(horizon,len(actions))
                row = dict(case=cid, category=c['category'], arm='mean', task=c['task_index'],
                           success=int(result['success']), steps=len(actions), horizon=horizon, source=policy.selected['e'],
                           initial=panel.sha(folder/'initial_sim_state.npy'), actions=panel.sha(current),
                           metadata=panel.sha(folder/'metadata.json'), lock=panel.sha(LOCK), anchor=ref['metadata_sha256'])
                assert row['initial']==c['start_files']['initial_sim_state.npy']
                panel.write(folder/'verified.json',row)
                print('verified mean',cid,row['success'],flush=True)
            ext.verify()
        finally:
            if proc.is_alive():
                parent.send(('stop',))
            parent.close()
            proc.join(timeout=12)
            if proc.is_alive():
                proc.terminate()
                proc.join()
    panel.write(out/'completed.json',dict(shard=index,lock=panel.sha(LOCK),cases=[c['case_id'] for c in cases]))


def report(archive=False):
    checked()
    original = panel.checked_lock()
    out = HERE/'mean_control_results'
    out.mkdir(exist_ok=True)
    rows, assets, missing = [], {}, []
    for case in original['cases']:
        newest = verified(case)
        if newest is None:
            missing.append(case['case_id'])
            continue
        path, sample = newest
        reference, vision = panel.locate(case)
        assert sample['initial']==vision['initial']
        assets[str(path.parent/'actions.npy')] = sample['actions']
        rows.append(dict(case=case['case_id'],task=case['task_index'],category=case['category'],
                         native=int(case['reference']['success']),mean=sample['success'],retrieval=vision['success'],
                         mean_donor=sample['source'],visual_donor=vision['source'],evidence=str(path),
                         visual_evidence=str(reference)))
    tables = {}
    for category in (*panel.CATEGORIES,'OOD'):
        subset = [r for r in rows if r['category']==category or (category=='OOD' and r['category']!='Clean')]
        tables[category] = dict(n=len(subset), **{a:sum(r[a] for r in subset) for a in ARMS})
        tables[category]['vision_vs_mean'] = dict(
            wins=[r['case'] for r in subset if r['retrieval']>r['mean']],
            losses=[r['case'] for r in subset if r['retrieval']<r['mean']])
    panel.write(out/'progress.json',dict(verified=len(rows),missing=missing,tables=tables))
    if missing:
        print('Verified mean',len(rows),'of 140',flush=True)
        assert not archive
        return
    assert len(rows)==140
    table_path = out/'cases.csv'
    with table_path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    doc = out/'verified.json'
    panel.write(doc,dict(rows=rows, tables=tables, assets=assets, lock=panel.sha(LOCK),
                         plus_training_inputs=0, csv=panel.sha(table_path)))
    print('Completed mean control',json.dumps(tables),flush=True)
    if archive:
        from research_week_20261204.grasp_handoff.archive import publish

        for file in (doc,table_path):
            assets[str(file)] = panel.sha(file)
        publish(HERE,assets,'scene_mean_breadth_dec05','mean_control_shared_receipt.json')


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='freeze':
        freeze()
    elif mode in ('report','archive'):
        report(mode=='archive')
    else:
        run(int(mode))
