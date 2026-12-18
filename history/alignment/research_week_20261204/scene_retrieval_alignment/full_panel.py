"""Freeze, execute, and audit a breadth check of the existing retrieval policy."""

import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
W = HERE.parent
ALIGN = W.parent
BASE = ALIGN/'v184_query_free_wrist_policy/development'
PROTOCOL = ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json'
LOCK = HERE/'full_panel_lock.json'
CATEGORIES = ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def verify_cell(path, case, fresh):
    cell = read(path)
    assert cell['case'] == case['case_id'] and cell['arm'] == 'base'
    assert cell['anchor'] == case['reference']['metadata_sha256']
    assert cell['category'] == case['category'] and cell['task'] == case['task_index']
    for name, key in [('metadata.json', 'metadata'), ('actions.npy', 'actions'),
                      ('initial_sim_state.npy', 'initial')]:
        assert sha(path.parent/name) == cell[key]
    meta = read(path.parent/'metadata.json')
    assert meta['status'] == 'completed' and meta['steps'] == cell['steps']
    assert int(meta['success']) == cell['success']
    assert cell['initial'] == sha(Path(case['reference']['metadata']).parent/'initial_sim_state.npy')
    if fresh:
        assert cell['lock'] == sha(LOCK)
    return cell


def freeze():
    assert not LOCK.exists()
    old = {}
    old_lock = HERE/'development_lock.json'
    for folder in sorted(HERE.glob('direct_*')):
        completed = folder/'completed.json'
        if completed.exists():
            proof = read(completed)
            assert proof['lock'] == sha(old_lock)
            for row in proof['rows']:
                if row['arm'] == 'base':
                    prior = folder/'base'/row['case']/'verified.json'
                    assert row['case'] not in old and read(prior) == row
                    old[row['case']] = prior
    native = {r['case_id']: r for r in read(BASE/'summary.json')['rows']
              if r['arm'] == 'query_free_wrist_alignment'}
    assert len(old) == 40 and len(native) == 140
    models, = (W/'scene_visual').glob('GPU_*/models.json')
    calib = ALIGN/'v142_projected_grasp/completed.json'
    names = W/'motion_direct/clean_motion_weights.json'
    previous_policy_lock = read(old_lock)
    assert all(sha(Path(p)) == h for p,h in previous_policy_lock['sources'].items())
    assert sha(models) == read(models.with_name('verified.json'))['assets'][str(models)]
    paths = [Path(__file__), HERE/'FULL_PANEL.sbatch', HERE/'full_panel_protocol.md', PROTOCOL,
             BASE/'summary.json', BASE/'plan.json', old_lock, HERE/'direct.py', HERE/'rank.py',
             W/'motion_direct/lock.json', models, models.with_name('verified.json'), calib, names]
    cases = []
    for specification in read(PROTOCOL)['cases']:
        cid = specification['case_id']
        row = native[cid]
        spec = specification['spec']
        assert ('previously exposed development' in specification['exposure']
                and 'never unseenfinal' in specification['exposure'])
        assert (spec['base_task_name'], spec['init_state_id'], spec['policy_seed']) == (
            row['task'], row['init_state_id'], row['policy_seed'])
        assert row['suite'] == specification['suite'] and spec['policy_seed'] == 7
        assert sha(Path(specification['canonical_start_reference'])) == specification['canonical_reference_sha256']
        ref = Path(row['metadata']).parent
        assert sha(ref/'metadata.json') == row['metadata_sha256']
        assert sha(ref/'actions.npy') == row['executed_action_array_sha256']
        checks = [ref/p for p in ('first_input.json', 'raw_initial_state_guard.json',
                                  'initial_sim_state.npy', 'action_trace.jsonl')]
        case = dict(specification, reference=row, start_files={p.name: sha(p) for p in checks})
        if cid in old:
            p = old[cid]
            verify_cell(p, case, False)
            case.update(reuse=str(p), reused_sha=sha(p))
        cases.append(case)
    shards = []
    for cat, expected in zip(CATEGORIES, (20, 40, 40, 40)):
        selected = [c for c in cases if c['category'] == cat]
        assert len(selected) == expected
        pending = [c['case_id'] for c in selected if 'reuse' not in c]
        assert len(pending) == expected-10
        count = 10 if cat == 'Clean' else 15
        shards.extend(pending[i:i+count] for i in range(0, len(pending), count))
    assert len(shards) == 7 and sum(map(len, shards)) == 100
    write(LOCK, dict(cases=cases, shards=shards, models=str(models), calibration=str(calib),
                     names=str(names), sources={str(p):sha(p) for p in paths}, plus_training_inputs=0,
                     scope='Previously exposed 20 clean and 120 visual Plus development cases'))
    print('Locked', len(cases), 'cases, 40 reusable, shards', list(map(len, shards)), sha(LOCK), flush=True)


def checked_lock():
    lock = read(LOCK)
    assert lock['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == d for p,d in lock['sources'].items())
    return lock


def locate(case):
    if 'reuse' in case:
        path = Path(case['reuse'])
        assert sha(path) == case['reused_sha']
        return path, verify_cell(path, case, False)
    cid = case['case_id']
    paths = list(HERE.glob(f'full_run_*/{cid}/verified.json'))
    if not paths:
        return None
    assert len(paths) == 1
    return paths[0], verify_cell(paths[0], case, True)


def run(index):
    import multiprocessing as mp
    from tempfile import TemporaryDirectory
    import numpy as np
    import torch
    from . import direct as original

    lock = checked_lock()
    by_id = {c['case_id']: c for c in lock['cases']}
    selected = [by_id[c] for c in lock['shards'][index]]
    cases = [c for c in selected if locate(c) is None]
    if not cases:
        print('Every case in shard already verified', index, flush=True)
        return
    alloc = original.live_allocation()
    assert original.checked_renderer(original.CONTRACT)['identity_sha256'] == read(BASE/'plan.json')['renderer']
    out = HERE/f"full_run_{alloc['JobId']}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    models = read(Path(lock['models']))
    bank = {}
    for task in range(10):
        proof, bank[task] = original.load(task)
        assert proof['names'] == [item['name'] for item in models[str(task)]]
    with torch.no_grad(), TemporaryDirectory() as temp:
        ext = original.Extractor(Path(temp)/'rt')
        assert ext.point['receipt']['sha256'] == read(W/'motion_direct/lock.json')['checkpoint_sha256']
        calibration = read(Path(lock['calibration']))['camera_calibration']
        names = read(Path(lock['names']))['instruction_map']
        policy = original.ApproachPolicy(ext, models, calibration, bank, names)
        policy.arm = 'base'
        ctx = mp.get_context('spawn')
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=original.numerical_renderer,
                           args=(child, cases[0]['suite'], str(out), ext.rt.mode))
        proc.start()
        child.close()
        try:
            for case in cases:
                cid, ref = case['case_id'], case['reference']
                old = Path(ref['metadata']).parent
                assert all(sha(old/name) == h for name,h in case['start_files'].items())
                policy.start = read(old/'first_input.json')
                policy.raw = read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics = original.array_hash(np.load(old/'initial_sim_state.npy'))
                policy.first_native = json.loads((old/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
                folder = out/cid
                folder.mkdir()
                policy.dest = folder
                result = original.run_trial(policy, proc, parent, case['spec'], folder)
                assert result['status'] == 'completed' and result['success'] is not None
                actions = np.load(folder/'actions.npy')
                trace = [json.loads(line) for line in (folder/'action_trace.jsonl').read_text().splitlines()]
                assert [q['sha'] for q in policy.trace] == [q['action_sha256'] for q in trace]
                horizon = len(policy.selected['cmd'])
                assert sum(min(q['skill_commands'], len(actions)-q['k'])
                           for q in policy.trace) == min(horizon, len(actions))
                row = dict(case=cid, task=case['task_index'], arm='base', category=case['category'],
                           source=policy.selected['e'], horizon=horizon, steps=len(actions), loc_ms=policy.loc_ms,
                           success=int(result['success']), native=int(ref['success']),
                           anchor=ref['metadata_sha256'], lock=sha(LOCK), metadata=sha(folder/'metadata.json'),
                           initial=sha(folder/'initial_sim_state.npy'), actions=sha(folder/'actions.npy'))
                assert row['initial'] == sha(old/'initial_sim_state.npy')
                write(folder/'verified.json', row)
                print('verified', cid, row['success'], flush=True)
            ext.verify()
        finally:
            if proc.is_alive():
                parent.send(('stop',))
            parent.close()
            proc.join(timeout=12)
            if proc.is_alive():
                proc.terminate()
                proc.join()
    write(out/'completed.json', dict(shard=index, cases=[c['case_id'] for c in cases], lock=sha(LOCK)))


def report():
    lock = checked_lock()
    rows, assets, missing = [], {}, []
    for case in lock['cases']:
        pair = locate(case)
        if pair is None:
            missing.append(case['case_id'])
            continue
        path, result = pair
        reused = 'reuse' in case
        if not reused:
            for file,key in [('actions.npy','actions'),('initial_sim_state.npy','initial')]:
                assets[str(path.parent/file)] = result[key]
        rows.append(dict(case=case['case_id'], task=case['task_index'], category=case['category'],
                         reused=reused, native=case['reference']['success'], retrieval=result['success'],
                         steps=result['steps'], donor=result['source'], evidence=str(path)))
    tables = {}
    for group in ('all', 'reused40', 'new100'):
        selected = [r for r in rows if group == 'all' or r['reused'] == (group == 'reused40')]
        table = {}
        for cat in (*CATEGORIES, 'OOD'):
            cells = [r for r in selected if r['category'] == cat or (cat == 'OOD' and r['category'] != 'Clean')]
            table[cat] = dict(n=len(cells), native=sum(r['native'] for r in cells),
                              retrieval=sum(r['retrieval'] for r in cells),
                              gains=[r['case'] for r in cells if r['retrieval'] > r['native']],
                              losses=[r['case'] for r in cells if r['retrieval'] < r['native']])
        tables[group] = table
    out = HERE/'full_panel_results'
    out.mkdir(exist_ok=True)
    write(out/'progress.json', dict(tables=tables, missing=missing, scored=len(rows), lock=sha(LOCK)))
    if missing:
        print('Verified', len(rows), 'of 140, missing', len(missing), flush=True)
        return
    assert len(rows) == 140 and len(assets) == 200
    with (out/'cases.csv').open('w', newline='') as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    write(out/'verified.json', dict(tables=tables, rows=rows, assets=assets, plus_training_inputs=0,
                                   lock=sha(LOCK), cases_sha256=sha(out/'cases.csv')))
    print(json.dumps(tables), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'freeze':
        freeze()
    elif mode == 'report':
        report()
    else:
        run(int(mode))
