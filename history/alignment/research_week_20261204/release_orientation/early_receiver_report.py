"""Audit completed paired shards and summarize the locked 28-case development subset."""

from pathlib import Path
import csv
import sys

import numpy as np

from v33.common import sha, write
from research_week_20261204.grasp_handoff.model import read
from .early_receiver_direct_plan import ARMS, CATEGORIES, HERE


def main(out):
    lockfile = HERE/'early_receiver_direct_lock.json'
    lock = read(lockfile)
    identity = sha(lockfile)
    completed = {category:[] for category in CATEGORIES}
    for path in sorted(HERE.glob('early_direct_*/completed.json')):
        receipt = read(path)
        if receipt['lock']==identity:
            assert receipt['training_plus_inputs']==0
            completed[receipt['category']].append((path,receipt))
    assert all(len(p)==1 for p in completed.values()),{k:[str(p) for p,_ in v] for k,v in completed.items()}
    shards = [item[0] for item in completed.values()]
    by = {(r['case'],r['arm']):r for _,data in shards for r in data['rows']}
    assert len(by)==sum(len(data['rows']) for _,data in shards)==len(lock['cases'])*len(ARMS)
    summaries = []
    arrays = {}
    for case in lock['cases']:
        cid = case['case_id']
        base = by[cid,'base']
        for arm in ARMS:
            r = by[cid,arm]
            assert r['task']==case['bank_task'] and r['suite']==case['suite'] and r['category']==case['category']
            p = Path(r['data_dir'])
            assert sha(p/'actions.npy')==r['actions'] and sha(p/'metadata.json')==r['metadata'] and sha(p/'initial_sim_state.npy')==r['initial']
            acts = np.load(p/'actions.npy')
            assert acts.shape==(r['steps'],7) and np.isfinite(acts).all()
            assert r['success']==int(read(p/'metadata.json')['success'])
            if r['reused_from_base']:
                assert r['data_dir']==base['data_dir'] and r['success']==base['success']
            else:
                assert read(p/'verified.json')==r
                arrays[f'{cid}/{arm}'] = acts
            summaries.append(dict(case=cid,task=case['bank_task'],suite=r['suite'],category=r['category'],
                                  arm=arm,success=r['success'],steps=r['steps'],native=r['native_success'],
                                  original_scene=base['success'],donor=r['source'],feedback=int(bool(r['holds'])),
                                  opened=sum(v['source_opening_executed'] for v in r['holds']),
                                  reused=bool(r['reused_from_base']),path=str(p)))
    out.mkdir()
    with (out/'cases.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    np.savez_compressed(out/'rollout_commands.npz',**arrays)
    scores = {}
    for category in (*CATEGORIES,'OOD'):
        group = [r for r in summaries if r['category']==category] if category!='OOD' else [r for r in summaries if r['suite']=='plus']
        ids = {r['case'] for r in group}
        score = dict(n=len(ids),native=sum(r['native'] for r in group if r['arm']=='base'))
        for a in ARMS:
            score[a] = sum(r['success'] for r in group if r['arm']==a)
        for k in ('base','matched_hold','scene_receiver'):
            win = [c for c in sorted(ids) if by[c,'mesh_receiver']['success']>by[c,k]['success']]
            loss = [c for c in sorted(ids) if by[c,'mesh_receiver']['success']<by[c,k]['success']]
            score[f'vs_{k}'] = dict(wins=win,losses=loss)
        scores[category] = score
    lanes = (out/'findings.md').open('w')
    with lanes as f:
        f.write('# 早期盘子读出的两任务开发对照\n\n')
        f.write('仅用原始 clean LIBERO 示范拟合。四个方案共用源示范和执行接口。')
        f.write('原 clean 晋级标准与后补的探索准入单列，样本来自已暴露的两任务开发子集。\n\n')
        f.write('| 场景 | 原生 v184 | 原场景策略 | 等时等待 | 原视觉反馈 | 盘缘反馈 |\n')
        f.write('|---|---:|---:|---:|---:|---:|\n')
        for k,v in scores.items():
            cells = [f'{v[a]}/{v["n"]}' for a in ('native',*ARMS)]
            f.write('| '+k+' | '+' | '.join(cells)+' |\n')
        f.write('\n## OOD 逐案比较\n\n')
        for a in ('base','matched_hold','scene_receiver'):
            p = scores['OOD'][f'vs_{a}']
            f.write(f'- 相对 `{a}`，新增成功 {len(p["wins"])} 个，失去成功 {len(p["losses"])} 个。\n')
        f.write(f'\n{len(summaries)} 条有效计数中实跑 {len(arrays)} 条。其余条件在首个干预前与原场景策略完全一致。')
        f.write(' [逐例结果](cases.csv)\n')
    write(out/'verified.json',dict(scores=scores,effective_rows=len(summaries),physical_rollouts=len(arrays),
                                  lock=identity,training_plus_inputs=0,
                                  hashes={str(p):sha(p) for p in [out/'cases.csv',out/'rollout_commands.npz',
                                         out/'findings.md',*(p for p,_ in shards)]}))
    print(scores,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]).absolute())
