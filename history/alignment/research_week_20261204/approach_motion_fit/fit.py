"""Fit and test the registered three-block motion controller on clean episodes."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from research_week_20261204.causal_approach.gate import read, save_csv, sha
from research_week_20261204.motion_direct.export import encode
from research_week_20261204.next_hand_supervision.run import ridge

HERE = Path(__file__).resolve().parent
ARMS = ('state_only','memory','dino','dino_shuffled')


def apply_readout(p, features):
    return np.asarray(p['out']) + ((features-p['mean'])/p['scale']) @ p['weight']


def action(weights, arm, task, block, state, native, position):
    features = np.r_[state,native[:4,:3].flatten(),np.eye(3)[block]]
    if position is not None:
        features = np.r_[features,100*(np.asarray(position)-state[:3])]
    estimate = apply_readout(weights['tasks'][str(task)][arm],features)
    delta = (estimate/weights['scale']) @ weights['weights']
    raw = native[:4,:3]+delta.reshape(4,3)
    act = native.copy()
    act[:4,:3] = np.clip(raw,-1,1)
    assert np.array_equal(act[:,3:],native[:,3:]) and np.array_equal(act[4:],native[4:])
    return act, int(np.count_nonzero(np.abs(raw)>1))


def main(jobs):
    schedule = read(HERE/'clean_schedule.json')
    records = []
    receipts = []
    for t in range(10):
        src = HERE/('GPU_'+jobs[t//5])
        proof = read(src/f'receipt_{t}.json')
        data = src/f'task_{t}.json'
        assert sha(data)==proof['sha256'] and proof['schedule']==sha(HERE/'clean_schedule.json')
        assert proof['code']==sha(HERE/'extract.py') and proof['max_old_diff']<1e-7
        receipts.append(proof)
        records.extend(read(data))
    keys = ('episode','frame','block','fold','split','task')
    assert Counter(tuple(r[k] for k in keys) for r in records)==Counter(tuple(w[k] for k in keys) for w in schedule['windows'])
    def col(k):
        return np.array([r[k] for r in records])
    state,native,expert,delta = (col(k) for k in ('state','native','expert','delta'))
    task,ep,block,fold = (col(k) for k in ('task','episode','block','fold'))
    tr = col('split')=='train'
    va = ~tr
    assert len(set(ep[tr]))==308 and len(set(ep[va]))==70 and not set(ep[va]).intersection(ep[tr])
    base = np.c_[state,native,np.eye(3)[block]]
    executed = np.c_[state,expert,np.eye(3)[block]]
    nominal = np.full_like(delta,np.nan)
    for test in [*(fold==k for k in range(5)),va]:
        train = tr & ~test
        assert not set(ep[train]).intersection(ep[test])
        nominal[test] = ridge(executed[train],delta[train],base[test])
    assert np.isfinite(nominal).all()
    required = delta-nominal
    scale = np.maximum(np.sqrt(np.mean(required[tr]**2,axis=0)),.04)
    z = required[tr]/scale
    weights = np.linalg.solve(z.T@z+tr.sum()*.7*np.eye(3),z.T@(expert-native)[tr])
    model = dict(tasks={},scale=scale.tolist(),weights=weights.tolist())
    estimated = {'native':np.zeros_like(delta[va]),'true_hand8':required[va]}
    for arm in ARMS:
        feats = base
        if arm!='state_only':
            positions = np.array([r['positions'][arm] for r in records])
            feats = np.c_[base,(positions-state[:,:3])*100]
        estimates = np.full_like(delta[va],np.nan)
        for t in range(10):
            train, test = tr&(task==t),va&(task==t)
            params = encode(feats[train],required[train])
            model['tasks'].setdefault(str(t),{})[arm] = params
            estimates[task[va]==t] = apply_readout(params,feats[test])
        assert np.isfinite(estimates).all()
        estimated[arm] = estimates
    out = HERE/'results'
    out.mkdir()
    modelpath = out/'clean_motion_weights.json'
    modelpath.write_text(json.dumps(model))
    model = read(modelpath)
    rows, episodes, summaries, blocks, pairs = [], [], {}, [], []
    for arm, pred in estimated.items():
        raw = native[va]+(pred/scale)@weights
        act = np.clip(raw,-1,1) if arm!='native' else native[va]
        errors = np.abs(act-expert[va]).mean(1)
        motion = np.linalg.norm(nominal[va]+pred-delta[va],axis=1)
        for j,i in enumerate(np.flatnonzero(va)):
            if arm in ARMS:
                chunk = np.zeros((8,7))
                chunk[:4,:3] = native[i].reshape(4,3)
                deploy, clips = action(model,arm,task[i],block[i],state[i],chunk,records[i]['positions'].get(arm))
                np.testing.assert_allclose(deploy[:4,:3].flatten(),act[j],atol=1e-12,rtol=0)
                assert clips==np.count_nonzero(abs(raw[j])>1)
            rows.append(dict(method=arm,task=task[i],episode=ep[i],block=block[i],frame=records[i]['frame'],
                             lead=records[i]['before_contact'],mae=errors[j],hand_cm=motion[j],
                             clipped_elements=np.count_nonzero(abs(raw[j])>1)))
        es = []
        for e in sorted(set(ep[va])):
            use=ep[va]==e
            es.append(dict(method=arm,episode=e,task=task[va][use][0],mae=errors[use].mean(),hand_cm=motion[use].mean()))
        episodes.extend(es)
        summaries[arm] = {k:float(np.mean([r[k] for r in es])) for k in ('mae','hand_cm')}
        for b in range(3):
            use=block[va]==b
            blocks.append(dict(method=arm,block=b,episodes=len(set(ep[va][use])),mae=errors[use].mean(),hand_cm=motion[use].mean()))
    for arm in ('native','state_only','dino_shuffled','memory'):
        a=[r for r in episodes if r['method']=='dino']
        b=[r for r in episodes if r['method']==arm]
        assert [r['episode'] for r in a]==[r['episode'] for r in b]
        for metric in ('mae','hand_cm'):
            diff=np.array([r[metric]-s[metric] for r,s in zip(a,b)])
            ts=np.array([r['task'] for r in a])
            per=np.array([diff[ts==t].mean() for t in range(10)])
            boots=np.random.default_rng(777).choice(per,(20000,10)).mean(1)
            lo,hi=np.quantile(boots,[.025,.975])
            pairs.append(dict(versus=arm,metric=metric,episodes_better=sum(diff<0),episodes=len(a),
                              mean=diff.mean(),task_equal=per.mean(),task_ci_low=lo,task_ci_high=hi))
    s=summaries
    third={r['method']:r['mae'] for r in blocks if r['block']==2}
    checks=dict(action=s['dino']['mae']<min(s[m]['mae'] for m in ('native','state_only','dino_shuffled')),
                motion=s['dino']['hand_cm']<min(s[m]['hand_cm'] for m in ('state_only','dino_shuffled')),
                third=bool(third['dino']<=third['native']))
    old=read(HERE.parent/'causal_approach/GPU_7551467/completed.json')['action_means']['observed']
    np.testing.assert_allclose(s['native']['mae'],old['native'],atol=1e-7,rtol=0)
    for name,table in [('windows',rows),('episodes',episodes),('blocks',blocks),('paired',pairs)]:
        save_csv(out/(name+'.csv'),table)
    passed=all(checks.values())
    proof=dict(qualified=passed,checks=checks,summaries=summaries,old=old,inputs=receipts,
               train_windows=int(tr.sum()),validation_windows=int(va.sum()),checkpoint=sha(modelpath),
               protocol=sha(HERE/'protocol.md'),source=sha(__file__),new_rollouts=0)
    (out/'completed.json').write_text(json.dumps(proof,indent=2))
    names={'native':'原生','true_hand8':'已知真实未来位移（离线上限参考）','state_only':'仅本体与原生命令','memory':'原生视觉定位','dino':'DINOv2 定位','dino_shuffled':'错配 DINOv2'}
    lines=['# 三阶段重新拟合的 clean 验证','',
           f'308 条训练示范共 {tr.sum()} 个窗口，70 条独立验证示范共 {va.sum()} 个窗口。验证不选择超参数，每条示范等权。','',
           '| 策略 | 四步平移 MAE | 第三块 MAE | 八步手部位移误差 cm |','|---|---:|---:|---:|']
    for m,r in s.items():
        lines.append(f"| {names[m]} | {r['mae']:.6f} | {third[m]:.6f} | {r['hand_cm']:.4f} |")
    lines+=['',f"在同一批窗口上，旧 DINOv2 校正的 MAE 为 {old['dino']:.6f}，原生为 {old['native']:.6f}。", '',
            f"预先固定的三项条件通过情况为动作 {checks['action']}、运动读出 {checks['motion']}、第三块 {checks['third']}。"+
            ('进入开发集直接执行。' if passed else '本分支不进入开发集直接执行，OOD 成功率留空。'),
            '', '[逐窗口](windows.csv) · [逐示范与配对](episodes.csv) · [按任务重采样区间](paired.csv) · [按块](blocks.csv)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(summaries=s,checks=checks,qualified=passed),indent=2))

if __name__=='__main__':
    main(sys.argv[1:])
