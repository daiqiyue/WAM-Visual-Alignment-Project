"""Clean, cross-fitted action correction through an explicit three-dimensional motion target."""
import csv
import json
from pathlib import Path
import numpy as np
from research_week_20261204.next_hand_supervision.run import hand,ridge,read,save_csv,digest

HERE=Path(__file__).resolve().parent
ALIGN=HERE.parents[1]
ROOT=ALIGN.parent

def main():
    out=HERE/'results'
    src=HERE.parent/'grasp_relative_commands/GPU_7550443'
    receipt=read(src/'completed.json')
    assert digest(src/'clean_windows.json')==receipt['sources']['clean_windows.json']
    records=read(src/'clean_windows.json')
    plan=read(ALIGN/'v320_contact_lead_visual_probe/plan.json')
    labels={}
    for f,h in read(ALIGN/'v318_original_grasp_events/verified.json')['sources'].items():
        assert digest(f)==h
        for ep in read(Path(f))['rows']:
            for v in ep['labels']:
                labels[ep['episode'],v['target'],v['contact_step'],v['lead']]=v
    cams=read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
    names={r['task_index']:r['instruction'] for r in read(ROOT/'dataset_split_v3.json')['episodes'] if r['split']=='train'}
    subjects={s['episode']:s['target'] for item in plan['tasks'].values() for s in item['samples']}
    delta=[];cal_error=[]
    for r in records:
        ep,f,t=r['episode'],r['frame'],r['task']
        cal=cams[names[t]]['geometry']['wrist']
        observations=[labels[ep,subjects[ep],f+16,k] for k in (16,8)]
        assert [v['current'] for v in observations]==[f,f+8]
        start,end=[hand(v['cameras'][1],cal) for v in observations]
        delta.append(100*(end-start));cal_error.append(100*np.linalg.norm(start-r['state'][:3]))
    assert max(cal_error)<.05
    delta=np.array(delta);state=np.array([r['state'] for r in records])
    native=np.array([r['native'] for r in records]);expert=np.array([r['expert'] for r in records])
    task=np.array([r['task'] for r in records]);ids=np.array([r['episode'] for r in records])
    tr=np.array([r['split']=='train' for r in records]);va=~tr
    assert tr.sum()==308 and va.sum()==70 and len(set(ids))==378
    # Within-task stratification only affects the nominal-motion training readouts.
    fold=np.full(len(ids),-1)
    for t in range(10):
        it=np.flatnonzero(tr&(task==t)); it=it[np.argsort(ids[it])]
        fold[it]=np.arange(len(it))%5
    true_x=np.c_[state,expert];native_x=np.c_[state,native]
    nominal=np.full(delta.shape,np.nan)
    for test in [*(fold==k for k in range(5)),va]:
        train=tr&~test
        nominal[test]=ridge(true_x[train],delta[train],native_x[test])
    assert np.isfinite(nominal).all()
    required=delta-nominal
    scale=np.maximum(np.sqrt(np.mean(required[tr]**2,axis=0)),.04)
    z=required[tr]/scale
    weights=np.linalg.solve(z.T@z+tr.sum()*.7*np.eye(3),z.T@(expert-native)[tr])
    base=native_x
    estimated={'native':np.zeros((va.sum(),3)),'true_hand8':required[va]}
    for m in ('state_only','memory','dino','dino_shuffled'):
        if m=='state_only':features=base
        else:
            positions=np.array([r['positions'][m] for r in records])
            features=np.c_[base,(positions-state[:,:3])*100]
        testpred=np.empty_like(delta[va])
        for t in range(10):
            train=tr&(task==t); test=va&(task==t)
            testpred[task[va]==t]=ridge(features[train],required[train],features[test])
        estimated[m]=testpred
    rows=[];stats={}
    for m,target in estimated.items():
        action=native[va]+(target/scale)@weights
        mae=np.abs(action-expert[va]).mean(1)
        cm=np.linalg.norm(nominal[va]+target-delta[va],axis=1)
        stats[m]=dict(action_mae=mae.mean(),hand_cm=cm.mean())
        rows.extend(dict(task=t,episode=e,method=m,action_mae=a,hand_cm=b) for t,e,a,b in zip(task[va],ids[va],mae,cm))
    np.testing.assert_allclose(stats['native']['action_mae'],receipt['action_mae']['native'],atol=1e-9)
    assert stats['true_hand8']['hand_cm']<1e-10
    passed=(max(stats['true_hand8']['action_mae'],stats['dino']['action_mae'])<stats['native']['action_mae'] and
            all(stats['dino'][k]<min(stats[m][k] for m in ('state_only','memory','dino_shuffled')) for k in ('action_mae','hand_cm')))
    out.mkdir();save_csv(out/'cases.csv',rows)
    (out/'completed.json').write_text(json.dumps(dict(results=stats,passed=bool(passed),clean_train=308,validation=70,new_rollouts=0,
        maximum_current_reconstruction_cm=max(cal_error),source_sha256=receipt['sources']['clean_windows.json'],
        protocol_sha256=digest(HERE/'protocol.md'),cases_sha256=digest(out/'cases.csv')),indent=2))
    names={'native':'原生','true_hand8':'真实未来八步手位移（仅诊断）','state_only':'仅本体与原生动作','memory':'原生视觉定位','dino':'DINOv2 定位','dino_shuffled':'错配 DINOv2'}
    lines=['# 对准接下来要执行的手部位移','',
           '用 clean 示范学习从三维运动差到四步动作差的共享线性映射。相同映射下，比较知道真实未来运动和只能从当前观察估计未来运动两种情况。','',
           '| 运动的来源 | 四步平移动作 MAE | 八步手位移误差 cm |','|---|---:|---:|']
    for m,r in stats.items():lines.append(f"| {names[m]} | {r['action_mae']:.6f} | {r['hand_cm']:.3f} |")
    lines+=['',('通过预设离线条件。' if passed else '未通过全部预设离线条件。'),'','[逐窗动作和位移](cases.csv) · [训练与对照](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n');print(stats,passed)
if __name__=='__main__':main()
