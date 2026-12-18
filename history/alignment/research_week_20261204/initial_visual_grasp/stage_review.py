"""Compare tested localization, first grasp, and complete task on the paired starts."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
def table(path):
    with path.open() as src:
        return list(csv.DictReader(src))

def analyze():
    physics, = HERE.glob('physics_*/verified.json')
    result = json.loads((HERE/'results/verified.json').read_bytes())
    stages = table(physics.parent/'cases.csv')
    reference = {r['case']: r for r in table(HERE.parent/'acquisition_release/phys_7555692/cases.csv') if r['arm']=='native'}
    assert len(reference)==40 and len(stages)==120
    data = []
    for r in stages:
        n = reference[r['case']]
        assert n['target']==r['target'] and n['category']==r['category']
        contact = n['confirmed'].strip()
        n_grasp = int(contact not in ('','None'))
        changed = dict(native_ever=n_grasp,native_success=int(n['success']),
                       native_grasp_by_candidate_handoff=int(n_grasp and int(contact)<=int(r['horizon'])))
        data.append({**r, **changed})
    with (HERE/'results/paired_stages.csv').open('w') as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)
    rows = [r for r in data if r['arm']=='dino' and r['category']!='Clean']
    counts = {key:sum(int(r[key]) for r in rows) for key in
              ('by_handoff','ever','success','native_ever','native_success','native_grasp_by_candidate_handoff')}
    missed = [r['case'] for r in rows if int(r['by_handoff']) and not int(r['success'])]
    gains = [r['case'] for r in rows if int(r['ever']) and not r['native_ever']]
    losses = [r['case'] for r in rows if not int(r['ever']) and r['native_ever']]
    scores = result['scores']
    expand = (scores['Clean']['dino']>=9 and scores['OOD']['dino']>=scores['OOD']['native']+3
              and all(scores['OOD']['dino']>scores['OOD'][a] for a in ('prior','dino_shuffled')))
    payload = dict(counts=counts,first_acquisition_gains=gains,first_acquisition_losses=losses,
                   failed_after_early_grasp=missed,expansion_gate_passed=expand)
    (HERE/'results/stage_review.json').write_text(json.dumps(payload,indent=2)+'\n')
    stats = json.loads(physics.read_bytes())['metrics']
    lines = ['# 首帧定位、首次抓取与完整任务','',
             '同一策略的全部已执行动作在模拟器中独立重放。按同一起点对应回原策略。每个扰动类别 10 个案例。','',
             '| 场景 | DINO 定位误差均值 | 先验误差均值 | DINO 接管结束前已抓起 | DINO 全程抓起 | 原策略全程抓起 | DINO 完成任务 | 原策略完成任务 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for cat,m in scores.items():
        sample=[r for r in data if r['arm']=='dino' and (r['category']!='Clean' if cat=='OOD' else r['category']==cat)]
        d=stats['dino'][cat]
        n=len(sample)
        raw=[d['acquired_before_handoff'],d['ever'],sum(r['native_ever'] for r in sample),m['dino'],m['native']]
        lines.append('| '+' | '.join([cat,f"{d['mean_cm']:.2f} cm",f"{stats['prior'][cat]['mean_cm']:.2f} cm"]+[f'{v}/{n}' for v in raw])+' |')
    lines.extend(['',f"OOD 中 DINO 带来了 {len(gains)} 个新增首次抓取、失去 {len(losses)} 个。它在 {len(missed)} 个案例的接管时段成功抓起了第一个物体，但最终未完成任务。成功判定采用环境自身的任务判定，首次抓取另由手指接触和稳定抬升确认。",'',
                  f"预先登记的扩展门槛{'通过' if expand else '未通过'}。",'',
                  '[逐案例对照](paired_stages.csv) · [直接 rollout](findings.md)'])
    (HERE/'results/stage_review.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    analyze()
