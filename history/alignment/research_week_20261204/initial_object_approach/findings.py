from pathlib import Path
import json
import numpy as np
from research_week_20261204.acquisition_release.detector import rows,dump_rows,sha

HERE=Path(__file__).resolve().parent

def main():
    f,=HERE.glob('CPU_*/verified.json');out=f.parent
    s=json.loads(f.read_bytes());assert sha(out/'cases.csv')==s['rows']
    r=rows(out/'cases.csv');cases=sorted({(int(v['task']),int(v['episode'])) for v in r})
    lookup={(int(v['episode']),v['arm']):v for v in r};rr=[]
    for t,e in cases:
        row=dict(task=t,episode=e)
        for a in ('expert','prior','true_position'):
            x=lookup[e,a];row[a]=int(x['grasp']);row[a+'_duration']=int(x['executed'])
        row['prior_error_cm']=float(lookup[e,'prior']['target_error_cm'])
        rr.append(row)
    dump_rows(out/'paired.csv',rr)
    wins=sum(v['true_position']>v['prior'] for v in rr); losses=sum(v['true_position']<v['prior'] for v in rr)
    scores=s['scores'];e=scores['expert'];p=scores['prior'];t=scores['true_position']
    lines=['# 从开局开始：目标空间位置是否影响物理抓取','',
        f"模型库使用 {s['train']} 条原始 clean 训练示范。70 条独立 clean 验证示范均从首个登记观察开始，执行到对应来源轨迹首次接触之后 32 步。位置先验完全来自训练任务。真实位置仅作为敏感性对照。三个条件均在模拟器中实际执行。",'',
        '| 动作来源或定位输入 | 取得首个目标 |','|---|---:|',f'| 留出示范原专家指令 | {e}/70 |',
        f'| 检索及平移轨迹，任务固定位置先验 | {p}/70 |',f'| 同一控制器，真实初始物体位置 | {t}/70 |','',
        f"真实位置对照相对先验逐例增加 {wins} 例、损失 {losses} 例。真实位置既影响训练轨迹检索，也影响位姿平移；各臂的执行时长可以随被选示范改变。该回执只涉及首个目标的抓取，使用真实位置时不构成可部署视觉策略。",
        '',f"预定继续视觉实验的条件{'通过' if s['eligible'] else '未通过'}。",'','[完整试验结果](cases.csv) · [逐例配对与各组执行步数](paired.csv) · [固定协议](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    (out/'paired.json').write_text(json.dumps(dict(wins=wins,losses=losses,met_prerequisite=s['eligible'],scores=scores),indent=2))
    print(scores,wins,losses,s['eligible'])
if __name__=='__main__':main()
