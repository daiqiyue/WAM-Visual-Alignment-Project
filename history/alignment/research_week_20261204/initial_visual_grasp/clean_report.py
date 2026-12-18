import json
from pathlib import Path
import numpy as np
from research_week_20261204.acquisition_release.detector import rows,sha,dump_rows

HERE=Path(__file__).resolve().parent
def main():
    f,=HERE.glob('CPU_*/verified.json');s=json.loads(f.read_bytes());file=f.parent/'cases.csv';assert sha(file)==s['rows']
    r=rows(file);index={(int(v['episode']),v['arm']):v for v in r};es=sorted({int(v['episode']) for v in r})
    methods=('expert','true_position','prior','memory','dino_shuffled','dino');paired=[]
    for e in es:
        row=dict(episode=e,task=int(index[e,'dino']['task']))
        for m in methods:row[m]=int(index[e,m]['grasp'])
        paired.append(row)
    dump_rows(f.parent/'paired.csv',paired)
    scores=s['totals'];stats={}
    for m in methods:
        part=[x for x in r if x['arm']==m]
        stats[m]=dict(grasp=scores[m],cm=float(np.mean([float(x['target_error_cm']) for x in part])),
                      within2=sum(float(x['target_error_cm'])<=2 for x in part),
                      dino_only=sum(x['dino']>x[m] for x in paired),other_only=sum(x['dino']<x[m] for x in paired))
    lines=['# 从第一张图估计目标并完成首次抓取','',
      '固定从 308 条 clean 示范学到的动作轨迹和控制器。每条轨迹以双相机首帧和本体估计物体位置，选择一条训练示范并将路径移向估计位置。70 个彼此独立的 clean 留出示范实际在模拟器执行。DINOv2 与原生视觉使用相同世界网格拟合位置，错配控制在同任务的训练示范中循环移位监督。','',
      '| 位置或动作来源 | 首次抓取 | 位置平均误差 | 在 2 cm 内 |','|---|---:|---:|---:|']
    for m in methods:
        a=stats[m];err='—' if m=='expert' else f"{a['cm']:.2f} cm";hit='—' if m=='expert' else f"{a['within2']}/70"
        lines.append(f"| {m} | {a['grasp']}/70 | {err} | {hit} |")
    lines+=['',f"相对于固定位置先验，DINOv2 新增 {stats['prior']['dino_only']} 例、失去 {stats['prior']['other_only']} 例抓取。相对于错配控制，新增 {stats['dino_shuffled']['dino_only']} 例、失去 {stats['dino_shuffled']['other_only']} 例。预定 OOD 试验条件{'通过' if s['eligible'] else '未通过'}。",
           '', '这些结果是首次抓取，不是包含多个子目标的任务成功率。原始 clean 标签仅用于训练和记分。', '',
           '[逐案例](paired.csv) · [固定资格](../protocol.md)']
    (f.parent/'findings.md').write_text('\n'.join(lines)+'\n')
    (f.parent/'metrics.json').write_text(json.dumps(stats,indent=2));print(scores,s['eligible'])
if __name__=='__main__':main()
