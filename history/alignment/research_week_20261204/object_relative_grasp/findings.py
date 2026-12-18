"""Summarize paired grasp execution on the fixed clean demonstration starts."""
import csv,json
from pathlib import Path
import numpy as np
from research_week_20261204.acquisition_release.detector import rows,sha,dump_rows

HERE=Path(__file__).resolve().parent
def summarize():
    src,=HERE.glob('CPU_*/verified.json')
    receipt=json.loads(src.read_bytes());out=src.parent
    assert receipt['rows']==sha(out/'cases.csv')
    rr=rows(out/'cases.csv')
    cases=sorted({(int(r['task']),int(r['episode'])) for r in rr})
    m={(int(r['task']),int(r['episode']),r['arm']):r for r in rr}
    assert len(rr)==len(m)==350
    methods=('expert','truth','position_prior','memory','dino')
    table=[]
    for t,e in cases:
        row=dict(task=t,episode=e)
        for a in methods:row[a]=int(m[t,e,a]['grasp'])
        table.append(row)
    dump_rows(out/'paired.csv',table)
    summary={}
    for a in methods:
        d=[r['dino']-r[a] for r in table]
        summary[a]=dict(dino_only=d.count(1),other_only=d.count(-1),tie=d.count(0))
    lines=['# 目标相对示范控制器的真实 clean 抓取测试','',
      f"训练库使用 {receipt['trained_episodes']} 条 clean 示范。70 个独立物理起点均为原示范已标注首次抓取前 16 步，每组从完全相同的 XML 与状态运行最多 48 个物理步。结果指首次物理抓取确认，不是整项 LIBERO 任务的成功率。",'',
      '| 使用的动作或视觉 | 取得目标 | DINOv2 单独成功 | 本组单独成功 |','|---|---:|---:|---:|']
    names={'expert':'原示范实际专家动作','truth':'最近示范 + 真实目标位置','position_prior':'最近示范 + 任务位置先验','memory':'最近示范 + 原生动作表示定位','dino':'最近示范 + DINOv2 定位'}
    for a in methods:
        lines.append(f"| {names[a]} | {receipt['scores'][a]}/70 | {summary[a]['dino_only']} | {summary[a]['other_only']} |")
    lines+=['',f"预定 clean 抓取可行性条件{'通过' if receipt['eligible'] else '未通过'}。视觉读出由原 clean 数据拟合，真实位置和专家动作仅进入各自参照组。这里的启动时刻和模拟初态使用了示范标注，不能作真实部署成绩。",'',
            '[逐示范配对](paired.csv) · [动作和物理标签](cases.csv) · [预定协议](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    (out/'paired_summary.json').write_text(json.dumps(summary,indent=2))
    print(receipt['scores'],receipt['eligible'])
if __name__=='__main__':summarize()
