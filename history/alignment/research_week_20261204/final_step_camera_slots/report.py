import csv
import json
import sys
from pathlib import Path
import numpy as np

def load(p):
    with p.open() as f:return list(csv.DictReader(f))
def main(job):
    out=Path(__file__).resolve().parent/('GPU_'+job)
    receipt=json.loads((out/'completed.json').read_text())
    assert receipt['starts']==20 and receipt['pairs']==40 and receipt['verified_endpoints']==80
    parts=load(out/'contributions.csv');scores=load(out/'paired_scores.csv')
    groups=['当前外部','当前腕部','未来槽外部','未来槽腕部']
    note=['# 最后一次去噪的相机与时间位置','','前三步均读取背景，只在最后一步替换指定的 196-token 组。八层原生交叉注意力均保留原有位置。40 对观测、完整 16 种组合，共 640 个配对读数。每对的全背景与第四步全 clean 端点均逐例复现。','',
          '| 指标 | 全背景 | 第四步全 clean | '+' | '.join(groups)+' |','|---|---:|---:|---:|---:|---:|---:|']
    for metric,name in [('joint','联合命令'),('grip_binary','夹爪开闭'),('grip_cont','连续夹爪'),('translation','平移'),('rotation','旋转')]:
        base=np.mean([float(r[metric]) for r in scores if r['mask']=='0'])
        full=np.mean([float(r[metric]) for r in scores if r['mask']=='15'])
        s=[float(r['fraction']) for r in parts if r['metric']==metric]
        assert len(s)==4 and np.isclose(sum(s),1)
        note.append('| '+name+f' | {base:.5f} | {full:.5f} | '+' | '.join(f'{x:.1%}' for x in s)+' |')
    note+=['','百分比是各组在 16 种组合中的平均边际贡献，相对本次第四步能够恢复的差异。相机和时间槽指经过 Cosmos 上下文计算后的 token 位置；信息可以跨位置传播。','',
           '| 仅替换一个位置组 | 与 clean 夹爪意见不同 / 320 | 联合误差 |','|---|---:|---:|']
    for i,label in enumerate(groups):
        sub=[r for r in scores if int(r['mask'])==1<<i]
        note.append(f"| {label} | {round(8*sum(float(r['grip_binary']) for r in sub))} | {np.mean([float(r['joint']) for r in sub]):.5f} |")
    note+=['','[逐对全部条件](paired_scores.csv) · [单组替换与单组保留](contributions.csv) · [固定方案](../protocol.md)']
    (out/'findings.md').write_text('\n'.join(note)+'\n');print('\n'.join(note[:14]))
if __name__=='__main__':main(sys.argv[1])
