"""Link existing on-policy recordings for each approach class, without copying files."""
import csv
from pathlib import Path
import json
import sys

from measure import ALIGN,MECH,rows,sha,read


def run(folder,cohort):
    data=read(folder/'verified.json')
    assert sha(folder/'pairs.csv')==data['pairs_sha256']
    traced=rows(folder/'pairs.csv')
    base=rows(MECH/(cohort+'_report')/'cases.csv')
    arms=sorted({r['arm'] for r in traced})
    videos=[];examples=[]
    rules=['any_pad_outside','one_pad_only','two_near_open_only','two_near_closed','background_success']
    for arm in arms:
        metadata={}
        directory=ALIGN/'teacher_mean_alignment/evaluations'/arm/'development'
        for file in directory.glob('verified_shard*.json'):
            for r in read(file)['rows']:
                assert r['case_id'] not in metadata
                metadata[r['case_id']]=r
        assert len(metadata)==140
        candidates=[]
        for r in traced:
            if r['arm']!=arm:
                continue
            code=('any_pad_outside' if r['bg_any_pad']=='outside' else
                  'one_pad_only' if r['bg_both_pads']=='outside' and r['bg_any_pad']=='within' else
                  'two_near_closed' if int(r['bg_near_while_closed']) else
                  'two_near_open_only' if int(r['bg_near_while_open']) else 'ambiguous')
            candidates.append(dict(case=r['case'],clean=r['clean'],goal=r['goal'],group=code))
        candidates.extend(dict(case=r['case'],clean=r['clean'],goal='',group='background_success') for r in base if r['arm']==arm and r['background_success']=='1')
        picked=set()
        for item in sorted(candidates,key=lambda x:x['case']):
            row=dict(arm=arm,**item)
            for key in ('case','clean'):
                source=metadata[row[key]]
                p=Path(source['metadata']).with_name('simulator_rollout.mp4')
                assert p.is_file() and p.stat().st_size>0 and sha(source['metadata'])==source['metadata_sha256']
                row[key+'_video']=str(p)
            videos.append(row)
            if row['group'] not in picked:
                examples.append(row);picked.add(row['group'])
    with (folder/'videos.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=videos[0]);w.writeheader();w.writerows(videos)
    labels={'any_pad_outside':'两侧都没有接近','one_pad_only':'有单指靠近，双指未同时靠近',
            'two_near_open_only':'双指只在打开指令时同时靠近','two_near_closed':'双指曾在闭合指令时同时靠近',
            'background_success':'背景成功参照','ambiguous':'上下界跨阈值'}
    lines=['# 抓取阶段的配对录像','',
        '每个策略和几何类别按案例编号字典顺序取第一例，另保留首个背景成功参照。几何标签由已核对的物理回放计算；视频为最初直接闭环评测保存的原片。成功参照没有按目标测量指垫距离。','',
        '| 策略 | 分类 | 案例 | 两条原录像 |','|---|---|---|---|']
    for r in sorted(examples,key=lambda x:(x['arm'],rules.index(x['group']) if x['group'] in rules else 9)):
        lines.append(f"| {r['arm']} | {labels[r['group']]} | {r['case']} | [clean]({r['clean_video']}) · [背景]({r['case_video']}) |")
    lines+=['','[所有纳入的失败和背景成功参照](videos.csv)']
    (folder/'videos.md').write_text('\n'.join(lines)+'\n')
    print(len(videos),'record pairs;',len(examples),'examples')


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
