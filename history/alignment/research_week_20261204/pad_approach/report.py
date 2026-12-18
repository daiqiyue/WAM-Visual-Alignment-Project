"""Summarize predeclared pad geometry on identical clean/background targets."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

from measure import HERE, MECH, read, selection, sha


def report(folder,cohort):
    receipt=MECH/(cohort+'_report')/'cases.csv'
    expected,pairs=selection(cohort)
    cases={}
    provenance={}
    for i in range(10):
        source=folder/f'task_{i:02d}/completed.json'
        data=read(source)
        assert data['selection_sha256']==sha(receipt) and data['rule_sha256']==sha(HERE/'plan.md')
        assert data['cohort']==cohort and data['task']==i
        provenance[str(source)]=sha(source)
        for row in data['rows']:
            key=row['arm'],row['case'],row['goal']
            assert key not in cases and row['start_error']<1e-10 and row['max_position_error']<1e-8
            assert (row['both_pads']=='within')==bool(row['near_while_closed']+row['near_while_open'])
            cases[key]=row
    assert set(cases)==set(expected)
    output=[]
    for row in pairs:
        arm,goal=row['arm'],row['earliest_goals']
        clean,ood=[cases[arm,row[k],goal] for k in ('clean','case')]
        assert clean['success'] and clean['target_achieved_at_end'] and not ood['success'] and not ood['target_achieved_at_end']
        assert not ood['sustained'] and ood['touched']==(row['stage']=='contact_without_sustained_bilateral')
        entry=dict(arm=arm,case=row['case'],clean=row['clean'],group=row['stage'],goal=goal)
        for pref,r in [('clean_',clean),('bg_',ood)]:
            for k in ('any_pad','both_pads','min_both_lower_cm','min_both_upper_cm','near_while_closed','near_while_open','sustained'):
                entry[pref+k]=r[k]
        output.append(entry)
    with (folder/'pairs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    arms=sorted({r['arm'] for r in output})
    stats={}
    lines=['# 夹爪与第一个未完成放置目标的距离','',
        '只纳入换背景后未形成持续双指抓持、而同开局 clean 成功的放置失败。一行是一条背景轨迹；配对 clean 参照可能重复。按碰撞几何在每一步测量指垫中心到目标表面的距离。接近阈值为 2 cm，记录上下界跨阈值的情况。','',
        '| 条件 | '+' | '.join(arms)+' |','|---|'+'---:|'*len(arms)]
    for arm in arms:
        sub=[r for r in output if r['arm']==arm]
        stats[arm]=dict(total=len(sub),clean_both_near=sum(r['clean_both_pads']=='within' for r in sub),
            any_outside=sum(r['bg_any_pad']=='outside' for r in sub),both_outside=sum(r['bg_both_pads']=='outside' for r in sub),
            both_ambiguous=sum(r['bg_both_pads']=='ambiguous' for r in sub),both_near=sum(r['bg_both_pads']=='within' for r in sub),
            near_only_open=sum(r['bg_both_pads']=='within' and not r['bg_near_while_closed'] for r in sub),
            near_closed=sum(r['bg_near_while_closed']>0 for r in sub))
        s=stats[arm]
        assert s['both_outside']+s['both_ambiguous']+s['both_near']==s['total']
        assert s['both_near']==s['near_only_open']+s['near_closed']
    for key,label in [('total','纳入的背景失败'),('clean_both_near','配对 clean 中双指曾同时进入 2 cm'),('any_outside','背景中连一个指垫也从未进入 2 cm'),('both_outside','背景中双指从未同时进入 2 cm'),('both_ambiguous','背景中双指接近的距离界限跨阈值'),('both_near','背景中双指曾同时明确进入 2 cm'),('near_only_open','其中仅在打开指令时明确接近'),('near_closed','其中曾在闭合指令时明确接近')]:
        lines.append('| '+label+' | '+' | '.join(str(stats[a][key]) for a in arms)+' |')
    lines+=['','“有任一指靠近”与“两指在同一步靠近”含义不同。一条失败轨迹也可能先碰到目标，再失去接触。该读出定位动作阶段，闭合指令不能证明施力和姿态正确。','',
            '[逐案例配对](pairs.csv) · [阶段选择规则](../plan.md)']
    (folder/'findings.md').write_text('\n'.join(lines)+'\n')
    (folder/'verified.json').write_text(json.dumps(dict(stats=stats,cases=len(output),unique_replays=len(cases),
        inputs=provenance,pairs_sha256=sha(folder/'pairs.csv'),new_policy_rollouts=0),indent=2))
    print((folder/'findings.md').read_text())


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2])
