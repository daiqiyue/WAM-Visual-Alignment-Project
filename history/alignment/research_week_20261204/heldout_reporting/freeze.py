"""Add task/category reporting labels to the frozen candidate roster, without scoring a policy."""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from pathlib import Path
import json
import hashlib

HERE=Path(__file__).resolve().parent
WEEK=HERE.parent


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original=WEEK.parent/'evaluation_exposure/heldout_environment_candidates.json'
    exposure=WEEK/'exposure_CPU_7530907/summary.json'
    followup=WEEK/'legacy_starts_CPU_7531931/summary.json'
    overlap=exposure.with_name('candidate_overlap.csv')
    current=WEEK.parent/'v110_key_selected_evaluation/evaluation_protocol.json'
    manifest=WEEK/'research_manifest.json'
    lock=load(manifest)
    c=load(original)
    assert sha(original)==lock['previously_locked_extended_candidate_pool']['sha256']
    e=load(exposure)
    assert sha(overlap)==e['overlap_sha256'] and load(followup)['same_raw_start']==0
    live=load(current)
    assert live['identity_sha256']==lock['existing_fixed_experiment']['locked_development_protocol']
    scheduled={(r['spec']['name'],r['spec']['init_state_id']) for r in live['cases'] if r['suite']=='plus'}
    assert len(scheduled)==120
    earlier={r['environment']:r for r in csv.DictReader(overlap.open()) if r['category']!='Clean'}
    rows=[];count=defaultdict(Counter)
    for r in c['ood']:
        k=(r['name'],r['init_state_id'])
        old=earlier[k[0]]
        assert int(old['init'])==k[1] and old['category']==r['category']
        same_name=bool(int(old['scored_rows_same_environment_any_init']))
        same_protocol_name=any(n==k[0] for n,i in scheduled)
        known=same_name or same_protocol_name
        assert not int(old['scored_rows_same_environment_and_init']) and k not in scheduled
        row=dict(candidate_case=old['case_id'],official_id=r['official_id'],environment=k[0],init=k[1],task=r['task_index'],
                 category=r['category'],historical_name_overlap=same_name,locked_development_name_overlap=same_protocol_name,
                 no_known_name_overlap=not known)
        rows.append(row)
        count[r['category']][not known]+=1
    assert len(rows)==len(earlier)==140 and len({r['candidate_case'] for r in rows})==140
    assert len(c['clean'])==20
    with (HERE/'case_flags.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    lines=['# 独立确认实验候选清单的曝光分层','','沿用已封存的 20 个 clean 和 140 个 OOD 候选及其初始状态。对 140 个 OOD 候选逐一标记两种已知曝光来源：先前审查覆盖的已评分记录，以及本轮全部锁定开发案例的环境名称。分层在任何候选策略评分前确定，保留原候选的完整分母。','',
           '| 扰动类别 | 原候选 | 有已知同名环境 | 审查范围内无同名环境 |','|---|---:|---:|---:|']
    for group,counts in sorted(count.items()):
        lines.append(f"| {group} | {sum(counts.values())} | {counts[False]} | {counts[True]} |")
    untouched=sum(r['no_known_name_overlap'] for r in rows)
    lines+=['',f'共有 {untouched}/140 个候选在以上范围内没有同名环境，覆盖 {len({r["task"] for r in rows if r["no_known_name_overlap"]})} 个任务。原候选和审查范围内的历史记录、本轮完整开发清单均未确认环境名与状态号同时重复。原先记录缺状态号的案例，沿用独立状态核对的证据边界。','',
            '如果随后达到进入独立确认的条件，共同报告原 140 例的结果、其中无已知同名环境的固定子集，以及发生同名曝光的其余案例。逐类别保留任务和分母，避免类别不平衡造成误读。此表没有读取候选模型成绩、运行环境、解封评分或修改原协议。审查范围以外的历史曝光仍可能存在。','',
            '[逐案例固定标记](case_flags.csv) · [来源与校验](receipt.json) · [历史状态复核](../legacy_starts_CPU_7531931/findings.md)']
    (HERE/'findings.md').write_text('\n'.join(lines)+'\n')
    (HERE/'receipt.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),all_OOD=140,without_known_environment_name_overlap=untouched,
        with_name_overlap=140-untouched,clean=20,candidate_policies_scored_by_analysis=0,original_manifest_changed=False,
        sources={str(p):sha(p) for p in (Path(__file__),original,exposure,overlap,followup,current,manifest)},flags_sha256=sha(HERE/'case_flags.csv')),indent=2))
    print('without known name overlap:',untouched,dict(count))


if __name__=='__main__':
    main()
