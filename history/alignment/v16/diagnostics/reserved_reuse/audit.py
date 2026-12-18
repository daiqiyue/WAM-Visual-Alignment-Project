"""Reuse the existing reservation/numeric audit; inspect case metadata, never scores."""
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[4]
HERE=Path(__file__).resolve().parent
def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def cases(value):
    if 'cases' in value:return value['cases']
    if 'evaluation_cases' in value:return value['evaluation_cases']
    return [dict(suite=suite,spec=spec) for suite in ['clean','plus'] for spec in value.get(suite,[])]

def key(case):
    spec=case['spec'];suite=case['suite'];name=spec.get('name',spec['base_task_name'])
    embedded=re.search(r'_initstate_(\d+)',name)
    initial=spec.get('init_state_id',int(embedded.group(1)) if embedded else 0)
    return suite,spec['base_task_name'],name,int(initial)

def main():
    frozen=read(HERE/'plan.json')
    for path,expected in frozen['sources'].items():assert sha(ROOT/path)==expected,path
    reserved=read(ROOT/'alignment/v8/evidence/heldout_protocol.json')
    assert digest({k:v for k,v in reserved.items() if k!='identity_sha256'})==reserved['identity_sha256']
    numeric=read(ROOT/'alignment/v8/evidence/reserved_state_numeric_audit.json')
    assert numeric['status']=='completed' and numeric['passed_no_exact_numeric_duplicates']
    assert numeric['protocol_sha256']==reserved['identity_sha256'] and numeric['states_checked']==40 and not numeric['duplicates']
    # Hash checks reuse prior provenance; historical outcome files are not parsed.
    historical={}
    for path,expected in reserved['historical_sources'].items():
        observed=sha(ROOT/path);historical[path]=observed;assert observed==expected,path
    old_keys=set();old_names=set();protocol_rows=[]
    for path in frozen['canonical_case_protocols']:
        value=read(ROOT/path);rows=cases(value);assert rows
        current={key(case) for case in rows};old_keys.update(current);old_names.update(k[2] for k in current if k[0]=='plus')
        protocol_rows.append(dict(path=path,sha256=sha(ROOT/path),cases=len(rows),initial_indices=sorted({k[3] for k in current})))
    reserved_keys={key(case) for case in reserved['cases']};assert len(reserved_keys)==140
    overlap=sorted(reserved_keys&old_keys)
    reused_names=[dict(case_id=c['case_id'],variant=c['spec']['name'],initial_index=key(c)[3]) for c in reserved['cases']
                  if c['suite']=='plus' and c['spec']['name'] in old_names]
    original_fallback=[c['case_id'] for c in reserved['cases'] if c.get('variant_previously_exposed')]
    newly_exposed=[r for r in reused_names if r['case_id'] not in original_fallback]
    training=read(ROOT/'alignment/v16/training_plan.json')
    assert len(training['evaluation_cases'])==40 and training['new_policy_rollouts_planned']==80
    assert not {key(c) for c in training['evaluation_cases']}&reserved_keys
    result=dict(status='completed_CPU_metadata_reuse_audit',recorded_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        original_reserved_protocol_sha256=reserved['identity_sha256'],original_reserved_protocol_file_sha256=sha(ROOT/'alignment/v8/evidence/heldout_protocol.json'),
        original_numeric_audit_file_sha256=sha(ROOT/'alignment/v8/evidence/reserved_state_numeric_audit.json'),
        reused_numeric_audit=True,numeric_audit_rerun=False,recorded_case_combination_disjoint=not overlap,overlap=overlap,
        canonical_case_protocols=protocol_rows,reserved_cases=140,clean_cases=20,OOD_cases=120,
        counts_by_category=dict(Counter(c['category'] for c in reserved['cases'])),
        reserved_initial_indices=sorted({k[3] for k in reserved_keys}),
        previously_exposed_visual_variant_cases=reused_names,predeclared_original_fallback_case_ids=original_fallback,
        newly_exposed_visual_variant_cases_since_reservation=newly_exposed,
        current_v16_development_case_combinations_disjoint=True,current_v16_new_rollouts_plan=80,
        policy_outcome_values_parsed=0,policy_checkpoints_read=0,new_GPU_jobs=0,new_rollouts=0,
        formal_evaluation_submitted=False,human_reviews=0,
        interpretation='Current listed case protocols do not consume reserved combinations; this is not proof of universal unseen physical states or perturbation families',
        limitations=['The original protocol has predeclared exposed-visual-variant fallback in one lighting stratum.',
            'Official optical families and severities are now used in v16 training, including reserved noise operator families.',
            'Existing raw numeric-state audit excludes recorded historical evaluation indices, not demonstrations or C0 pretraining.',
            'No simulator post-warmup pairing is established by this metadata check.',
            'This checks listed canonical execution protocols; it does not establish absence of every possible unrecorded run.',
            '140 cases are20 paired physical starts with repeated perturbations, not140 independent task demonstrations.',
            'Use only after development model/configuration lock and appropriate seed comparison; never use heldout outcomes for tuning.'])
    target=HERE/'summary.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n')
    lines=['# 复用已有140案例保留协议：当前仅元数据审核','',
        '原v8协议和40个raw initial-state数值审计全部只读复用，没有重新执行数值审计、渲染、策略推理或rollout。新核对仅检查后续canonical执行协议是否使用了保留组合。',
        '',f'保留协议identity：`{reserved["identity_sha256"]}`；20clean＋120OOD，10任务、两个初始化编号7/8；每类OOD40条。仍是Light/Background/Sensor三类Long子集，不是完整LIBERO-Plus。',
        '',f'与列出的{len(protocol_rows)}份执行清单精确case组合重叠：{len(overlap)}；预先标注的旧视觉变体fallback病例：{len(original_fallback)}；保留后新暴露视觉变体病例：{len(newly_exposed)}。',
        '','case组合按suite、任务名、变体名及实际init_state_id对齐；不能只比较case编号或把名称中的initstate0忽略显式init7/8覆盖。',
        '','原协议一个光照任务层没有未使用视觉变体，已预先标注fallback。不能把全部140条称全新视觉变体。v16训练也已覆盖官方光学家族/强度，因此保留noise名称仍不等于未见家族。',
        '','历史raw初态审计不证明未进入示范或C0；训练／验证episode独立也不证明评测物理起点未见。实际执行时仍需验证warmup后状态/首观察配对。',
        '','当前v16仅完成固定5000训练＋80旧开发；140保留案例未提交、未运行。先依据开发证据锁定方法和checkpoint，再进行适当多seed正式对照；不把保留结果拿来反复调参。',
        '','本核对限于summary列出的canonical协议，不声称覆盖所有可能未记录执行。旧协议、所有旧结果和本次输入哈希保持原样。']
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['canonical_case_protocols','previously_exposed_visual_variant_cases','predeclared_original_fallback_case_ids']},indent=2))

if __name__=='__main__':main()
