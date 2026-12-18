"""New neural trials only for cases with a measured semantic-render input change."""
from pathlib import Path
from v24.semantic_visibility_fix3.common import ROOT,LEGACY,read,sha,digest,write_new

HERE=Path(__file__).resolve().parent


def gate():
    from v24.semantic_visibility_fix3.common import gate as parent_gate
    parent=parent_gate();plan=read(HERE/'evidence/plan.json')
    assert digest({k:v for k,v in plan.items() if k!='identity_sha256'})==plan['identity_sha256']
    assert plan['semantic_fix_plan_sha256']==parent['identity_sha256']
    audit=read(HERE.parent/'evidence/audit_admission.json');assert audit['passed']
    assert sha(HERE.parent/'evidence/audit_admission.json')==plan['audit_admission_sha256']
    assert {(c['setting'],c['task_index']) for c in plan['cases']}=={(r['setting'],r['task_index']) for r in audit['affected']}
    assert all(sha(p)==h for p,h in plan['sources'].items())
    for m in plan['models']:assert sha(m['checkpoint'])==m['sha256']
    return plan
