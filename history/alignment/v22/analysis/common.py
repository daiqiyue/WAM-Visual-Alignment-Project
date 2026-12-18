"""CPU-only fixed presentation and unfiltered video evidence; original results read-only."""
from pathlib import Path
from v22.common import HERE as BASE,ROOT,read,sha,digest,checked
from v22.evaluation.common import source_gate,ORDER,LABELS,GROUPS
from v21.training_common import completed

HERE=Path(__file__).resolve().parent
EVAL=BASE/'evaluation'


def gate():
    training,old,source=source_gate()
    plan=checked(HERE/'plan.json')
    assert plan['training_plan_sha256']==training['identity_sha256']
    assert plan['evaluation_source_sha256']==source['identity_sha256']
    assert plan['validation142_plan_sha256']==read(BASE/'validation71/offline_plan.json')['identity_sha256']
    assert plan['cases']==old['evaluation_cases']
    return plan


def actual_control():
    plan=gate();summary=read(EVAL/'summary.json')
    completed(summary['CPU_job'])
    assert summary['new_valid_trials']==40 and summary['reused_valid_trials']==80
    assert summary['evaluation_source_sha256']==plan['evaluation_source_sha256']
    assert summary['training_plan_sha256']==plan['training_plan_sha256']
    assert summary['all40_pre_action_canonical_guards_passed']
    for path,expected in summary['metadata_sha256'].items():assert sha(path)==expected,path
    return plan,summary
