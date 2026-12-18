"""Prespecified40-case normalization diagnostic; no new rollouts or selection."""
import datetime
import json
import os
from pathlib import Path
import numpy as np
from v13.orchestration.audit import audit_case,paired,write_csv
from v21.training_common import completed
from .common import HERE,ROOT,read,sha,selected_plan,source_gate,shard_out

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    result=read(HERE/'summary.json');completed(result['CPU_job'])
    assert result['new_valid_trials']==40 and result['all40_pre_action_canonical_guards_passed']
    plan=selected_plan();_,_,source=source_gate()
    from v22.evaluation.common import selected_plan as previous_plan
    previous=previous_plan();assert previous['cases']==plan['cases']
    refs=read(HERE/'references.json')['diagnostic_v22_records'];assert len(refs)==40
    pairs=[]
    for ref in refs:
        assert sha(ref['metadata'])==ref['metadata_sha256']
        case=next(c for c in plan['cases'] if c['case_id']==ref['case_id'])
        shard=next(i for i,r in enumerate(source['shards']) if case['case_id'] in r['case_ids'])
        _,new=audit_case(plan,plan['models'][0],shard_out(shard),case)
        _,old=audit_case(previous,previous['models'][0],Path(ref['metadata']).parents[2],case)
        pairs.append(dict(paired(old,new,case,'v22_global_weighting'),method='v23_time_balanced_weighting',
            reference_metadata=ref['metadata'],new_metadata=str(shard_out(shard)/case['suite']/case['case_id']/'metadata.json')))
    summary=[]
    for group in ['Clean','OOD','Light','Background','Sensor']:
        part=[p for p in pairs if (p['suite']=='plus' if group=='OOD' else p['category']==plan['category_display_map'][group])]
        assert len(part)==(30 if group=='OOD' else 10)
        summary.append(dict(group=group,trials=len(part),v22_successes=sum(p['control_success'] for p in part),
            v23_successes=sum(p['method_success'] for p in part),
            gains=[p['case_id'] for p in part if p['comparison']=='gain'],losses=[p['case_id'] for p in part if p['comparison']=='loss']))
    write_csv(HERE/'paired_v22_normalization_diagnostic.csv',pairs)
    value=dict(status='completed_prespecified_v22_normalization_diagnostic',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),summary=summary,new_rollouts=0,
        interpretation='vs negative v22 is diagnostic only; alignment benefit requires matched Aug/uniform controls and replication; no causal guarantee',
        formal_or_reserved=False,goal_achieved=False)
    with (HERE/'v22_normalization_diagnostic.json').open('x') as f:f.write(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value,indent=2))

if __name__=='__main__':main()
