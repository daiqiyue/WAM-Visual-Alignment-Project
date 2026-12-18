"""Lock full training scope only after actual smoke admission and artifact review."""
import datetime
import json
from pathlib import Path
from v23.common import HERE as BASE,ROOT,gate,read,sha,digest,checked
from v21.training_common import completed

HERE=Path(__file__).resolve().parent

def main():
    training,_=gate();proof=read(BASE/'smoke_admission.json');review=read(BASE/'smoke_review_decision.json')
    assert proof['passed'] and proof['phase']=='smoke' and review['allow_fixed5000']
    assert proof['plan_sha256']==review['plan_sha256']==training['identity_sha256']
    completed(proof['CPU_job'])
    assert {m['phase'] for m in proof['models']}=={'global_parity','smoke'}
    for m in proof['models']:assert m['passed'] and m['steps']==16;completed(m['GPU_job'])
    sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),BASE/'plan.json',BASE/'smoke_admission.json',BASE/'smoke_review_decision.json']}
    value=dict(state='frozen_full5000_after_actual_smoke_review',created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_plan_sha256=training['identity_sha256'],initialize='Fresh identical C0; never inherit global or balanced smoke parameters',
        full_updates=5000,resource_override=dict(time='04:00:00',GPUs=1,GPU='H100',CPU=8,mem='96G'),
        comparison_priority=dict(vs_new_aug=dict(minimum_net_OOD_gains=2,minimum_net_positive_tasks=2,clean_nonregression=True),
            vs_new_uniform_Memory=dict(minimum_net_OOD_gains=2,minimum_net_positive_tasks=2,clean_nonregression=True),
            meaning='Both only prioritize replication; diagnostic v22 contrast cannot establish alignment benefit'),
        planned_control='Only40 fixed exposed development cases; v21 Aug/uniform80 read-only; v22global40 additional read-only diagnostic; no final/reserved use',
        checkpoint_selection='Fixed5000 in advance',formal_or_reserved=False,goal_achieved=False,sources=sources)
    value['identity_sha256']=digest(value)
    with (HERE/'scope.json').open('x') as f:f.write(json.dumps(value,indent=2)+'\n')
    checked(HERE/'scope.json');print(json.dumps({k:v for k,v in value.items() if k!='sources'},indent=2))

if __name__=='__main__':main()
