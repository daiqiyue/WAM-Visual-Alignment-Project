"""Does the actual starting action stay closer to its own than to the other physical start?"""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from research_week_20261204.first_action_sensitivity.analyze import STATE_FIELDS, trial, csv_out, sha, load
from research_week_20261204.verified_development import verified, STUDY, ALIGN

HERE=Path(__file__).resolve().parent
def main(arm):
    plan=load(HERE/'action_starts_plan.json')
    assert arm in plan['arms'] and all(sha(k)==h for k,h in plan['sources'].items())
    manifest=load(HERE.parent/'research_manifest.json')['existing_fixed_experiment']
    spec=load(ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json')
    cases={r['case_id']:dict(r,protocol=spec['identity_sha256']) for r in spec['cases']}
    sources={}
    rows=verified(arm,manifest,list(cases),sources)
    assert list(rows)==list(cases)
    actions={c:trial(r,cases[c]) for c,r in rows.items()}
    other={c:[k for k,r in rows.items() if r['suite']=='clean' and r['task_index']==t['task_index'] and r['init_state_id']!=t['init_state_id']][0]
           for c,t in rows.items() if t['suite']=='plus'}
    vision={r['case']:r for r in csv.DictReader((HERE/'starts_GPU_7548429/baseline_outcomes.csv').open())}
    old={r['case']:r for r in csv.DictReader((HERE.parent/'mean_component_actions/GPU_7546957/cases.csv').open()) if r['mode']=='sham'}
    result=[]; exact=0
    for cid,alt in other.items():
        row=rows[cid]
        clean=f"clean_t{row['task_index']:02}_i{row['init_state_id']:02}"
        a,b,c=[actions[k] for k in (cid,clean,alt)]
        assert all(a[k]==b[k] for k in STATE_FIELDS) and b['warm_state']!=c['warm_state']
        assert a['instruction']==c['instruction'] and all(len(v['actions'])==8 for v in (a,b,c))
        # All three trial() calls above verify identical actual reset, video and action noise seeds.
        x,y,z=[v['actions'].astype(np.float64) for v in (a,b,c)]
        r=dict(case=cid,task=row['task_index'],category=row['category'],correct_clean=clean,other_clean=alt,
               success=int(row['success']),teacher_matched=int(vision[cid]['full_teacher']))
        for name,s in [('translation',slice(0,3)),('rotation',slice(3,6))]:
            direct=np.abs(x[:,s]-y[:,s]).mean(); alternative=np.abs(x[:,s]-z[:,s]).mean()
            r[name+'_own']=direct;r[name+'_other']=alternative;r[name+'_closer']=int(direct<alternative)
            r[name+'_tie']=int(direct==alternative);r[name+'_clean_separation']=np.abs(y[:,s]-z[:,s]).mean()
            if arm=='mean_none':
                assert direct==float(old[cid]['native_'+name])
                exact+=1
        result.append(r)
    assert len(result)==120 and (arm!='mean_none' or exact==240)
    out=HERE/(arm+'_actions_CPU_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    csv_out(out/'cases.csv',result)
    summary=[]
    for cat in sorted({r['category'] for r in result}):
        g=[r for r in result if r['category']==cat]
        for mode in ('translation','rotation'):
            summary.append(dict(category=cat,measure=mode,trials=len(g),correct=sum(r[mode+'_closer'] for r in g),
                                ties=sum(r[mode+'_tie'] for r in g),visual_correct=sum(r['teacher_matched'] for r in g),
                                visual_correct_action_other=sum(r['teacher_matched'] and not r[mode+'_closer'] and not r[mode+'_tie'] for r in g),
                                action_correct_control_failed=sum(r[mode+'_closer'] and not r['success'] for r in g),
                                success=sum(r['success'] for r in g)))
    csv_out(out/'summary.csv',summary)
    (out/'completed.json').write_text(json.dumps(dict(plan_sha256=sha(HERE/'action_starts_plan.json'),arm=arm,matched_physical_starts=120,
        identical_opening_RNG=[7,7,8],reference_distances_reproduced=exact,verified_sources=sources,rollouts_added=0,
        files={p.name:sha(p) for p in out.glob('*.csv')}),indent=2))
    print(summary,flush=True)

if __name__=='__main__':
    main(sys.argv[1])
