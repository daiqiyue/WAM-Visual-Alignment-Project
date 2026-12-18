"""Audit trigger frequency and task-paired control outcomes on the exposed panel."""

from collections import Counter
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..grasp_reapproach import early_native_return
from .development import HERE, LOCK


ARMS = ('original','current_old_head','current_aligned_head')


def analyze(rows, arm, reference, expected_tasks):
    counts = Counter()
    paired = Counter()
    denominators = Counter()
    for r in rows:
        a, b = bool(r['outcomes'][arm]), bool(r['outcomes'][reference])
        counts.update(n=1, measured_successes=a, reference_successes=b, gains=a and not b, losses=b and not a)
        denominators[r['task']] += 1
        paired[r['task']] += int(a)-int(b)
    assert set(denominators)==expected_tasks
    tasks = sorted(expected_tasks)
    draws = np.random.default_rng(61207).integers(0,len(tasks),size=(20000,len(tasks)))
    numerator = np.array([paired[t] for t in tasks])
    denominator = np.array([denominators[t] for t in tasks])
    delta = 100*numerator[draws].sum(1)/denominator[draws].sum(1)
    return dict(counts,delta_pp=100*(counts['gains']-counts['losses'])/counts['n'],
                descriptive_task_resample_95pp=np.quantile(delta,(.025,.975)).tolist())


def main():
    source = HERE/'development_verified.json'
    plan, verified = read(LOCK),read(source)
    assert verified['lock']==sha(LOCK) and verified['plus_training_inputs']==0
    assert len(verified['rows'])==len({r['case'] for r in verified['rows']})==320
    assert {r['case'] for r in verified['rows']}==plan['cases'].keys()
    rows, triggers = [], Counter()
    for row in verified['rows']:
        case, category = row['case'],row['category']
        record = plan['cases'][case]
        assert record['category']==category and record['success']==row['original']
        results = dict(original=row['original'])
        for arm,state in row['arms'].items():
            new = state['source']
            results[arm] = state['success']
            if new is None:
                assert record['choice']=='native' and state['success']==row['original']
                continue
            assert record['choice']=='retrieval' and new['success']==state['success']
            triggers[category,arm,'direct'] += 1
            if new['switch'] is not None:
                selected = [r for r in new['checks'] if r['tick']==new['switch']]
                assert len(selected)==1 and selected[0]['offset_m']>selected[0]['limit_m']
                triggers[category,arm,'switched'] += 1
            else:
                assert state['success']==row['original']
        rows.append(dict(case=case,category=category,task=record['case']['task_index'],outcomes=results))
    assert sum(v for (_,_,key),v in triggers.items() if key=='direct')==verified['direct']
    pairs = [('original',a) for a in plan['arms']]
    if set(plan['arms'])==set(ARMS[1:]):
        pairs.append(tuple(ARMS[1:]))
    categories = sorted({r['category'] for r in rows})
    by_category = {}
    for ref, arm in pairs:
        result = {}
        for category in [*categories,'OOD']:
            members = [r for r in rows if (r['category']!='Clean' if category=='OOD' else r['category']==category)]
            result[category] = analyze(members,arm,ref,set(range(10)))
        by_category[f'{arm}_vs_{ref}'] = result
    intervention = {c:{a:{k:triggers[c,a,k] for k in ('switched','direct')} for a in plan['arms']}
                    for c in categories}
    prior_timing = early_native_return.OUT/'verified.json'
    known = read(prior_timing)
    assert known['diagnostic_only'] and known['plus_training_inputs']==0 and len(known['rows'])==16
    current = {r['case']:r for r in verified['rows']}
    opportunities = []
    for item in known['rows']:
        row = current[item['case']]
        tick, role = item['timing']['tick'],item['timing']['role']
        assert item['original']==row['original']
        arms = {}
        for a,state in row['arms'].items():
            record = state['source']
            assert record is not None
            arms[a] = dict(switch=record['switch'],success=state['success'],
                           matching_checkpoint=[r for r in record['checks'] if r['tick']==tick and r['role']==role])
        opportunities.append(dict(case=item['case'],tick=tick,role=role,
                                  oracle_gain=item['early'] and not item['original'],arms=arms))
    write(HERE/'development_readback.json',dict(source=sha(source),lock=sha(LOCK),comparisons=by_category,
          intervention=intervention,prior_timing_source=sha(prior_timing),prior_timing_development_only=opportunities,
          resampling_unit='task',resampling_seed=61207,plus_training_inputs=0))
    print({k:{'clean':v['Clean'],'ood':v['OOD']} for k,v in by_category.items()},flush=True)


if __name__=='__main__':
    main()
