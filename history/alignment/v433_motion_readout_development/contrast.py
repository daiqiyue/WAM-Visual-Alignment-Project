"""Compare location-specific effects within the complete direct paired cohort."""

from pathlib import Path

import numpy as np

from . import evaluate as exp


def run():
    source=exp.BASE/'verified_280.json'
    payload=exp.read(source)
    assert payload['causal_history_verified'] and payload['new_optimizer_updates']==0 and len(payload['rows'])==280
    causal, shifted=({r['case']:r for r in payload['rows'] if r['arm']==arm} for arm in exp.ARMS)
    assert causal.keys()==shifted.keys() and len(causal)==140
    for case in causal:
        assert all(causal[case][k]==shifted[case][k] for k in ('task','category','v398'))
    rng=np.random.default_rng(433)
    result={}
    for name in ('Clean','Plus','Light Conditions','Background Textures','Sensor Noise'):
        keys=[case for case,row in causal.items() if row['category']==name or (name=='Plus' and row['category']!='Clean')]
        pairs=[(case,causal[case],shifted[case]) for case in keys]
        tasks=sorted({c['task'] for _,c,_ in pairs})
        avg=np.array([np.mean([int(c['success'])-int(s['success']) for _,c,s in pairs if c['task']==task]) for task in tasks])
        draws=100*avg[rng.integers(len(tasks),size=(20_000,len(tasks)))].mean(axis=1)
        result[name]=dict(cases=len(pairs),causal=sum(c['success'] for _,c,_ in pairs),
                          shifted=sum(s['success'] for _,_,s in pairs),v398=sum(c['v398'] for _,c,_ in pairs),
                          causal_over_shifted=[i for i,c,s in pairs if c['success'] and not s['success']],
                          shifted_over_causal=[i for i,c,s in pairs if s['success'] and not c['success']],
                          task_descriptive_95pp=np.quantile(draws,[.025,.975]).tolist())
    assert [result[name]['cases'] for name in result]==[20,120,40,40,40]
    history=exp.BASE.parent/'reports/native784_coverage_after_spectrum_20261122.json'
    difficult=exp.read(history)['remaining_cases']
    assert len(difficult)==38 and all(case in causal and not causal[case]['v398'] for case in difficult)
    hard={label:[c for c in difficult if by_case[c]['success']] for label,by_case in (('causal',causal),('shifted',shifted))}
    target=exp.BASE/'direct_contrast.json'
    assert not target.exists()
    exp.write(target,dict(source_sha256=exp.sha(source),historic_cohort_sha256=exp.sha(history),
                          comparisons=result,newly_solved_historic_failures=hard))
    print('CAUSAL_OVER_SHIFTED_DIRECT',result,hard,flush=True)


if __name__=='__main__':
    run()
