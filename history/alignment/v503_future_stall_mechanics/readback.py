"""Summarize saved physical traces following the aggregation field-name failure."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write

from .replay import BASE, PLAN, read


def main(job):
    plan = read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in plan['sources'].items())
    trace_dir = BASE/f'CPU_{job}'
    log = BASE/f'replay-{job}.log'
    assert "KeyError: 'first_move_2cm'" in log.read_text()
    traces, rows = {}, {}
    for arm,(metadata,commands,steps,success) in plan['pair'].items():
        path = trace_dir/f'{arm}.json'
        body = read(path)
        traces[arm] = body['samples']
        index = body['subjects'].index(plan['target'])
        assert body['movable'][index] and len(body['samples'])==steps+1
        assert sha(Path(metadata).with_name('actions.npy'))==commands
        contact = np.asarray([s[1][index] for s in body['samples']])
        positions = np.asarray([s[2][index] for s in body['samples']])
        assert positions.shape==(steps+1,3) and np.isfinite(positions).all()
        assert bool(all(body['samples'][-1][-1])) is success

        def first(condition):
            indices = np.flatnonzero(condition)
            return int(indices[0]) if len(indices) else None

        rows[arm] = dict(steps=steps,success=success,first_contact=first(contact>0),first_bilateral=first(contact==3),
                         first_move_2cm=first(np.linalg.norm(positions-positions[0],axis=1)>.02),
                         max_rise_metres=float(positions[:,2].max()-positions[0,2]),
                         final_goals=[dict(predicate=key,fulfilled=val) for key,val in zip(body['goals'],body['samples'][-1][-1],strict=True)],
                         trace=str(path),trace_sha256=sha(path),actions_sha256=commands)
    instant = plan['intervention_step']
    assert traces['native'][:instant+1]==traces['future_resample'][:instant+1]
    old, base = plan['existing_stage'], rows['native']
    assert all(old[k]==base[k] for k in ('first_contact','first_bilateral','first_move_2cm','success','steps'))
    assert abs(old['max_rise_m']-base['max_rise_metres'])<1e-8
    out = BASE/'verified.json'
    assert not out.exists()
    write(out,dict(utc=now(),job=job,plan=plan['identity_sha256'],case=plan['case']['case_id'],target=plan['target'],
                   intervention_step=instant,rows=rows,new_policy_scores=0,optimizer_updates=0,
                   cpu_process_status='both traces written; original aggregation failed on a field name',
                   recovered_without_replay=True,source_log=str(log),source_log_sha256=sha(log)))
    print(out,rows,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('job')
    args = parser.parse_args()
    assert args.job.isdecimal()
    main(args.job)
