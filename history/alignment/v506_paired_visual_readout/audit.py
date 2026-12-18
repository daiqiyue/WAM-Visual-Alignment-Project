"""Audit real clean-window diagnostics and summarize value-pair sensitivity."""

from argparse import ArgumentParser
from math import isfinite
import subprocess

from v33.common import digest, now, sha, write

from .probe import BASE, PLAN, read


def main(job):
    state = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True)
    assert f'{job}|COMPLETED|0:0' in state.splitlines()
    plan = read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in plan['sources'].items())
    path = BASE/f'GPU_{job}/completed.json'
    result = read(path)
    assert result['plan']==plan['identity_sha256'] and result['job']==job and result['real_actor_unchanged']
    assert result['optimizer_updates']==result['new_rollouts']==result['plus_inputs']==0
    worlds = result['windows']
    assert len(worlds)==len(plan['samples'])==20
    summary = {view:[] for view in ('external','wrist')}
    for ordinal,(observed,source) in enumerate(zip(worlds,plan['samples'],strict=True)):
        assert (observed['window'],observed['episode'],observed['frame'])==(source['index'],source['spec']['episode_index'],source['spec']['frame'])
        assert len(observed['teacher_clip'])==4 and max(observed['teacher_clip'])==observed['frame']
        assert [r['layer'] for r in observed['readers']]==plan['readers']
        for row in observed['readers']:
            gradient = row['gradient_check']
            if ordinal==0:
                assert set(gradient)=={'k','v','native_input'} and all(isfinite(g) and g>0 for g in gradient.values())
            else:
                assert gradient is None
            for view, values in summary.items():
                metric = row[view]
                assert all(isfinite(x) for x in metric.values())
                assert abs(metric['joint_reindex']-metric['aligned'])<=5e-6
                values.append(metric['values_only_shift']-metric['aligned'])
    counts = {view:dict(n=len(values),increases=sum(x>0 for x in values),mean_delta=sum(values)/len(values))
              for view,values in summary.items()}
    output = BASE/'verified.json'
    assert not output.exists()
    write(output,dict(job=job,utc=now(),source=str(path),source_sha256=sha(path),plan=plan['identity_sha256'],
                      clean_windows=len(worlds),clean_episodes=len({r['episode'] for r in worlds}),counts=counts,
                      no_policy_updates=True,plus_inputs=0))
    print('PAIRED_VISUAL_READOUT_VERIFIED',counts,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('job')
    main(parser.parse_args().job)
