"""Independently check the completed CPU fallback and compare its RGB reference."""

from math import isfinite
from pathlib import Path
from statistics import median
import subprocess

from v33.common import now, sha, write
from v513_short_phase_teacher.probe import checked, read


HERE = Path(__file__).resolve().parent
JOB = '7258063'


def main():
    state = subprocess.check_output(
        ['sacct','-X','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode'],text=True
    )
    assert f'{JOB}|COMPLETED|0:0' in state.splitlines()
    path = HERE/'verified.json'
    if not path.exists():
        print('CPU fallback did not take over; retain original V100 job',flush=True)
        return
    result,plan = read(path),checked()
    assert result['job']==JOB and result['original_plan']==plan['identity_sha256']
    assert result['source_sha256']==sha(HERE/'probe.py')
    assert result['optimizer_updates']==result['new_rollouts']==result['plus_inputs']==0
    assert len(result['rows'])==len(plan['samples'])==10 and result['duration_wall_seconds']>0
    rgb_path = HERE.parent/'v513_short_phase_teacher/raw_rgb_verified.json'
    rgb = read(rgb_path)
    assert rgb['plan']==plan['identity_sha256'] and rgb['optimizer_updates']==rgb['new_rollouts']==0
    assert all(sha(path)==value for path,value in rgb['input_video_sha256'].items())
    by_episode = {row['episode']:row for row in rgb['rows']}
    measured = []
    for row,spec in zip(result['rows'],plan['samples'],strict=True):
        assert all(row[k]==spec[k] for k in ('episode','task','endpoints'))
        assert isfinite(row['gram_max_error']) and row['gram_max_error']<=5e-4
        assert (row['views'] is None)==(spec['endpoints'] is None)
        if row['views'] is not None:
            assert len(row['views'])==2 and row['episode'] in by_episode
            for view in row['views']:
                assert all(isfinite(v) for v in view.values() if v is not None)
                assert view['between']>=0 and view['same_current_cadence_change']>=0
                assert abs(view['between']-view['same_current_cadence_change']-view['gap'])<1e-12
                if view['ratio'] is not None:
                    assert abs(view['ratio']-view['between']/view['same_current_cadence_change'])<1e-10
            measured.append(row)
    assert len(measured)==8
    comparison = {}
    for i,camera in enumerate(('external','wrist')):
        teacher = [row['views'][i] for row in measured]
        colors = [by_episode[row['episode']]['views'][camera] for row in measured]
        values = dict(separated=sum(v['gap']>0 for v in teacher),median_gap=median(v['gap'] for v in teacher),
                      median_ratio=median(v['ratio'] for v in teacher if v['ratio'] is not None))
        assert values==result['summary'][camera]
        comparison[camera] = dict(teacher=values,rgb=rgb['summary'][camera],
                                  teacher_higher_ratio=sum(a['ratio'] is not None and b['ratio'] is not None and a['ratio']>b['ratio']
                                                           for a,b in zip(teacher,colors,strict=True)))
    output = HERE/'independent_verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),job=JOB,result_sha256=sha(path),rgb_source_sha256=sha(rgb_path),
                      clean_episodes=10,measured=8,unavailable=2,comparison=comparison,
                      actual_wall_seconds=result['duration_wall_seconds'],optimizer_updates=0,new_rollouts=0))
    print('CPU_TEACHER_INDEPENDENTLY_VERIFIED',comparison,flush=True)


if __name__=='__main__':
    main()
