"""Recompute simulator-state summaries from independently accepted archive replays."""

import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import numpy as np

from v33.common import now, sha, write

from .plan import BASE, checked, read


def first(signal):
    hits = np.flatnonzero(signal)
    return int(hits[0]) if len(hits) else None


def row(trace, commands, threshold):
    samples = trace['samples']
    assert len(samples) == len(commands)+1 and samples[0][0] is None
    assert [r[0] for r in samples[1:]] == (commands[:, 6] > 0).tolist()
    points = np.asarray([r[2] for r in samples])
    contacts = np.asarray([r[1] for r in samples])
    goals = np.asarray([r[3] for r in samples], dtype=bool)
    assert points.shape == (len(samples), len(trace['subjects']), 3) and np.isfinite(points).all()
    assert contacts.shape == points.shape[:2] and np.isin(contacts, [0, 1, 2, 3]).all()
    assert goals.shape == (len(samples), len(trace['goals']))
    assert set(trace['subject_bodies']) == {p[1] for p in trace['goals'] if len(p) > 1}
    assert set(trace['subject_bodies'].values()) == set(trace['subjects'])
    displacement = np.linalg.norm(points - points[0], axis=-1)
    by_subject = {}
    for i, name in enumerate(trace['subjects']):
        by_subject[name] = dict(movable=trace['movable'][i], contact_geoms=trace['goal_subject_contact_geom_counts'][i],
            first_finger_contact=first(contacts[:, i] > 0), first_bilateral_contact=first(contacts[:, i] == 3),
            bilateral_control_samples=int(np.count_nonzero(contacts[1:, i] == 3)),
            movement_over_2cm=first(displacement[:, i] >= threshold),
            max_body_displacement_metres=float(displacement[:, i].max()),
            max_vertical_rise_metres=float((points[:, i, 2]-points[0, i, 2]).max()))
    return dict(initial_goals=goals[0].tolist(), final_goals=goals[-1].tolist(),
                first_true=[first(goals[:, i]) for i in range(goals.shape[1])],
                goals=trace['goals'], subjects=by_subject, subject_bodies=trace['subject_bodies'],
                initial_subject_xyz=points[0].tolist())


def accept(job, shard, p):
    lines = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode,ElapsedRaw'], text=True)
    result, = [line.split('|') for line in lines.splitlines() if line.startswith(job+'|')]
    assert result[:3] == [job, 'COMPLETED', '0:0']
    out = BASE/f'GPU_{job}'
    done = read(out/'completed.json')
    assert done['shard'] == shard and done['plan'] == p['identity_sha256'] and done['job'] == job
    assert done['training_updates'] == done['new_scored_rollouts'] == 0
    assert set(done['cases']) == set(p['shards'][shard])
    measured = {}
    for label, expected in done['cases'].items():
        source = p['records'][label]
        case = source['case']
        folder = out/label
        assert sha(folder/'completed.json') == expected
        proof = read(folder/'completed.json')
        assert proof['case'] == label and proof['exact_start'] and proof['exact_termination']
        assert all(sha(folder/name) == h for name, h in proof['hash_sources'].items())
        assert sha(folder/'actions.npy') == proof['exact_action_sha256'] == source['actions_sha256']
        assert read(folder/'first_observation.json') == read(case['canonical_start_reference'])
        assert read(folder/'raw_initial_state_guard.json')['passed']
        meta = read(folder/'metadata.json')
        assert meta['status'] == 'completed' and meta['steps'] == source['steps'] and meta['success'] == source['success']
        assert meta['termination_reason'] == source['termination']
        trace = read(folder/'contact_trace.json')
        commands = np.load(folder/'actions.npy', allow_pickle=False)
        summary = row(trace, commands, p['movement_threshold_metres'])
        assert all(summary['final_goals']) == meta['success']
        measured[label] = dict(case=label, task=case['task_index'], success=meta['success'], steps=meta['steps'],
                               telemetry=summary, source=str(folder/'contact_trace.json'),
                               trace_sha256=proof['hash_sources']['contact_trace.json'])
    return dict(gpu_seconds=int(result[3]), job=job, rows=measured)


def compare(rows, p):
    paired = []
    for background, clean in p['paired_clean'].items():
        a, b = rows[background], rows[clean]
        x, y = a['telemetry'], b['telemetry']
        assert a['task'] == b['task'] and b['success']
        assert x['goals'] == y['goals'] and x['initial_goals'] == y['initial_goals']
        assert x['subject_bodies'] == y['subject_bodies']
        assert (x['subjects'].keys() == y['subjects'].keys() and
                np.allclose(x['initial_subject_xyz'], y['initial_subject_xyz'], rtol=0, atol=1e-10))
        moved = [name for name, v in y['subjects'].items() if v['movable'] and v['movement_over_2cm'] is not None]
        contacted = [name for name, v in y['subjects'].items() if v['first_finger_contact'] is not None]
        new_goal_indices = [i for i, start in enumerate(y['initial_goals']) if not start and y['final_goals'][i]]
        gained = [i for i in new_goal_indices if x['first_true'][i] is not None]
        absent = [name for name in contacted if x['subjects'][name]['first_finger_contact'] is None]
        delayed = [name for name in contacted if name not in absent and
                   x['subjects'][name]['first_finger_contact'] > y['subjects'][name]['first_finger_contact'] + p['contact_delay_steps']]
        paired.append(dict(background=background, clean=clean, task=a['task'], success=a['success'],
              any_new_goal=bool(gained), all_new_goals_seen_individually=set(gained)==set(new_goal_indices),
              missing_clean_goal_indices=sorted(set(new_goal_indices)-set(gained)),
              final_new_goals_retained=sum(x['final_goals'][i] for i in new_goal_indices),
              new_goals_clean=len(new_goal_indices), clean_contacted_subjects=contacted,
              absent_clean_contact_subjects=absent, more_than_30_steps_delayed_contact_subjects=delayed,
              clean_moved_subjects=moved,
              clean_moved_subjects_never_moved=[name for name in moved if x['subjects'][name]['movement_over_2cm'] is None],
              background_first_new_goal=min((x['first_true'][i] for i in gained), default=None)))
    assert len(paired)==40
    summary = {}
    for success in (False, True):
        group = [r for r in paired if r['success'] == success]
        times = [r['background_first_new_goal'] for r in group if r['background_first_new_goal'] is not None]
        summary['success' if success else 'failure'] = dict(cases=len(group), no_new_goal=sum(not r['any_new_goal'] for r in group),
            cases_with_any_missing_sampled_contact=sum(bool(r['absent_clean_contact_subjects']) for r in group),
            cases_with_any_delayed_sampled_contact=sum(bool(r['more_than_30_steps_delayed_contact_subjects']) for r in group),
            cases_with_any_object_never_moved_2cm=sum(bool(r['clean_moved_subjects_never_moved']) for r in group),
            cases_that_achieved_every_new_goal_at_separate_times=sum(r['all_new_goals_seen_individually'] for r in group),
            median_first_new_goal_when_present=median(times) if times else None)
    return dict(metrics=summary, pairs=paired)


def verify(args):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p = checked()
    names = ('smoke',) if len(args)==1 else ('smoke', 'early', 'late')
    runs = {name: accept(job, name, p) for name, job in zip(names, args, strict=True)}
    evidence = dict(utc=now(), plan=p['identity_sha256'], runs=runs, cpu_job=os.environ['SLURM_JOB_ID'],
                    new_scored_rollouts=0, training_updates=0)
    if len(runs)==3:
        rows = {k: row for v in runs.values() for k, row in v['rows'].items()}
        assert len(rows)==60
        evidence['paired_background'] = compare(rows, p)
        print(evidence['paired_background']['metrics'], flush=True)
    file = BASE / ('smoke_verified.json' if len(runs)==1 else 'verified.json')
    assert not file.exists()
    write(file, evidence)


if __name__ == '__main__':
    verify(sys.argv[1:])
