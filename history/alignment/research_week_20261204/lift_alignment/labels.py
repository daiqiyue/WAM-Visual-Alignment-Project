"""Measure target motion during naturally occurring clean lift commands."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

from v318_original_grasp_events import labels as clean

from ..background_carry_correction.early_visual import RetryRangeFile
from ..camera_geometry_gate.qualify import ALIGN, read, sha, write


HERE = Path(__file__).resolve().parent
PLAN = HERE / 'labels_lock.json'
PACKET = 8
LIFT = 0.01
MAX_DELAY = 48
RATIO = 0.5
RELATIVE_LIMIT = 0.02


def freeze():
    prior = clean.checked()
    receipt_path = clean.BASE / 'verified.json'
    proof = read(receipt_path)
    assert proof['plan'] == prior['identity_sha256'] and proof['original_clean_only'] and proof['no_policy_updates']
    selection, files = {}, {str(path): sha(path) for path in (Path(__file__), clean.PLAN, Path(clean.__file__),
                     receipt_path, HERE / 'LABELS.sbatch', HERE / 'protocol.md', ALIGN.parent / 'dataset_split_v3.json')}
    for task, spec in sorted(prior['tasks'].items()):
        path, = clean.BASE.glob(f'CPU_*_t{task}/completed.json')
        assert sha(path) == proof['sources'][str(path)]
        assert 'libero_10' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
        files[str(path)] = sha(path)
        task_records = read(path)['rows']
        assert [(r['episode'], r['split'], r['raw_demo']) for r in task_records] == [
            (r['episode'], r['split'], r['raw_demo']) for r in spec['records']]
        selected = {}
        for row in task_records:
            episode = str(row['episode'])
            if not row['labels']:
                selected[episode] = dict(reason='no_verified_first_movable_contact')
                continue
            start = min(label['contact_step'] for label in row['labels'])
            targets = {label['target'] for label in row['labels'] if label['contact_step'] == start}
            if len(targets) != 1:
                selected[episode] = dict(reason='ambiguous_first_movable_target')
                continue
            target, = targets
            selected[episode] = dict(target=target, first_contact=start)
        selection[task] = selected
    assert sum(map(len, selection.values())) == 379
    write(PLAN, dict(sources=files, donors=selection, prior_identity=prior['identity_sha256'],
                     packet_steps=PACKET, wrist_min_rise_m=LIFT, max_delay_from_close=MAX_DELAY,
                     required_rise_ratio=RATIO, relative_drift_limit_m=RELATIVE_LIMIT, plus_training_inputs=0))


def checked():
    plan = read(PLAN)
    assert all(sha(Path(path)) == h for path,h in plan['sources'].items())
    assert (plan['packet_steps'], plan['wrist_min_rise_m'], plan['max_delay_from_close'],
            plan['required_rise_ratio'], plan['relative_drift_limit_m']) == (PACKET,LIFT,MAX_DELAY,RATIO,RELATIVE_LIMIT)
    assert plan['plus_training_inputs'] == 0
    return plan


def windows(actions, poses, contact):
    closed = actions[:, 6] > 0
    starts = np.flatnonzero(closed & ~np.r_[False, closed[:-1]])
    end_at = min(contact + 1, len(closed) - 1)
    valid_starts = starts[starts <= end_at]
    if not closed[end_at] or not len(valid_starts):
        return None, []
    onset = int(valid_starts[-1])
    candidates = [frame for frame in range(PACKET, min(len(poses), onset+MAX_DELAY+1), PACKET)
                  if frame-PACKET >= onset and closed[onset:frame].all() and poses[frame, 2]-poses[frame-PACKET, 2] >= LIFT]
    return onset, candidates


def episode(env, demo, record, spec, donor):
    from robosuite.utils.transform_utils import quat2axisangle
    from v149_background_contact_replay.replay import Trace, touching

    result = dict(task=spec['task'], episode=record['episode'], split=record['split'], raw_demo=record['raw_demo'], frames=[])
    if 'reason' in donor:
        return dict(result, reason=donor['reason'])
    raw_actions = demo['actions'][:]
    path = ALIGN.parent / record['source_input']
    assert sha(path) == record['source_input_sha256']
    with np.load(path, allow_pickle=False) as proof:
        np.testing.assert_array_equal(raw_actions[proof['raw_frames']], proof['expert_actions'])
    actions = raw_actions[1:]
    poses = np.c_[demo['obs/ee_states'][:], demo['obs/gripper_states'][:]][:len(actions)]
    assert len(poses) == len(actions) and poses.shape[1] == 8 and np.isfinite(poses).all()
    onset, candidates = windows(actions, poses, donor['first_contact'])
    result.update(target=donor['target'], planned_close=onset, candidate_count=len(candidates), dropped_registration=0)
    if not candidates:
        return result
    xml = demo.attrs['model_file']
    xml = xml.decode() if isinstance(xml, bytes) else xml
    env.reset_from_xml_string(clean.probe.relocated(xml, (clean.probe.mine.VENDOR/'libero/libero').resolve()))
    trace = Trace(env)
    column = trace.names.index(trace.subject_bodies[donor['target']])
    assert trace.movable[column]
    states = demo['states'][:]
    assert len(states) == len(raw_actions) and states.shape[1] == len(env.get_sim_state())
    snapshots = {}
    for i in sorted({f-offset for f in candidates for offset in (PACKET,2,1,0)}):
        obs = env.set_init_state(states[i+1])
        observed = np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()), obs['robot0_gripper_qpos']]
        if not clean.qualified(observed, poses[i], spec['limits']):
            continue
        d = env.sim.data
        pairs = [(d.contact[k].geom1,d.contact[k].geom2) for k in range(d.ncon)]
        bits, = touching(pairs, *trace.finger_geoms, [trace.targets[column]])
        snapshots[i] = d.body_xpos[trace.bodies[column]].copy(), bits
    for frame in candidates:
        past = frame-PACKET
        if any(i not in snapshots for i in (past, frame-2,frame-1,frame)):
            result['dropped_registration'] += 1
            continue
        wrist_delta = poses[frame,:3]-poses[past,:3]
        object_delta = snapshots[frame][0]-snapshots[past][0]
        drift = float(np.linalg.norm(object_delta-wrist_delta))
        lifted = bool(object_delta[2] >= RATIO*wrist_delta[2] and drift <= RELATIVE_LIMIT)
        result['frames'].append(dict(frame=frame, past=past, wrist_delta_m=wrist_delta.tolist(),
             object_delta_m=object_delta.tolist(), relative_drift_m=drift, lift=lifted,
             stable_bilateral_at_end=all(snapshots[i][1] == 3 for i in range(frame-2,frame+1)),
             spans_first_verified_contact=past < donor['first_contact'] <= frame,
             starts_after_first_verified_contact=past >= donor['first_contact']))
    return result


def run(root, task):
    import h5py
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan = checked()
    prior = clean.checked()
    assert prior['identity_sha256'] == plan['prior_identity']
    spec = dict(prior['tasks'][str(task)], task=task)
    out = root/f'task_{task}'
    out.mkdir(parents=True)
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(ALIGN.parent/'phase1/configs/libero')
    sys.path.insert(0, str(clean.probe.mine.VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(spec['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    env.seed(0)
    env.reset()
    rows=[]
    try:
        with RetryRangeFile(spec['url'], byte_limit=192*1024**2) as stream, h5py.File(stream,'r') as archive:
            for record in spec['records']:
                donor = plan['donors'][str(task)][str(record['episode'])]
                row = episode(env, archive['data'][record['raw_demo']], record, spec, donor)
                rows.append(row)
                print('Registered clean lift windows', task, row['episode'], len(row['frames']), flush=True)
            used=stream.downloaded
    finally:
        env.close()
    write(out/'completed.json', dict(lock=sha(PLAN), task=task, rows=rows, raw_bytes=used, plus_training_inputs=0))


def stats(rows):
    occurrences = Counter()
    by_task = {}
    for task in range(10):
        group = [r for r in rows if r['task']==task]
        flags = [f for r in group for f in r['frames']]
        negative = [r for r in group if any(not f['lift'] for f in r['frames'])]
        positive = [r for r in group if any(f['lift'] for f in r['frames'])]
        late_negative = [r for r in group if any(not f['lift'] and f['starts_after_first_verified_contact'] for f in r['frames'])]
        counts = dict(episodes=len(group), windows=len(flags), positive_windows=sum(f['lift'] for f in flags),
                      negative_windows=sum(not f['lift'] for f in flags), positive_episodes=len(positive),
                      negative_episodes=len(negative), post_contact_negative_episodes=len(late_negative),
                      episodes_with_bilateral_contact_at_window_end=sum(any(f['stable_bilateral_at_end'] for f in r['frames']) for r in group),
                      dropped_registration=sum(r.get('dropped_registration',0) for r in group))
        by_task[str(task)] = counts
        occurrences.update(counts)
    return dict(occurrences, by_task=by_task, negative_tasks=sum(r['negative_episodes']>0 for r in by_task.values()),
                both_classes_tasks=sum(r['negative_windows']>0 and r['positive_windows']>0 for r in by_task.values()))


def report(root):
    checked()
    paths = sorted(root.glob('task_*/completed.json'))
    all_tasks = [read(p) for p in paths]
    assert {v['task'] for v in all_tasks} == set(range(10)) and len(all_tasks) == 10
    assert all(v['lock']==sha(PLAN) and v['plus_training_inputs']==0 for v in all_tasks)
    rows=[r for v in all_tasks for r in v['rows']]
    assert len({r['episode'] for r in rows})==len(rows)==379
    summary = {part:stats([r for r in rows if r['split']==part]) for part in ('train','validation')}
    assert [summary[p]['episodes'] for p in ('train','validation')]==[308,71]
    promote = all(summary[p]['negative_episodes']>=minimum and summary[p]['negative_tasks']>=3
                  for p,minimum in (('train',20),('validation',5)))
    write(root/'verified.json', dict(lock=sha(PLAN), sources={str(p):sha(p) for p in paths}, summary=summary,
                                     readout_label_coverage_pass=promote, new_policy_rollouts=0, plus_training_inputs=0))
    print('Original clean lift coverage', {k:{f:v for f,v in values.items() if f!='by_task'} for k,values in summary.items()},
          'fit coverage passes', promote, flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze','run','report'))
    parser.add_argument('--root', type=Path)
    parser.add_argument('--task', type=int)
    args=parser.parse_args()
    if args.mode=='freeze':
        freeze()
    elif args.mode=='run':
        run(args.root,args.task)
    else:
        report(args.root)
