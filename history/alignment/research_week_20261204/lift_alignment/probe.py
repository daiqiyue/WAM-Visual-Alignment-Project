"""Compare an inserted upward command and timed wait after the same contact."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..layout_support_diagnostic import closure_timing as timing, contact_retention as retention


HERE = Path(__file__).resolve().parent
PLAN = HERE/'probe_lock.json'
CONTACTS = retention.HERE/'contact_retention_readback.json'
TRAJECTORIES = retention.HERE/'contact_retention_CPU_7601461'
PACKET = 8
ARMS = ('wait', 'lift')


def freeze():
    parent, reference = read(timing.LOCK), read(CONTACTS)
    archived = read(TRAJECTORIES/'verified.json')
    assert reference['source_sha256'] == sha(TRAJECTORIES/'verified.json')
    assert reference['original_policy_rollouts'] == 0 and reference['restored_contacts'] == 13
    _, events, files = timing.read_bank()
    amplitudes = []
    for task, group in events.items():
        bank = timing.BANK/f'task_{task}/library.npz'
        with np.load(bank, allow_pickle=False) as library:
            for episode, demo in group.items():
                if demo['split'] != 'train' or not demo['labels']:
                    continue
                contact = min(label['contact_step'] for label in demo['labels'])
                commands = library[f'e{episode}_cmd'][contact+2:contact+2+PACKET,:]
                choices = commands[(commands[:,2]>0) & (commands[:,6]>0),2]
                if choices.size:
                    amplitudes.append(float(np.median(choices)))
    amplitude = float(np.median(amplitudes))
    assert len(amplitudes) >= 100 and 0 < amplitude <= 1
    names = (Path(__file__), HERE/'PROBE.sbatch', HERE/'probe_protocol.md', timing.LOCK, retention.PLAN,
             CONTACTS, TRAJECTORIES/'verified.json', Path(timing.__file__), Path(retention.__file__))
    files.update({p:sha(p) for p in names})
    cases = []
    original = {r['case']:r['arms'] for r in read(timing.HERE/'closure_timing_CPU_7601260/verified.json')['rows']}
    for row in reference['rows']:
        cid, offset = row['case'], row['offset']
        expected = original[cid][str(offset)]
        first = expected['target_grasp_by_original_reopen']
        assert first is not None and not expected['outcome']
        stop = first+2
        states = TRAJECTORIES/cid/f'states_{offset}.npy'
        assert sha(states) == archived['sources'][str(states)]
        files[states] = sha(states)
        cases.append(dict(case=cid, offset=offset, insert_after=stop, known_states=str(states), target=parent['cases'][cid]['target']))
    assert len(cases)==13 and len({r['case'] for r in cases})==8
    write(PLAN, dict(sources={str(p):h for p,h in files.items()}, rows=cases, arms=list(ARMS), packet=PACKET,
                     command=amplitude, eligible_clean_training_episodes=len(amplitudes), plus_training_inputs=0,
                     scope='Physics-triggered counterfactual on previously exposed starts, never deployed.'))
    print('Locked clean vertical command amplitude', amplitude, 'from', len(amplitudes), 'episodes', flush=True)


def inserted_actions(tape, first, z):
    assert tape[first-1,6] > 0
    hold = np.zeros((PACKET,7), dtype=tape.dtype)
    hold[:,2] = z
    hold[:,6] = tape[first-1,6]
    result = np.concatenate((tape[:first], hold, tape[first:-PACKET]))
    assert len(result)==len(tape)
    np.testing.assert_array_equal(result[:first], tape[:first])
    np.testing.assert_array_equal(result[first+PACKET:], tape[first:-PACKET])
    return result


def case_run(env, plan, row, cases, out):
    cid, offset, index = row['case'], row['offset'], row['insert_after']
    ini = cases[cid]
    action_path, state_path = (Path(ini['reference'][key]) for key in ('actions','initial'))
    assert sha(action_path)==ini['reference']['digest'] and sha(state_path)==ini['reference']['initial_digest']
    baseline = timing.alter(np.load(action_path,allow_pickle=False),ini['original_close'],offset)
    initial = np.load(state_path,allow_pickle=False)
    source = np.load(row['known_states'],allow_pickle=False)
    variants = {}
    prefix = None
    for arm,z in zip(ARMS,(0,plan['command']),strict=True):
        tape = inserted_actions(baseline,index,z)
        samples = []
        trial = timing.counterfactual(retention.observer(env,ini['target'],samples),ini,tape,initial)
        track = np.asarray(samples)
        np.testing.assert_array_equal(track[:index+1],source[:index+1])
        if prefix is None:
            prefix = track[:index+1]
        else:
            np.testing.assert_array_equal(prefix,track[:index+1])
        points = track[index:min(index+PACKET+1,len(track))]
        delta = points[:,4]-points[0,4]
        prop = points[:,7]-points[0,7]
        target = ini['target']
        predicate = [g for g in trial['progress']['predicates'] if g['goal'][0].lower() in ('on','in') and g['goal'][1]==target]
        assert predicate
        variants[arm] = dict(start=trial['start'], outcome=trial['outcome'], steps=trial['steps'],
                             peak_object_height_cm=100*float(delta.max()), final_object_height_cm=100*float(delta[-1]),
                             final_wrist_height_cm=100*float(prop[-1]),
                             bilateral_last_three=bool(len(points)>=3 and np.all(points[-3:,1]==3)),
                             reached_target_placement=all(g['first_true_step'] is not None for g in predicate),
                             target_placement_at_end=all(g['at_end'] for g in predicate),
                             action_sha256=sha256(tape.tobytes()).hexdigest())
        np.save(out/f'{cid}_{offset}_{arm}_actions.npy',tape,allow_pickle=False)
        np.save(out/f'{cid}_{offset}_{arm}_states.npy',track,allow_pickle=False)
    write(out/f'{cid}_{offset}.json',dict(lock=sha(PLAN),case=cid,offset=offset,paired=variants,identical_observed_prefix=True))


def run(root, shard):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    plan = read(PLAN)
    assert all(sha(Path(p))==h for p,h in plan['sources'].items())
    cases = read(timing.LOCK)['cases']
    out = root/f'shard_{shard}'
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    for row in plan['rows'][shard::8]:
        case_run(env_wrapper.ControlEnv,plan,row,cases,out)


def report(root):
    plan=read(PLAN)
    paths=sorted(root.glob('shard_*/plus_long_*.json'))
    rows=[read(p) for p in paths]
    assert len(rows)==len(paths)==13 and all(row['lock']==sha(PLAN) and row['identical_observed_prefix'] for row in rows)
    assert {(r['case'],r['offset']) for r in rows}=={(r['case'],r['offset']) for r in plan['rows']}
    summaries={}
    for arm in ARMS:
        results=[row['paired'][arm] for row in rows]
        counts=Counter(r for item in results for r in ('outcome','reached_target_placement','target_placement_at_end','bilateral_last_three') if item[r])
        summaries[arm]=dict(peak_lift_2cm=sum(r['peak_object_height_cm']>=2 for r in results),
                           median_final_wrist_height_cm=float(np.median([r['final_wrist_height_cm'] for r in results])), **counts)
    sources=paths + sorted(root.glob('shard_*/*.npy'))
    assert len(sources)==13+4*13
    write(root/'verified.json',dict(lock=sha(PLAN), rows=rows, sources={str(p):sha(p) for p in sources}, summaries=summaries,
                                   intervention_pairs=13, independent_starts=8, policy_rollouts=0, plus_training_inputs=0))
    print(summaries,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run','report'))
    parser.add_argument('--root',type=Path)
    parser.add_argument('--shard',type=int)
    args=parser.parse_args()
    if args.mode=='freeze':
        freeze()
    elif args.mode=='run':
        run(args.root,args.shard)
    else:
        report(args.root)
