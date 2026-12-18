"""Read first-object acquisition and placement from existing action trajectories."""

from collections import defaultdict
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from research_week_20261204.clean_appearance_router import official_failure_replay as archived
from .first_grasp_control import ARMS, HERE, LOCK, read, sha, write


REPORT = HERE/'first_grasp_control_results/verified.json'
ACTORS = ('router',*ARMS)


def first_true(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None


def progress(trace, role, opening):
    body = trace.subject_bodies[role]
    column = trace.names.index(body)
    samples = trace.samples
    closed_bilateral = np.asarray([bool(r[0]) and r[1][column]==3 for r in samples[:opening+1]])
    xyz = np.asarray([r[2][column] for r in samples])
    moved = np.linalg.norm(xyz[:opening+1]-xyz[0],axis=1)>.02
    goal_columns = [j for j,p in enumerate(trace.goals) if p[1]==role]
    assert goal_columns
    placed = np.asarray([all(r[-1][j] for j in goal_columns) for r in samples])
    stable = closed_bilateral[2:] & closed_bilateral[1:-1] & closed_bilateral[:-2]
    first = first_true(stable)
    return dict(stable_bilateral_start=first,first_move_2cm=first_true(moved),
                contact_and_motion=bool(np.any(stable & moved[2:])),
                reached_planned_release=len(samples)>opening+1,
                initially_placed=bool(placed[0]),first_placed=first_true(placed),
                placed_by_release_plus_16=bool(placed[:opening+17].any()),terminal_placed=bool(placed[-1]))


def run():
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    report = read(REPORT)
    lock = read(LOCK)
    assert report['lock']==sha(LOCK) and report['actual_rollouts']==80 and report['plus_training_inputs']==0
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0,str(VENDOR))
    from libero.libero.envs import env_wrapper
    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    torch.set_num_threads(1)
    output = HERE/f"first_grasp_physics_CPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir()
    prepare_simulator_logging(output)
    rows, sources = [], {}
    for record in report['rows']:
        if not any(record[f'{arm}_changed'] for arm in ARMS):
            continue
        case = lock['cases'][record['case']]
        reference = read(Path(record['shared_receipt']).with_name('refresh.json'))['effect']
        row = dict(case=record['case'],category=record['category'],first_role=reference['role'],
                   donor=reference['donor'],release=reference['release'],arms={})
        starts = []
        for arm in ACTORS:
            receipt = Path(record[f'{arm}_receipt'])
            source = read(receipt)
            assert source['case']==record['case'] and int(source['success'])==record[arm]
            starts.append(source['first'])
            assets = {k:receipt.with_name(k) for k in ('actions.npy','initial_sim_state.npy')}
            assert all(sha(p)==source['assets'][k] for k,p in assets.items())
            sources.update({str(receipt):sha(receipt),**{str(p):source['assets'][k] for k,p in assets.items()}})
            paths = dict(receipt=str(receipt),actions=str(assets['actions.npy']),initial=str(assets['initial_sim_state.npy']))
            with patch.object(archived,'progress',lambda t: progress(t,reference['role'],reference['release'])):
                row['arms'][arm] = archived.replay(case,paths,env_wrapper.ControlEnv)
        assert starts[0]==starts[1]==starts[2]
        rows.append(row)
        write(output/f"{record['case']}.json",row)
        print('Verified first-object action replay',record['case'],flush=True)
    group = defaultdict(list)
    for row in rows:
        group[row['category']].append(row)
    metrics = ('contact_and_motion','placed_by_release_plus_16','terminal_placed','outcome')
    summary = {cat:{arm:{key:sum(r['arms'][arm][key] for r in selected) for key in metrics}
                    for arm in ACTORS} for cat,selected in group.items()}
    write(output/'verified.json',dict(report=sha(REPORT),lock=sha(LOCK),sources=sources,rows=rows,summary=summary,
                                      physical_replays=len(rows)*len(ACTORS),new_rollouts=0,plus_training_inputs=0))
    print(summary,flush=True)


if __name__=='__main__':
    run()
