"""Audit causal alarms on old actions without scoring a new controller."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import shadow as earlier
from ..layout_support_diagnostic.closure_timing import read_bank
from . import direct, hold_loss


HERE = hold_loss.HERE
CALIBRATION = HERE/'hold_loss_CPU_7610320'/'verified.json'
LOCK = HERE/'hold_loss_shadow_lock.json'


def freeze():
    clean = read(CALIBRATION)
    panel = earlier.checked()
    first = read(direct.EARLIER)
    later = read(HERE/'direct_verified.json')
    first_lock = earlier.PLAN.parent/'direct_lock.json'
    assert clean['train_episodes'] == 308 and clean['validation_episodes'] == 70
    assert clean['plus_training_inputs'] == first['plus_training_inputs'] == later['plus_training_inputs'] == 0
    assert first['lock'] == sha(first_lock) and later['lock'] == sha(direct.LOCK)
    assert all(sha(Path(p)) == h for p,h in clean['sources'].items())
    sources = [Path(__file__), HERE/'HOLD_LOSS_SHADOW.sbatch', CALIBRATION, earlier.PLAN, first_lock,
               direct.EARLIER, direct.LOCK, HERE/'direct_verified.json',hold_loss.DETECTOR]
    switches = {}
    for row in first['rows']:
        if row['receipt']:
            p = Path(row['receipt'])
            proof = read(p)
            assert proof['case'] == row['case'] and proof['lock'] == first['lock']
            switches[row['case']] = proof['identity_prefix']
            sources.append(p)
    for row in later['rows']:
        if row['new_direct_receipt']:
            p = Path(row['new_direct_receipt'])
            proof = read(p)
            assert proof['case'] == row['case'] and proof['lock'] == later['lock']
            assert row['case'] not in switches
            switches[row['case']] = proof['tick']
            sources.append(p)
    assert len(switches) == 27 and len(panel['records']) == 320
    thresholds = {k:v['threshold_m'] for k,v in clean['per_task'].items() if v['qualified']}
    write(LOCK,dict(sources={str(p):sha(p) for p in sources},switches=switches,eligible=thresholds,
          cases=sorted(panel['records']), plus_training_inputs=0,new_policy_scores=0))


def matching_donor_until(actions, donors, limit):
    """Return latest packet where a matching donor is still in control."""
    stop = 0
    for sequence in donors.values():
        if len(sequence) < 32:
            continue
        known = min(len(sequence),limit)
        mismatches = np.flatnonzero(actions[:known,6] != sequence[:known])
        equal_until = int(mismatches[0]) if len(mismatches) else known
        # The emitted packet at this tick must still belong to the donor.
        stop = max(stop,min(equal_until,len(sequence)-1))
    return stop//8*8


def run(task, out):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    lock, panel = read(LOCK), earlier.checked()
    assert all(sha(Path(p)) == h for p,h in lock['sources'].items())
    bank, _, _ = read_bank()
    model = read(hold_loss.DETECTOR)
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv

    cases = [id for id in lock['cases'] if panel['records'][id]['case']['task_index'] == task]
    rows = []
    for cid in cases:
        item = panel['records'][cid]
        case, receipt = item['case'],Path(item['receipt'])
        row = dict(case=cid,category=case['category'],checked_through=None,proposal=None)
        assert sha(receipt) == item['digest']
        proof = read(receipt)
        bound = lock['eligible'].get(str(task))
        if bound is None or proof['choice'] != 'retrieval':
            row['reason'] = 'task_not_qualified' if bound is None else 'native_branch'
        else:
            path = receipt.with_name('actions.npy')
            assert sha(path) == proof['assets'][path.name]
            actions = np.load(path,allow_pickle=False)
            cutoff = min(len(actions),lock['switches'].get(cid,len(actions)))-1
            stop = matching_donor_until(actions,bank[task],cutoff)
            if stop < 32:
                row['reason'] = 'no_eligible_donor_prefix'
            else:
                poses = earlier.prefix_pose(case,ControlEnv,actions,receipt,stop)
                candidates = hold_loss.alarms(actions[:stop,6],poses,model)
                hit = next((point for point in candidates if point['drop_m']>bound),None)
                if hit:
                    tick = hit['tick']
                    alive = [e for e,v in bank[task].items() if np.array_equal(v[:min(tick,len(v))],
                                                                              actions[:min(tick,len(v)),6])]
                    if not alive or not all(len(bank[task][e]) > tick for e in alive):
                        row['reason'] = 'donor_boundary_ambiguous'
                    else:
                        row['proposal'] = dict(hit,compatible_clean_donors=alive,threshold_m=bound)
                row['checked_through'] = stop
                row.setdefault('reason','checked')
        rows.append(row)
        print('Hold-loss shadow',cid,row['reason'],None if not row['proposal'] else row['proposal']['tick'],flush=True)
    write(out/'verified.json',dict(lock=sha(LOCK),task=task,rows=rows,new_policy_scores=0,plus_training_inputs=0))


def report():
    lock = read(LOCK)
    later = {row['case']:row for row in read(HERE/'direct_verified.json')['rows']}
    rows,sources = [],{}
    for task in range(10):
        path, = HERE.glob(f'hold_loss_shadow_{task}_CPU_*/verified.json')
        result = read(path)
        assert result['lock'] == sha(LOCK) and result['task'] == task and result['new_policy_scores'] == 0
        rows.extend(result['rows'])
        sources[str(path)] = sha(path)
    assert sorted(row['case'] for row in rows) == lock['cases']
    proposals = [dict(r,currently_successful=bool(later[r['case']]['later_grasp'])) for r in rows if r['proposal']]
    reasons = dict(Counter(r['reason'] for r in rows))
    write(HERE/'hold_loss_shadow_verified.json',dict(lock=sha(LOCK),reasons=reasons,proposals=proposals,rows=rows,
          sources=sources,new_policy_scores=0,plus_training_inputs=0))
    print('Causal shadow only', reasons,
          {k:sum(r['currently_successful'] == k for r in proposals) for k in (True,False)},flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run','report'))
    cli.add_argument('--task',type=int)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.task,args.out)
    else:
        report()
