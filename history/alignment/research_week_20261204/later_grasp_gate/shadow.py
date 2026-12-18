"""Replay logged motion to test later checks without issuing any new actions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import direct, shadow as first
from ..first_grasp_gate.fit import DETECTOR
from ..first_grasp_gate.monitor import prediction
from ..layout_support_diagnostic.closure_timing import read_bank
from .calibrate import CALIBRATION, HERE


LOCK = HERE/'shadow_lock.json'
SHARDS = 6


def obligation(commands, bank, attempts):
    """Use only drive commands before a possible check to attribute its donor."""
    times = sorted({r['tick'] for r in attempts.values() if r['tick'] < len(commands)})
    for tick in times:
        feasible = [e for e,seq in bank.items() if np.array_equal(seq[:tick],commands[:min(tick,len(seq))])]
        if not feasible:
            continue
        scheduled = [attempts.get(e) for e in feasible]
        if any(r is None or r['tick'] != tick or len(bank[e]) <= tick for e,r in zip(feasible,scheduled,strict=True)):
            continue
        starts = {r['close'] for r in scheduled}
        if len(starts) == 1:
            return dict(tick=tick,close=starts.pop(),compatible_clean_donors=sorted(feasible))
    return None


def freeze():
    fit, clean = read(CALIBRATION), read(HERE/'verified.json')
    assert clean['calibration'] == sha(CALIBRATION) and clean['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == h for p,h in clean['sources'].items())
    assert all(sha(Path(p)) == h for p,h in fit['sources'].items())
    plan, earlier = first.checked(), direct.contract()
    proof = direct.HERE/'direct_verified.json'
    outcome = read(proof)
    assert outcome['lock'] == sha(direct.LOCK) and outcome['new_rollouts'] == len(earlier['selected']) == 23
    assert len(plan['records']) == 320
    files = (CALIBRATION,HERE/'verified.json',DETECTOR,first.PLAN,direct.LOCK,proof,HERE/'protocol.md',
             Path(__file__),Path(first.__file__),HERE/'SHADOW.sbatch')
    permitted = sorted(int(t) for t,r in clean['contexts'].items() if r['qualified'])
    assert permitted
    write(LOCK,dict(sources={str(p):sha(p) for p in files},qualified_clean_tasks=permitted,
          partitions=[sorted(plan['records'])[i::SHARDS] for i in range(SHARDS)],scored_rollouts=0,
          plus_training_inputs=0))


def run(slot,out):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    lock = read(LOCK)
    assert all(sha(Path(p)) == h for p,h in lock['sources'].items())
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    fit, plan, early = read(CALIBRATION), first.checked(), direct.contract()
    detector = read(DETECTOR)
    actions_by_task,_,_ = read_bank()
    instruction_map = read(Path(plan['mapping']))['instruction_map']
    attempts = defaultdict(dict)
    for record in fit['attempts']:
        attempts[record['task']][record['episode']] = record
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv

    results = []
    for cid in lock['partitions'][slot]:
        old = plan['records'][cid]
        spec, receipt = old['case'], Path(old['receipt'])
        assert sha(receipt) == old['digest']
        r = read(receipt)
        task = instruction_map.get(r['first']['instruction'])
        answer = dict(case=cid,category=spec['category'],task=task,proposed_switch=None,stage=None)
        if cid in early['selected']:
            answer['reason']='first_return_already_used'
        elif r['choice'] != 'retrieval' or task not in lock['qualified_clean_tasks']:
            answer['reason']='not_qualified_retrieval'
        else:
            action_path = receipt.with_name('actions.npy')
            assert sha(action_path) == r['assets']['actions.npy']
            steps = np.load(action_path,allow_pickle=False)
            candidate = obligation(steps[:,6],actions_by_task[task],attempts[task])
            if candidate is None:
                answer['reason']='no_donor_consensus_at_a_late_check'
            else:
                tick, begin = candidate['tick'], candidate['close']
                poses = first.prefix_pose(spec,ControlEnv,steps,receipt,tick)
                state = prediction(poses,begin,tick,detector)
                if state['aperture_m'] < fit['floors'][str(task)] and not state['declared']:
                    answer['proposed_switch']=tick
                answer.update(reason='checked',stage=candidate,monitor=state,check_observation=poses[-1].tolist())
        results.append(answer)
        print(cid,answer['reason'],answer['proposed_switch'],flush=True)
    write(out/'verified.json',dict(lock=sha(LOCK),slot=slot,rows=results,plus_training_inputs=0,scored_rollouts=0))


def report():
    lock = read(LOCK)
    original = read(direct.HERE/'direct_verified.json')
    outcomes = {r['case']:r['guarded'] for r in original['rows']}
    rows, sources = [],{}
    for slot, ids in enumerate(lock['partitions']):
        path, = HERE.glob(f'shadow_{slot}_CPU_*/verified.json')
        result = read(path)
        assert result['lock'] == sha(LOCK) and result['slot'] == slot
        assert [r['case'] for r in result['rows']] == ids and result['scored_rollouts'] == 0
        rows.extend(result['rows'])
        sources[str(path)] = sha(path)
    assert len(rows) == len({r['case'] for r in rows}) == len(outcomes) == 320
    claimed = [r for r in rows if r['proposed_switch'] is not None]
    counts = Counter((r['category'],outcomes[r['case']]) for r in claimed)
    projected = {g:dict(earlier_successes=counts[g,True],earlier_failures=counts[g,False]) for g,_ in counts}
    write(HERE/'shadow_verified.json',dict(lock=sha(LOCK),sources=sources,rows=rows,
        disposition=dict(Counter(r['reason'] for r in rows)), opportunities=projected, scored_rollouts=0,plus_training_inputs=0))
    print('Later control opportunities; no policy scores',projected,flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run','report'))
    p.add_argument('--slot',type=int)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.slot,args.out)
    else:
        report()
