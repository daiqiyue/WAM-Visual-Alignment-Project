"""Read task phases on all remaining OOD failures and all changed trajectories."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

from ..camera_geometry_gate.qualify import read, sha, write
from ..clean_appearance_router import official_failure_replay
from ..first_grasp_gate.physical_readback import trial
from ..first_grasp_gate.residual_stage_readback import obligations
from . import confirm


HERE = confirm.HERE
SOURCE = HERE/'verified.json'
LOCK = HERE/'residual_physics_lock.json'
SHARDS = 6


def freeze():
    result, plan = read(SOURCE), confirm.checked()
    assert result['lock'] == sha(confirm.LOCK) and len(result['rows']) == 159
    sources = {str(p):sha(p) for p in (SOURCE, confirm.LOCK, Path(__file__), HERE/'RESIDUAL_PHYSICS.sbatch',
                                      Path(official_failure_replay.__file__), Path(obligations.__code__.co_filename))}
    cases = {}
    for row in result['rows']:
        cid = row['case']
        remaining = row['category'] != 'Clean' and row['guarded'] == 0
        switched = row['switch'] is not None
        if not remaining and not switched:
            continue
        arms = ['guarded','router'] if switched else ['router']
        receipts = {}
        for arm in arms:
            p = Path(row['receipts'][arm])
            evidence, assets = trial(p)
            assert evidence['execution'] == result['lock'] and evidence['case'] == cid
            assert evidence['condition'] == arm and evidence['success'] == bool(row[arm])
            receipts[arm] = str(p)
            sources[str(p)] = sha(p)
            for name in ('actions','initial'):
                file = Path(assets[name])
                sources[str(file)] = sha(file)
        cases[cid] = dict(case=plan['records'][cid]['case'],switch=row['switch'],remaining=remaining,
                          receipts=receipts,all_failed=not any(row[a] for a in confirm.ARMS))
    assert sum(r['remaining'] for r in cases.values()) == 26
    assert sum(r['switch'] is not None for r in cases.values()) == result['candidate_direct_rollouts'] == 11
    write(LOCK,dict(sources=sources,cases=cases,shards=[sorted(cases)[i::SHARDS] for i in range(SHARDS)],
          physical_truth_for_diagnosis_only=True,new_policy_rollouts=0,plus_training_inputs=0))


def run(slot,out):
    import torch
    from expanded_plus.protocol import CONFIG,VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    plan = read(LOCK)
    assert all(sha(Path(p)) == h for p,h in plan['sources'].items())
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv

    rows = []
    for cid in plan['shards'][slot]:
        item = plan['cases'][cid]
        analyses = {}
        for arm,path in item['receipts'].items():
            record,spec = trial(Path(path))
            result = official_failure_replay.replay(item['case'],spec,ControlEnv)
            assert result['outcome'] == record['success']
            analyses[arm] = result
        active = analyses.get('guarded',analyses['router'])
        failures = obligations(active) if item['remaining'] else []
        rows.append(dict(case=cid,category=item['case']['category'],switch=item['switch'],
                         all_failed=item['all_failed'],remaining=item['remaining'],unmet=failures,arms=analyses))
        print('Verified independent physical stage',cid,len(failures),flush=True)
    write(out/'verified.json',dict(lock=sha(LOCK),slot=slot,rows=rows,
                                  new_policy_rollouts=0,plus_training_inputs=0))


def report():
    plan = read(LOCK)
    rows,sources = [],{}
    for slot,expected in enumerate(plan['shards']):
        p, = HERE.glob(f'residual_{slot}_CPU_*/verified.json')
        shard = read(p)
        assert shard['lock'] == sha(LOCK) and shard['slot'] == slot and shard['new_policy_rollouts'] == 0
        assert [r['case'] for r in shard['rows']] == expected
        rows.extend(shard['rows'])
        sources[str(p)] = sha(p)
    assert {r['case'] for r in rows} == plan['cases'].keys()
    remaining = [r for r in rows if r['remaining']]
    common = [r for r in remaining if r['all_failed']]
    assert len(remaining) == 26 and len(common) == 20
    result = {}
    for name,subset in (('all_remaining',remaining),('all_three_failed',common)):
        result[name] = dict(cases=len(subset),failures_by_category=dict(Counter(r['category'] for r in subset)),
             goal_stages=dict(Counter(g['stage'] for r in subset for g in r['unmet'])),
             case_stages=dict(Counter(stage for r in subset for stage in {g['stage'] for g in r['unmet']})))
    write(HERE/'residual_physics_verified.json',dict(lock=sha(LOCK),sources=sources,metrics=result,rows=rows,
                                                    new_policy_rollouts=0,plus_training_inputs=0))
    print('Remaining independent OOD task phases',result,flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run','report'))
    p.add_argument('--slot',type=int)
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    if a.mode == 'freeze':
        freeze()
    elif a.mode == 'run':
        run(a.slot,a.out)
    else:
        report()
