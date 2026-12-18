"""Read task stages on the original and guarded recorded action tapes."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys

from ..camera_geometry_gate.qualify import read, sha, write
from ..clean_appearance_router import official_failure_replay as replay
from ..layout_support_diagnostic import broad_failure_stages as earlier
from .direct import HERE, LOCK, contract
from .shadow import checked


SHARDS = 5
SUMMARY = HERE/'direct_verified.json'
PREVIOUS = earlier.HERE/'broad_stages_CPU_7601037/verified.json'


def trial(path):
    record = read(path)
    assets = {key:path.with_name(file) for key,file in (('actions','actions.npy'),('initial','initial_sim_state.npy'))}
    assert all(sha(p) == record['assets'][p.name] for p in assets.values())
    return record,dict(receipt=str(path),**{k:str(v) for k,v in assets.items()})


def run(root, shard):
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging
    import os

    direct, broad, scored = contract(), checked(), read(SUMMARY)
    assert scored['lock'] == sha(LOCK) and scored['plus_training_inputs'] == 0
    changed = [r for r in scored['rows'] if r['receipt']]
    assert len(changed) == scored['new_rollouts'] == len(direct['selected']) == 23
    prior = read(PREVIOUS)
    assert prior['plan'] == sha(earlier.PLAN) and prior['plus_training_inputs'] == prior['new_policy_rollouts'] == 0
    archived = read(earlier.PLAN)['cases']
    cached = {r['case']:r for r in prior['rows']}
    dest = root/f'shard_{shard}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    from libero.libero.envs.env_wrapper import ControlEnv

    torch.set_num_threads(1)
    rows = []
    for r in sorted(changed,key=lambda row:row['case'])[shard::SHARDS]:
        cid = r['case']
        lock = direct['selected'][cid]
        case = broad['records'][cid]['case']
        guard = Path(r['receipt'])
        assert read(guard)['source'] == sha(guard.with_name('verified.json'))
        old, path = trial(Path(lock['receipt']))
        new, new_path = trial(guard.with_name('verified.json'))
        assert old['first'] == new['first'] and old['success'] == r['original'] and new['success'] == r['guarded']
        if cid in cached:
            proof = cached[cid]
            assert proof['plan'] == prior['plan'] and archived[cid]['paths']['router']['receipt'] == path['receipt']
            original = proof['actors']['router']
        else:
            original = replay.replay(case,path,ControlEnv)
        guarded = replay.replay(case,new_path,ControlEnv)
        assert original['outcome'] == r['original'] and guarded['outcome'] == r['guarded']
        rows.append(dict(case=cid,category=case['category'],switch=lock['switch'],original=original,
                         guarded=guarded,reused_original=cid in cached))
        print('First-grasp switch physical readback',cid,original['outcome'],guarded['outcome'],flush=True)
    write(dest/'verified.json',dict(source=sha(SUMMARY),prior=sha(PREVIOUS),rows=rows))


def report(root):
    files = [root/f'shard_{i}/verified.json' for i in range(SHARDS)]
    results = [read(p) for p in files]
    assert all(r['source'] == sha(SUMMARY) and r['prior'] == sha(PREVIOUS) for r in results)
    rows = [r for result in results for r in result['rows']]
    assert len(rows) == len({r['case'] for r in rows}) == read(SUMMARY)['new_rollouts'] == 23
    stages = {}
    for arm in ('original','guarded'):
        stages[arm] = Counter(earlier.stage(goal,r[arm]['subjects']) for r in rows for goal in r[arm]['predicates']
                              if not goal['at_end'])
    write(root/'verified.json',dict(source=sha(SUMMARY),prior=sha(PREVIOUS),sources={str(p):sha(p) for p in files},
          rows=rows,stages=stages,archived_original_replays_reused=sum(r['reused_original'] for r in rows),
          plus_training_inputs=0,new_policy_rollouts=0))
    print('First-grasp switches remaining goal stages',stages,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('run','report'))
    cli.add_argument('root',type=Path)
    cli.add_argument('shard',type=int,nargs='?')
    args = cli.parse_args()
    if args.mode == 'run':
        run(args.root,args.shard)
    else:
        report(args.root)
