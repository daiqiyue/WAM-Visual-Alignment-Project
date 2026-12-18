"""Factor the effect of restoring both visual views inside and after the learned grasp gate."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from research_week_20261204.causal_approach.gate import OnlineGate, read, sha
from v415_visual_recovery_bound import probe as twin

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
ALIGN = WEEK.parent
ARMS = ('during', 'after', 'continuous')
GATES = WEEK / 'causal_approach/stage_7551412/parameters.json'


def save(path, record):
    staged = path.with_suffix('.tmp')
    staged.write_text(json.dumps(record, indent=2))
    staged.replace(path)


def freeze():
    plan = read(twin.ARCHIVE)
    reference = read(ALIGN / 'v184_query_free_wrist_policy/development/summary.json')
    native = {r['case_id']: r for r in reference['rows']
              if r['arm'] == 'query_free_wrist_alignment' and r['category'] == 'Background Textures'}
    assert len(native) == 40
    point = read(twin.PLAN)['source_checkpoint']
    names = read(WEEK / 'motion_direct/clean_motion_weights.json')['instruction_map']
    cases = {}
    for key, row in sorted(native.items()):
        old = plan['cases'][key]
        case = old['case']
        spec = case['spec']
        first = read(case['canonical_start_reference'])
        assert old['raw'] and sha(case['canonical_start_reference']) == case['canonical_reference_sha256']
        assert row['policy_seed'] == 7 and row['checkpoint_sha256'] == point['receipt']['sha256']
        assert sha(old['actions']) == old['actions_sha256'] == row['executed_action_array_sha256']
        assert sha(old['metadata']) == old['metadata_sha256'] == row['metadata_sha256']
        assets = twin.ASSETS
        cases[key] = dict(old, gate_task=names[first['instruction']], native_success=int(row['success']),
                          plus_bddl=str(assets/'bddl_files/libero_10'/(spec['name']+'.bddl')),
                          clean_bddl=str(assets/'bddl_files/libero_10'/(spec['base_task_name']+'.bddl')),
                          raw_init=str(assets/'init_files/libero_10'/(spec['base_task_name']+'.pruned_init')))
    # The clean demonstration task order and the development task order can differ.
    for t in range(10):
        assert sum(r['case']['task_index'] == t for r in cases.values()) == 4
    src = [Path(__file__), HERE/'protocol.md', GATES, Path(twin.__file__),
           WEEK/'causal_approach/gate.py', HERE/'GPU.sbatch', twin.ARCHIVE,
           ALIGN/'v184_query_free_wrist_policy/development/summary.json',
           WEEK/'motion_direct/clean_motion_weights.json', twin.PLAN]
    save(HERE/'lock.json',dict(cases=cases,sources={str(p):sha(p) for p in src},point=point))


def uses_clean(arm, step, trigger):
    return trigger is not None and ((arm in ('during', 'continuous') and step < trigger+24)
                                   or (arm in ('after', 'continuous') and step >= trigger+24))


def trial(rt, env_class, record, arm, raw_init, commands, params):
    case = record['case']
    ref = read(case['canonical_start_reference'])
    instruction = ref['instruction']
    gate = OnlineGate(params)
    history, sent = [], []
    diverged = False
    prefix = 0
    trigger_hash = None
    if hasattr(rt, 'reference_cache'):
        rt.reference_cache.clear()
    with ExitStack() as stack:
        def create(path):
            env = env_class(bddl_file_name=path,camera_heights=256,camera_widths=256)
            stack.callback(env.close)
            return env, twin.initialize(env, raw_init)
        plus, raw = create(record['plus_bddl'])
        clean, pristine = create(record['clean_bddl'])
        twin.same_physics(plus,clean)
        start = twin.observe(raw,instruction)
        actual = dict(image_sha256=twin.array_hash(start.image),wrist_sha256=twin.array_hash(start.wrist_image),
                      proprio_sha256=twin.array_hash(start.proprio),instruction=instruction,
                      post_warmup_simulator_state_sha256=twin.array_hash(twin.physics(plus)))
        assert actual == ref, ('initial state/image',case['case_id'],actual,ref)
        np.testing.assert_array_equal(twin.physics(plus),np.load(record['initial']))
        for step in range(twin.HORIZON):
            if step % twin.BLOCK == 0:
                cur = twin.observe(raw,instruction)
                other = twin.observe(pristine,instruction)
                np.testing.assert_array_equal(cur.proprio,other.proprio)
                if gate.trigger is None:
                    gate.advance(cur.proprio)
                use = uses_clean(arm,step,gate.trigger)
                seed = twin.BASE_SEED + step//twin.BLOCK
                # Replay only the verified common prefix. Compute the native block at the switch.
                if gate.trigger == step:
                    check = twin.predict(rt,cur,seed)
                    n = min(twin.BLOCK,len(commands)-step)
                    np.testing.assert_array_equal(check[:n],commands[step:step+n])
                    trigger_hash = twin.array_hash(twin.physics(plus))
                if not use and not diverged and gate.trigger is None:
                    block = commands[step:step+twin.BLOCK]
                else:
                    block = twin.predict(rt,other if use else cur,seed)
                history.append(dict(step=step,seed=seed,clean=use,command=twin.array_hash(block),
                                    physics=twin.array_hash(twin.physics(plus))))
            a = block[step%8]
            if not diverged:
                assert step < len(commands)
                if np.array_equal(a,commands[step]):
                    prefix += 1
                else:
                    assert use, ('unexpected native divergence',case['case_id'],step)
                    diverged = True
            sent.append(a.copy())
            raw,pristine,done,success=twin.step_pair(plus,clean,a)
            if done or success:
                break
        if not diverged:
            assert len(sent)==len(commands) and int(success)==record['native_success']
        assert success or done or len(sent)==520
        return dict(case=case['case_id'],task=case['task_index'],arm=arm,native=record['native_success'],
                    success=int(success),steps=len(sent),trigger=gate.trigger,trigger_physics=trigger_hash,
                    exact_prefix=prefix,switched_chunks=sum(h['clean'] for h in history),
                    history=history,initial=actual,done=bool(done)),np.asarray(sent)


def run(tasks, retry):
    import torch
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging
    from research_week_20261204.final_wrist_alignment.deploy import FrozenActor
    twin.allocation()
    assert 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    lock = read(HERE/'lock.json')
    assert all(sha(p)==h for p,h in lock['sources'].items())
    gates=read(GATES)
    job=os.environ['SLURM_JOB_ID']
    out=HERE/('GPU_'+job)
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH']=str(twin.ROOT/'alignment/configs/libero_plus')
    sys.path.insert(0,str(twin.VENDOR))
    bind_egl_to_current_cuda(out/'binding')
    from libero.libero.envs import OffScreenRenderEnv,env_wrapper
    assert Path(env_wrapper.__file__).is_relative_to(twin.VENDOR)
    reused={}
    for old_id in retry:
        prior=HERE/('GPU_'+old_id)
        for p in prior.glob('*_verified.json'):
            r=read(p)
            assert r['lock']==sha(HERE/'lock.json') and sha(r['actions'])==r['actions_sha256']
            reused[r['case'],r['arm']]=r
    rows=[]
    with TemporaryDirectory() as temp, torch.no_grad():
        actor=FrozenActor(Path(temp)/'actor')
        assert actor.point['fingerprint']==lock['point']['fingerprint']
        for key,record in lock['cases'].items():
            if record['case']['task_index'] not in tasks:continue
            commands=np.load(record['actions'])
            assert sha(record['actions'])==record['actions_sha256']
            raw_init=torch.load(record['raw_init'],map_location='cpu',weights_only=False)[record['case']['spec']['init_state_id']]
            assert twin.array_hash(np.asarray(raw_init,dtype=np.float64))==record['raw']
            for arm in ARMS:
                if (key,arm) in reused:
                    rows.append(reused[key,arm]);continue
                result,actions=trial(actor.rt,OffScreenRenderEnv,record,arm,raw_init,commands,gates[str(record['gate_task'])])
                path=out/f'{key}_{arm}.npy'
                np.save(path,actions,allow_pickle=False)
                result.update(lock=sha(HERE/'lock.json'),actions=str(path),actions_sha256=sha(path))
                save(out/f'{key}_{arm}_verified.json',result)
                rows.append(result)
                print('verified',key,arm,len(actions),flush=True)
        actor.verify()
    assert len(rows)==12*len(tasks)
    save(out/'completed.json',dict(rows=[(r['case'],r['arm'],r['actions_sha256']) for r in rows],
                                   job=job,tasks=tasks,lock=sha(HERE/'lock.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tasks',type=int,nargs='+')
    parser.add_argument('--reuse',nargs='*',default=[])
    args=parser.parse_args()
    if args.tasks is None:
        assert not (HERE/'lock.json').exists()
        freeze()
    else:
        run(args.tasks,args.reuse)
