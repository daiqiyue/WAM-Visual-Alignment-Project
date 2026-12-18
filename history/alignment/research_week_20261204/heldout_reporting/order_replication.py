"""Replicate the frozen clean appearance router with two clean training orders."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import traceback

from research_week_20261204.clean_appearance_router import replica_training
from . import confirm_execution as confirm


HERE = Path(__file__).resolve().parent
LOCK = HERE/'order_replication_lock.json'
RUNS = HERE/'order_replication_runs'
REPORT = HERE/'confirmation_results/verified.json'
ARMS = ('native', 'router')
ORDERS = tuple(str(seed) for seed in replica_training.SEEDS)
SCOPES = ('pilot', '0', '1')
read, sha, write = confirm.read, confirm.sha, confirm.write


def freeze():
    assert not LOCK.exists() and not RUNS.exists()
    confirm_id = sha(confirm.LOCK)
    parent = read(confirm.LOCK)
    result = read(REPORT)
    receipt = read(REPORT.with_name('shared_receipt.json'))
    assert receipt['files'][str(REPORT)] == sha(REPORT)
    assert result['lock']==confirm_id and result['true_rollouts']==480 and result['plus_training_inputs']==0
    checkpoints = read(confirm.original.LOCK)['checkpoints']
    old_development = read(confirm.original.LOCK)['records']
    assert set(parent['records']).isdisjoint(old_development)
    assert parent['checkpoint']==checkpoints['0'] and parent['plus_training_inputs']==0
    assert parent['seed']==7 and parent['step_limit']==520 and parent['warmup']==10
    inputs = [Path(__file__), HERE/'REPLICATE_ORDER.sbatch', HERE/'order_replication_protocol.md',
              HERE/'order_replication_report.py', HERE/'REPLICATE_ORDER_REPORT.sbatch',
              Path(replica_training.__file__), replica_training.PLAN, confirm.LOCK, confirm.original.LOCK,
              REPORT, REPORT.with_name('shared_receipt.json'), *confirm.shared_sources()]
    trained = {}
    for order in ORDERS:
        folder = replica_training.OUTPUT/f'order_{order}'
        exported = folder/'exported_endpoint.json'
        training, = folder.glob('*/completed.json')
        endpoint, lineage = read(exported), read(training)
        point = endpoint['point']
        assert endpoint['seed']==lineage['seed']==int(order) and endpoint['training']==sha(training)
        assert lineage['clean_only'] and lineage['new_rollouts']==0 and point['step']==replica_training.END
        assert point['exact_parameter_optimizer_rng_roundtrip'] and point['physical_action_roundtrip']
        assert point==checkpoints[order]['point'] and point['receipt']['sha256']==checkpoints[order]['digest']
        assert sha(Path(point['receipt']['path']))==checkpoints[order]['digest']
        trained[order] = checkpoints[order]
        inputs.extend((exported,training,Path(point['receipt']['path'])))

    references = {}
    for case_id, entry in sorted(parent['records'].items()):
        case = entry['case']
        sources = {}
        for arm in ARMS:
            matches = [confirm.condition_directory(home,arm)/'verified.json'
                       for home in confirm.RUNS.glob(f'GPU_*/{case_id}')]
            source, = (path for path in matches if path.is_file())
            data = read(source)
            assert data['execution']==confirm_id and data['checkpoint']==checkpoints['0']['digest']
            assert data['case']==case_id and data['condition']==data['method']==arm
            sources[arm] = str(source)
            inputs.append(source)
        native, router = (read(Path(sources[arm])) for arm in ARMS)
        assert native['first']==router['first']
        assert native['first']['post_warmup_simulator_state_sha256']==case['CPU_warm_physics_sha256']
        references[case_id] = dict(first=native['first'], router_actor=router['choice'], files=sources)

    cases = parent['records']
    groups = sorted({meta['case']['category'] for meta in cases.values()})
    assert len(groups)==8 and Counter(meta['case']['category'] for meta in cases.values())=={g:20 for g in groups}
    pilot = [next(cid for cid, ref in references.items()
                  if cases[cid]['case']['category']==g and ref['router_actor']=='retrieval')
             for g in ('Clean','Background Textures')]
    left, right = [], []
    for group in groups:
        available = sorted((cid for cid in cases if cases[cid]['case']['category']==group and cid not in pilot),
                           key=lambda cid: (cases[cid]['case']['task_index'],cid))
        if len(left)>len(right):
            right.extend(available[::2]); left.extend(available[1::2])
        else:
            left.extend(available[::2]); right.extend(available[1::2])
    assert len(left)==len(right)==79 and len(set(pilot+left+right))==160
    lock = dict(sources={str(path):sha(path) for path in dict.fromkeys(inputs)},parent=confirm_id,
                checkpoints=trained, controls=list(ARMS), cases=cases, references=references,
                shards=dict(zip(SCOPES,(pilot,left,right))), plus_training_inputs=0, optimizer_updates=0,
                order_zero_outcomes_already_exposed=True, replica_policy_rollouts_on_panel_before_lock=0,
                score_budget=len(cases)*len(ORDERS)*len(ARMS))
    write(LOCK,lock)
    print('Locked replica orders',sha(LOCK),'pilots',pilot,'planned new trajectories',lock['score_budget'],flush=True)


def existing(order_root, case, identity, checkpoint, reference):
    rows = {}
    for arm in ARMS:
        homes = order_root.glob(f"GPU_*/{case['case_id']}")
        paths = [confirm.condition_directory(home,arm)/'verified.json' for home in homes]
        verified = [p for p in paths if p.is_file()]
        if verified:
            source, = verified
            result = confirm.renderer.checked_arm(source,case,identity)
            assert result['condition']==result['method']==arm and result['checkpoint']==checkpoint
            assert result['first']==reference['first']
            actor = 'native' if arm=='native' else reference['router_actor']
            assert result['choice']==actor
            rows[arm] = result
    if 'router' in rows:
        assert set(rows)==set(ARMS)
        if rows['router']['choice']=='native':
            confirm.original.assert_same_trajectory(rows['native'],rows['router'])
    return rows


def run(order, scope):
    lock, identity = confirm.checked(LOCK), sha(LOCK)
    checkpoint = lock['checkpoints'][order]
    root = RUNS/f'order_{order}'
    root.mkdir(parents=True,exist_ok=True)
    output = root/f"GPU_{os.environ['SLURM_JOB_ID']}"
    names = lock['shards'][scope]
    output.mkdir()
    errors, completed = [], []
    with (root/f'{scope}.lock').open('a') as guard, confirm.live(checkpoint,output) as (allocation,policy,registration):
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ExitStack() as session:
            connection = None
            for cid in names:
                case = lock['cases'][cid]['case']
                reference = lock['references'][cid]
                prior = existing(root,case,identity,checkpoint['digest'],reference)
                if set(prior)==set(ARMS):
                    completed.append(cid)
                    continue
                home = output/cid
                home.mkdir()
                try:
                    if connection is None:
                        connection = session.enter_context(confirm.renderer.renderer(output/f'renderer_{len(errors)}',policy.ext.rt.mode))
                    process, pipe = connection
                    canonical = confirm.pre_action(pipe,case,reference['first'])
                    assert canonical==reference['first']
                    for arm in ARMS:
                        if arm in prior:
                            continue
                        first = prior['native']['first_packet'] if arm=='router' else None
                        result = confirm.run_arm(case,canonical,arm,arm,first,policy,registration,process,pipe,
                                                 confirm.condition_directory(home,arm),identity,checkpoint['digest'])
                        actor = reference['router_actor'] if arm=='router' else 'native'
                        assert result['choice']==actor
                        prior[arm] = result
                        print('Verified replication',order,scope,cid,arm,flush=True)
                    assert set(existing(root,case,identity,checkpoint['digest'],reference))==set(ARMS)
                    completed.append(cid)
                except Exception:
                    errors.append(cid)
                    write(home/'infrastructure_error.json',dict(case=cid, error=traceback.format_exc(), scored=False,
                                                                preserved_arms=sorted(prior)))
                    print('Replication infrastructure problem',order,scope,cid,flush=True)
                    session.close()
                    connection = None
    write(output/'completed.json',dict(lock=identity,order=order,scope=scope,completed=completed,failures=errors,
                                      job=allocation['JobId'],plus_training_inputs=0))
    assert not errors and set(completed)==set(names),errors


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run'))
    cli.add_argument('order',nargs='?',choices=ORDERS)
    cli.add_argument('scope',nargs='?',choices=SCOPES)
    args = cli.parse_args()
    if args.mode=='freeze':
        freeze()
    else:
        assert args.order is not None and args.scope is not None
        run(args.order,args.scope)
