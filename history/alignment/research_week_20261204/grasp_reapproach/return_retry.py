"""Test a finite, aligned grasp retry before the native continuation."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import direct as first
from ..layout_support_diagnostic.closure_timing import read_bank
from .run import BANK, HORIZON, HERE, Primitive, load_bank


WEEK = HERE.parent
LOCK = HERE/'return_retry_lock.json'
WARM = BANK.parent/'warm_7556340'/'verified.json'
CONTACT = WEEK.parent/'v320_contact_lead_visual_probe'/'plan.json'
PARENT = WEEK/'later_grasp_gate'/'direct_verified.json'
FIRST_RESULT = first.HERE/'direct_verified.json'
LATER_LOCK = PARENT.with_name('direct_lock.json')
ARMS = ('clean_target_retry','dino_target_retry')
LIMIT = 520


def freeze():
    broad, base = first.checked(), first.contract()
    first_result, parent = read(FIRST_RESULT), read(PARENT)
    assert parent['plus_training_inputs'] == first_result['plus_training_inputs'] == 0
    assert first_result['lock'] == sha(first.LOCK) and parent['lock'] == sha(LATER_LOCK)
    known = {r['case']:r for r in first_result['rows']}
    combined = {r['case']:r for r in parent['rows']}
    assert len(known) == len(combined) == 320 and len(base['selected']) == 23
    sources = [Path(__file__), HERE/'return_retry_protocol.md', HERE/'RETURN_RETRY_GPU.sbatch', WARM,
               CONTACT, first.LOCK, first.PLAN, FIRST_RESULT, PARENT, LATER_LOCK,
               Path(first.__file__), Path(Primitive.__init__.__code__.co_filename)]
    _, events, labels = read_bank()
    roles, banks, clean_locations = {}, {}, {}
    assets = read(WARM)['assets']
    raw = read(CONTACT)
    for task in sorted({r['task'] for r in base['selected'].values()}):
        role, = {s['target'] for s in raw['tasks'][str(task)]['samples'] if s['split'] == 'train'}
        path = BANK/f'task_{task}'/'bank.npz'
        assert sha(path) == assets[str(path)]
        examples = load_bank(path)
        assert all(events[task][r['episode']]['split'] == 'train' for r in examples)
        assert all(any(label['target'] == role for label in events[task][r['episode']]['labels']) for r in examples)
        roles[str(task)] = role
        banks[str(task)] = str(path)
        clean_locations[str(task)] = np.median([r['point'] for r in examples],axis=0).tolist()
        sources.append(path)
    cases = {}
    for cid, row in base['selected'].items():
        marker = Path(known[cid]['receipt'])
        proof = read(marker)
        guarded = marker.with_name('verified.json')
        assert proof['source'] == sha(guarded) and proof['identity_prefix'] == row['switch']
        assert int(proof['after']) == known[cid]['guarded'] == combined[cid]['later_grasp']
        for path in (Path(row['receipt']), Path(row['native']), guarded):
            sources.append(path)
        cases[cid] = dict(task=row['task'], switch=row['switch'], monitor=row['monitor'],
                         observation=row['check_observation'], guarded=str(guarded), native=row['native'],
                         parent_success=bool(proof['after']))
    smoke = sorted(cases)[0]
    clean = min(cid for cid,r in known.items() if r['category']=='Clean' and r['guarded'])
    reference = broad['records'][clean]['receipt']
    native = [p for p in read(first.RECEIPTS)['receipts'] if f'/{clean}/native/' in p]
    native_path, = [p for p in native if read(Path(p))['condition']=='native']
    sources.extend((Path(reference),Path(native_path)))
    cases[clean] = dict(task=broad['records'][clean]['case']['task_index'],switch=None,guarded=reference,
                        native=native_path,parent_success=True)
    rest = sorted(set(cases)-{smoke,clean})
    groups = [[clean,smoke],*(rest[i:i+3] for i in range(0,len(rest),3))]
    write(LOCK,dict(sources={**{str(p):sha(p) for p in sources}, **{str(p):d for p,d in labels.items()}},
                    cases=cases, groups=groups, smoke=smoke, clean=clean, banks=banks, roles=roles,
                    clean_locations=clean_locations, checkpoint=base['checkpoint'], arms=list(ARMS),
                    plus_training_inputs=0, step_limit=LIMIT, retry_commands=HORIZON))


def checked():
    plan = read(LOCK)
    assert all(sha(Path(p)) == h for p,h in plan['sources'].items())
    assert plan['plus_training_inputs'] == 0 and tuple(plan['arms']) == ARMS
    assert (plan['step_limit'],plan['retry_commands']) == (LIMIT,HORIZON)
    return plan


def trained_target(episode, close, stop):
    contact = [(l['contact_step'],l['target']) for l in episode['labels'] if close <= l['contact_step'] < stop]
    if not contact:
        return None
    start = min(t for t,_ in contact)
    roles = {name for t,name in contact if t==start}
    return next(iter(roles)) if len(roles)==1 else None


class Retry:
    def __init__(self, policy, native, plan, banks, events):
        self.policy,self.native = policy,native
        self.plan,self.banks,self.events = plan,banks,events
        self.guard = first.LiveGuard(policy,self.after_trigger)
        self.reset(ARMS[0])

    def reset(self, arm):
        self.arm = arm
        self.guard.reset()
        self.primitive = None
        self.assessed = False
        self.decision = None
        self.packets = 0

    def prepare(self, current):
        task = self.policy.names[current.instruction]
        key = str(task)
        selected = self.policy.selected
        begin = self.guard.monitor['close']
        command = np.asarray(selected['cmd'])[:,6]
        release = next((i for i in range(begin,len(command)) if command[i] != 1),len(command))
        role = trained_target(self.events[task][selected['e']],begin,release)
        if role != self.plan['roles'].get(key) or self.guard.switch + HORIZON >= LIMIT:
            self.decision = dict(reason='unsupported_target_or_horizon', role=role, router_donor=int(selected['e']))
            return
        names = [v['name'] for v in self.policy.coeff[key]]
        location = np.asarray(self.policy.target[names.index(role)],dtype=np.float64)
        median = np.asarray(self.plan['clean_locations'][key])
        assert location.shape == median.shape == (3,) and np.isfinite(location).all()
        hand = current.proprio
        control = Primitive(self.banks[key],median,hand,True)
        target = median if self.arm == ARMS[0] else location
        self.primitive = Primitive([control.source],target,hand,True)
        self.decision = dict(reason='retry',role=role,router_donor=int(selected['e']),
                             retry_donor=control.source['episode'],clean_target=median.tolist(),
                             dino_target=location.tolist(),target=target.tolist())

    def after_trigger(self, policy, current, seed):
        if not self.assessed:
            self.prepare(current)
            self.assessed = True
        elapsed = first.PACKET*policy.calls-self.guard.switch
        if self.primitive is None or elapsed >= HORIZON:
            return self.native(policy,current,seed)
        packet = self.primitive.packet(current.proprio,elapsed)
        value = packet.copy()
        value[:,6] = np.where(packet[:,6] > 0,0.,1.)
        policy.calls += 1
        self.packets += 1
        return value

    def __call__(self, current, seed):
        return self.guard(current,seed)


def accepted(case, arm):
    paths = list(HERE.glob(f'return_retry_GPU_*/{case}/{arm}/router/retry_verified.json'))
    if not paths:
        return None
    path, = paths
    row = read(path)
    assert row['case'] == case and row['arm'] == arm and row['lock'] == sha(LOCK)
    p = path.with_name('verified.json')
    assert row['receipt'] == sha(p)
    data = read(p)
    assert data['execution'] == row['lock'] and data['success'] == row['success']
    assert all(sha(path.with_name(name)) == h for name,h in data['assets'].items())
    return dict(row,proof=str(path))


def run(slot):
    from ..heldout_reporting import confirm_execution as actor

    plan, broad = checked(), first.checked()
    if slot:
        assert all(accepted(cid,arm) for cid in plan['groups'][0] for arm in ARMS)
    out = HERE/f"return_retry_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    banks = {t:load_bank(p) for t,p in plan['banks'].items()}
    _,events,_ = read_bank()
    with actor.live(plan['checkpoint'],out) as (allocation,policy,registration):
        guard = Retry(policy,actor.renderer.old.Policy.action,plan,banks,events)
        errors = []
        for cid in plan['groups'][slot]:
            item = plan['cases'][cid]
            case = broad['records'][cid]['case']
            control,native = (read(Path(item[key])) for key in ('guarded','native'))
            original = Path(item['guarded']).with_name('actions.npy')
            assert control['first'] == native['first'] and sha(original)==control['assets']['actions.npy']
            assert control['success'] == item['parent_success']
            try:
                with ExitStack() as stack:
                    process,pipe = stack.enter_context(actor.renderer.renderer(out/cid/'renderer',policy.ext.rt.mode))
                    stack.enter_context(patch.object(policy,'action',guard))
                    for arm in ARMS:
                        if accepted(cid,arm):
                            continue
                        start = actor.pre_action(pipe,case,control['first'])
                        assert start == control['first']
                        guard.reset(arm)
                        dest = actor.condition_directory(out/cid,arm)
                        result = actor.run_arm(case,start,arm,'router',native['first_packet'],policy,registration,
                                               process,pipe,dest,sha(LOCK),plan['checkpoint']['digest'])
                        tick = guard.guard.switch
                        assert tick == item['switch']
                        actions = dest/'actions.npy'
                        assert sha(actions) == result['assets']['actions.npy']
                        if tick is not None:
                            assert result['choice'] == 'retrieval' and guard.guard.monitor == item['monitor']
                            np.testing.assert_array_equal(guard.guard.check_observation,item['observation'])
                            before,after = (np.load(file,allow_pickle=False) for file in (original,actions))
                            assert min(len(before),len(after)) > tick
                            np.testing.assert_array_equal(before[:tick],after[:tick])
                        if not guard.packets:
                            assert sha(actions) == sha(original) and result['success'] == control['success']
                        elif result['steps'] >= tick+HORIZON:
                            assert guard.packets == HORIZON//first.PACKET
                        write(dest/'retry_verified.json',dict(lock=sha(LOCK),receipt=sha(dest/'verified.json'),
                              case=cid,arm=arm,step=tick,success=result['success'],parent=control['success'],
                              steps=result['steps'],reason=result['reason'], decision=guard.decision,
                              retry_packets=guard.packets))
                        print('Verified full-episode retry',cid,arm,guard.packets,result['success'],flush=True)
            except (AssertionError,RuntimeError,TimeoutError) as error:
                errors.append(cid)
                print('Unverified case, no scored result',cid,type(error).__name__,error,flush=True)
        assert not errors,errors
    write(out/'completed.json',dict(lock=sha(LOCK),slot=slot,cases=plan['groups'][slot],job=allocation['JobId']))


def report():
    plan = checked()
    original = read(PARENT)
    evidence = {}
    for cid in plan['cases']:
        measured = {a:accepted(cid,a) for a in ARMS}
        assert all(measured.values())
        left,right = (measured[a] for a in ARMS)
        for key in ('reason','role','router_donor','retry_donor','clean_target','dino_target'):
            if left['decision'] is not None:
                assert left['decision'].get(key) == right['decision'].get(key)
        evidence[cid] = measured
    rows,profile = [],Counter()
    for prior in original['rows']:
        cid, group, old = prior['case'],prior['category'],int(prior['later_grasp'])
        scores = {'immediate_native_return':old}
        scores.update({a:int(evidence[cid][a]['success']) if cid in evidence else old for a in ARMS})
        for name in ((group,'OOD all seven') if group!='Clean' else (group,)):
            profile[name,'N'] += 1
            for arm,score in scores.items():
                profile[name,arm] += score
                profile[name,arm+'_wins'] += score > old
                profile[name,arm+'_losses'] += score < old
        rows.append(dict(case=cid,category=group, scores=scores, trajectories=evidence.get(cid)))
    groups = sorted({k for k,_ in profile})
    metrics = {g:{a:v for (k,a),v in profile.items() if k==g} for g in groups}
    assert len(rows) == 320 and metrics['Clean']['N'] == 40 and len(evidence) == 24
    write(HERE/'return_retry_verified.json',dict(lock=sha(LOCK),parent=sha(PARENT),metrics=metrics,rows=rows,
          evaluated_arms=len(ARMS)*len(evidence), exposed_control_reused=320-len(evidence),plus_training_inputs=0))
    print('Full-episode reapproach results',metrics,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run','report'))
    parser.add_argument('slot',type=int,nargs='?')
    args = parser.parse_args()
    if args.mode=='run':
        run(args.slot)
    elif args.mode=='freeze':
        freeze()
    else:
        report()
