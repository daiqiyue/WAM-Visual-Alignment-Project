"""Measure the closed-loop effect of all frozen later-grasp proposals."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import direct as first, shadow as first_shadow
from ..first_grasp_gate.monitor import PACKET, prediction
from ..layout_support_diagnostic.closure_timing import read_bank
from . import shadow
from .calibrate import CALIBRATION, HERE


LOCK = HERE/'direct_lock.json'
SHADOW_PROOF = HERE/'shadow_verified.json'
EARLIER = first.HERE/'direct_verified.json'


def freeze():
    broad, prior = first_shadow.checked(), first.contract()
    earlier, evidence = read(EARLIER), read(SHADOW_PROOF)
    assert earlier['lock'] == sha(first.LOCK) and evidence['lock'] == sha(shadow.LOCK)
    assert evidence['scored_rollouts'] == evidence['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == h for p,h in evidence['sources'].items())
    assert {r['case'] for r in evidence['rows']} == set(broad['records'])
    sources = [Path(__file__), HERE/'DIRECT_CPU.sbatch', HERE/'DIRECT_GPU.sbatch', CALIBRATION,
               shadow.LOCK, SHADOW_PROOF, EARLIER, first.LOCK, first_shadow.PLAN,
               first_shadow.RECEIPTS, first.DETECTOR, Path(first.__file__)]
    chosen = {}
    for row in evidence['rows']:
        cid = row['case']
        if row['proposed_switch'] is None:
            continue
        assert cid not in prior['selected'] and row['proposed_switch'] == row['stage']['tick']
        assert row['proposed_switch'] > read(first.FIT)['horizons'].get(str(row['task']), 0)
        ref = broad['records'][cid]
        path = Path(ref['receipt'])
        assert sha(path) == ref['digest']
        chosen[cid] = dict(row, reference=str(path))
        sources.append(path)
    for p,digest in read(first_shadow.RECEIPTS)['receipts'].items():
        path = Path(p)
        record = read(path)
        cid = record['case']
        if cid in chosen and record['condition'] == 'native':
            assert 'native' not in chosen[cid] and sha(path) == digest
            chosen[cid]['native'] = str(path)
            sources.append(path)
    assert all('native' in r for r in chosen.values())
    assert len(earlier['rows']) == len(broad['records']) == 320
    write(LOCK, dict(sources={str(p):sha(p) for p in sources}, cases=chosen,
                     checkpoint=broad['checkpoint'], plus_training_inputs=0,
                     case_selection='Every frozen causal-shadow switch including previously successful cases'))
    print('Frozen all later-grasp interventions', len(chosen), flush=True)


def checked():
    lock = read(LOCK)
    assert lock['plus_training_inputs'] == 0
    assert all(sha(Path(p)) == h for p,h in lock['sources'].items())
    return lock


def agreed_stage(prefix, bank, attempts):
    tick = len(prefix)
    feasible = sorted(e for e,seq in bank.items() if np.array_equal(seq[:tick],prefix[:min(tick,len(seq))]))
    if not feasible:
        return None
    schedules = [attempts.get(e) for e in feasible]
    if any(s is None or s['tick'] != tick or len(bank[e]) <= tick
           for e,s in zip(feasible,schedules,strict=True)):
        return None
    starts = {s['close'] for s in schedules}
    if len(starts) == 1:
        return dict(tick=tick,close=starts.pop(),compatible_clean_donors=feasible)
    return None


class LaterGuard:
    def __init__(self,policy,native,bank,thresholds,attempts):
        self.policy, self.native = policy, native
        self.early = first.LiveGuard(policy,native)
        self.bank, self.thresholds, self.attempts = bank, thresholds, attempts
        self.reset()

    def reset(self):
        self.early.reset()
        self.history = []
        self.stage = None
        self.monitor = None
        self.observation = None
        self.switch = None

    def __call__(self,current,seed):
        if self.switch is not None:
            return self.native(self.policy,current,seed)
        tick = PACKET*self.policy.calls
        self.history.append(current.proprio.copy())
        task = self.policy.names.get(current.instruction)
        if (task in self.thresholds and self.policy.choice == 'retrieval' and self.early.switch is None
                and self.stage is None and tick > self.early.fit['horizons'].get(str(task),0)):
            assert tick == len(self.early.commands)
            attempts = self.attempts[task]
            if any(r['tick'] == tick for r in attempts.values()):
                self.stage = agreed_stage(np.asarray(self.early.commands),self.bank[task],attempts)
            if self.stage:
                donor = self.policy.selected
                assert donor['e'] in self.stage['compatible_clean_donors'] and tick < len(donor['cmd'])
                self.monitor = prediction(self.history,self.stage['close'],tick,self.early.detector)
                self.observation = current.proprio.tolist()
                if self.monitor['aperture_m'] < self.thresholds[task] and not self.monitor['declared']:
                    self.switch = tick
                    return self.native(self.policy,current,seed)
        return self.early(current,seed)


def run():
    from ..heldout_reporting import confirm_execution as actor

    plan, broad = checked(), first_shadow.checked()
    calibration = read(CALIBRATION)
    allowed = read(shadow.LOCK)['qualified_clean_tasks']
    floors = {t:calibration['floors'][str(t)] for t in allowed}
    bank, _, _ = read_bank()
    attempts = defaultdict(dict)
    for row in calibration['attempts']:
        attempts[row['task']][row['episode']] = row
    assert plan['cases']
    out = HERE/f"direct_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with actor.live(plan['checkpoint'],out) as (allocation,policy,registration):
        guard = LaterGuard(policy,actor.renderer.old.Policy.action,bank,floors,attempts)
        with actor.renderer.renderer(out/'renderer',policy.ext.rt.mode) as (process,pipe):
            with patch.object(policy,'action',guard):
                for cid,witness in sorted(plan['cases'].items()):
                    if verified(cid,plan) is not None:
                        continue
                    case = broad['records'][cid]['case']
                    reference, native = (read(Path(witness[k])) for k in ('reference','native'))
                    assert reference['first'] == native['first']
                    start = actor.pre_action(pipe,case,reference['first'])
                    assert start == reference['first']
                    guard.reset()
                    dest = actor.condition_directory(out/cid,'later_guarded')
                    result = actor.run_arm(case,start,'later_guarded','router',native['first_packet'],policy,
                                           registration,process,pipe,dest,sha(LOCK),plan['checkpoint']['digest'])
                    tick = guard.switch
                    assert result['choice'] == 'retrieval' and guard.early.switch is None
                    assert tick == witness['proposed_switch'] and guard.stage == witness['stage']
                    assert guard.monitor == witness['monitor']
                    np.testing.assert_array_equal(guard.observation,witness['check_observation'])
                    original = Path(witness['reference']).with_name('actions.npy')
                    actions = dest/'actions.npy'
                    assert sha(original) == reference['assets']['actions.npy'] and sha(actions) == result['assets']['actions.npy']
                    before,after = (np.load(p,allow_pickle=False) for p in (original,actions))
                    assert min(len(before),len(after)) > tick
                    np.testing.assert_array_equal(before[:tick],after[:tick])
                    write(dest/'late_verified.json',dict(lock=sha(LOCK),receipt=sha(dest/'verified.json'),
                        case=cid,prior=reference['success'],success=result['success'],tick=tick,stage=guard.stage,
                        monitor=guard.monitor,observation=guard.observation,reason=result['reason']))
                    print('Verified later-grasp switch', cid, tick, reference['success'], result['success'], flush=True)
    write(out/'completed.json',dict(lock=sha(LOCK),job=allocation['JobId'],cases=sorted(plan['cases'])))


def verified(cid,plan):
    paths = list(HERE.glob(f'direct_GPU_*/{cid}/later_guarded/router/late_verified.json'))
    if not paths:
        return None
    path, = paths
    proof = read(path)
    receipt = path.with_name('verified.json')
    result = read(receipt)
    assert proof['case'] == cid and proof['receipt'] == sha(receipt)
    assert proof['lock'] == result['execution'] == sha(LOCK)
    assert all(sha(receipt.with_name(name)) == h for name,h in result['assets'].items())
    assert proof['tick'] == plan['cases'][cid]['proposed_switch']
    assert proof['success'] == result['success'] == (result['reason'] == 'simulator_success')
    assert result['reason'] in ('simulator_success','520_step_limit')
    return dict(proof,path=str(path))


def report():
    plan, earlier = checked(), read(EARLIER)
    counts, rows = Counter(), []
    for r in earlier['rows']:
        cid,group,prior = r['case'],r['category'],int(r['guarded'])
        receipt = verified(cid,plan) if cid in plan['cases'] else None
        if cid in plan['cases']:
            assert receipt is not None and receipt['prior'] == prior
        score = int(receipt['success']) if receipt else prior
        groups = (group,'OOD seven') if group != 'Clean' else (group,)
        for g in groups:
            for k,v in (('n',1),('first_grasp',prior),('later_grasp',score),
                        ('wins',score>prior),('losses',score<prior)):
                counts[g,k] += v
        rows.append(dict(case=cid,category=group,first_grasp=prior,later_grasp=score,
                         new_direct_receipt=receipt['path'] if receipt else None))
    assert len(rows) == 320 and sum(r['new_direct_receipt'] is not None for r in rows) == len(plan['cases'])
    fields = ('n','first_grasp','later_grasp','wins','losses')
    metrics = {g:{k:counts[g,k] for k in fields} for g in sorted({g for g,k in counts})}
    write(HERE/'direct_verified.json',dict(lock=sha(LOCK),metrics=metrics,rows=rows,
          new_rollouts=len(plan['cases']),prior_rollouts_reused=320-len(plan['cases']),plus_training_inputs=0))
    print('Later-grasp matched development outcomes', metrics, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run','report'))
    mode = parser.parse_args().mode
    {'freeze':freeze,'run':run,'report':report}[mode]()
