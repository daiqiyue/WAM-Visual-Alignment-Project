"""Read contacts around lost placement predicates in the two clean replays."""

import os
from pathlib import Path
import sys

import numpy as np

from simulator_logging import prepare_simulator_logging
from v291_refresh_failure_physics import replay
from .full_panel import LOCK, locate, read, sha, write


class ContactTrace(replay.Trace):
    def __init__(self, env):
        super().__init__(env)
        self.counterpart = []

    def record(self, env, close):
        super().record(env, close)
        model, data = env.sim.model, env.sim.data
        contacts = [set() for _ in self.targets]
        for c in data.contact[:data.ncon]:
            a, b = c.geom1, c.geom2
            for target, names in zip(self.targets, contacts):
                other = b if a in target else a if b in target else None
                if other is not None and other not in target:
                    body = int(model.geom_bodyid[other])
                    names.add(model.body_id2name(body) or f'body_{body}')
        self.counterpart.append([sorted(s) for s in contacts])

    def save(self, path):
        super().save(path)
        row = read(path)
        row['contact_counterpart_body'] = self.counterpart
        write(path, row)


def loss_windows(trace):
    state = np.asarray([x[-1] for x in trace['samples']], dtype=bool)
    positions = np.asarray([x[2] for x in trace['samples']])
    result = []
    for i,g in enumerate(trace['goals']):
        if g[0] not in ('on','in') or state[-1,i] or not state[:,i].any():
            continue
        subject = trace['subjects'].index(trace['subject_bodies'][g[1]])
        transitions = np.flatnonzero(state[:-1,i] & ~state[1:,i])+1
        for off in transitions:
            before = int(off)-1
            while before>0 and state[before-1,i]:
                before -= 1
            if off-before < 3:
                continue
            marks = []
            for k in range(max(0,off-8),min(len(state),off+9)):
                marks.append(dict(step=k, active=bool(state[k,i]),
                                  xyz_cm=(100*positions[k,subject]).tolist(),
                                  counterparts=trace['contact_counterpart_body'][k][subject]))
            result.append(dict(goal=g, became_true=before, lost_at=int(off), samples=marks))
    return result


def main(prior, out):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    prior_audit = read(prior)
    assert sha(LOCK) == prior_audit['case_lock']
    selected = {x['case']:x for x in prior_audit['rows'] if x['arm']=='retrieval'}
    assert len(selected)==2
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(replay.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(replay.ROOT/'phase1/configs/libero')
    root = replay.VENDOR/'libero/libero'
    rows = []
    original = replay.Trace
    replay.Trace = ContactTrace
    try:
        for case in read(LOCK)['cases']:
            cid = case['case_id']
            if cid not in selected:
                continue
            previous = selected[cid]
            path, trial = locate(case)
            assert trial['actions'] == previous['actions'] and trial['metadata'] == previous['metadata']
            name = case['spec']['base_task_name']
            entry = dict(case=case, target=previous['target'],
                         initial=str(root/'init_files/libero_10'/f'{name}.pruned_init'),
                         bddl=str(root/'bddl_files/libero_10'/f'{name}.bddl'))
            trace_path = out/f'{cid}_contacts.json'
            proof = replay.simulate(entry, dict(path=str(path.parent), score=False, steps=trial['steps'],
                                                action_sha256=trial['actions']), trace_path)
            assert proof['same_recorded_outcome']
            loss = loss_windows(read(trace_path))
            rows.append(dict(case=cid, events=loss, commands=trial['actions'], trace=str(trace_path),
                             trace_sha256=sha(trace_path)))
            print(cid,[(x['goal'],x['became_true'],x['lost_at']) for x in loss],flush=True)
    finally:
        replay.Trace = original
    assert len(rows)==2
    write(out/'verified.json', dict(rows=rows, source_replay_sha256=sha(prior), plus_inputs=0, new_rollouts=0))


if __name__=='__main__':
    main(*(Path(x).absolute() for x in sys.argv[1:]))
