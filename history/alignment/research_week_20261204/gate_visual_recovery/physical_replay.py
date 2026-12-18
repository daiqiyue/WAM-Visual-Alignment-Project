"""Separate a late visual switch from a claim that the object was already held."""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from research_week_20261204.causal_approach.gate import read,sha,save_csv
from research_week_20261204.causal_approach.replay import first_grasp
from v149_background_contact_replay.replay import Trace,touching
from v415_visual_recovery_bound import probe as twin
from simulator_logging import prepare_simulator_logging

HERE=Path(__file__).resolve().parent


def run(task,root):
    dest=root/f'task_{task:02d}';dest.mkdir()
    sys.path.insert(0,str(twin.VENDOR))
    os.environ['LIBERO_CONFIG_PATH']=str(twin.ROOT/'alignment/configs/libero_plus')
    prepare_simulator_logging(dest)
    from libero.libero.envs.env_wrapper import ControlEnv
    lock=read(HERE/'lock.json')
    with (HERE/'results/cases.csv').open() as f:actual=[r for r in csv.DictReader(f) if int(r['task'])==task]
    assert len(actual)==4
    rows=[]
    for case in actual:
        cid=case['case'];src=lock['cases'][cid]
        state=torch.load(src['raw_init'],weights_only=False,map_location='cpu')[src['case']['spec']['init_state_id']]
        assert twin.array_hash(np.asarray(state,dtype=np.float64))==src['raw']
        trigger=int(case['trigger'])
        for a in ('native','during','after','continuous'):
            f=None if a=='native' else next(HERE.glob(f'GPU_*/{cid}_{a}_verified.json'))
            r=None if f is None else read(f)
            acts=src['actions'] if r is None else r['actions']
            assert sha(acts)==(src['actions_sha256'] if r is None else r['actions_sha256'])
            commands=np.load(acts)
            env=ControlEnv(src['clean_bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
            try:
                env.seed(7);env.reset();env.set_init_state(state)
                for _ in range(10):env.step([0,0,0,0,0,0,-1])
                np.testing.assert_array_equal(twin.physics(env),np.load(src['initial']))
                trace=Trace(env);target=trace.names.index(src['target']);obj=trace.bodies[target]
                contacts=[];positions=[];predicates=[];matched=0;checked=0
                def record():
                    d=env.sim.data
                    pairs=[(d.contact[j].geom1,d.contact[j].geom2) for j in range(d.ncon)]
                    contacts.append(touching(pairs,*trace.finger_geoms,[trace.targets[target]])[0])
                    positions.append(d.body_xpos[obj].copy())
                    predicates.append([bool(env.env._eval_predicate(p)) for p in trace.goals])
                record()
                for i,cmd in enumerate(commands):
                    if r is not None and i%8==0:
                        checked+=1
                        matched+=int(twin.array_hash(twin.physics(env))==r['history'][i//8]['physics'])
                    _,_,done,_=env.step(cmd.tolist());record()
                    success=bool(env.check_success())
                    if i+1<len(commands):assert not success and not done
                assert success==bool(int(case[a])) and (done or success or len(commands)==520)
                cut=min(len(commands),trigger+24)
                event=first_grasp(contacts,positions)
                early=first_grasp(contacts[:cut+1],positions[:cut+1])
                flags=np.asarray(predicates)
                row=dict(case=cid,task=task,arm=a,success=int(success),steps=len(commands),switch_end=cut,
                         stable_by_end=int(early is not None),stable_ever=int(event is not None),
                         first_stable_start=event,goals_at_cut=int(flags[cut].sum()),goals_at_end=int(flags[-1].sum()),
                         predicates=' | '.join(' '.join(p) for p in trace.goals),
                         cut_bits=''.join('1' if v else '0' for v in flags[cut]),
                         final_bits=''.join('1' if v else '0' for v in flags[-1]),exact_chunk_states=matched,checked_chunk_states=checked)
                rows.append(row)
            finally:env.close()
    assert len(rows)==16
    save_csv(dest/'rows.csv',rows)


def summarize(out):
    rows=[]
    for task in range(10):
        with (out/f'task_{task:02d}/rows.csv').open() as f:rows+=list(csv.DictReader(f))
    assert len(rows)==len({(r['case'],r['arm']) for r in rows})==160
    lookup={(r['case'],r['arm']):r for r in rows}
    ids=sorted(set(r['case'] for r in rows))
    transitions=[]
    for cid in ids:
        native,after=[lookup[cid,a] for a in ('native','after')]
        assert all(native[k]==after[k] for k in ('stable_by_end','cut_bits','switch_end'))
        transitions.append(dict(case=cid,native=native['success'],after=after['success'],
                  stable_by_end=native['stable_by_end'],stable_native=native['stable_ever'],stable_after=after['stable_ever'],
                  goals_at_cut=native['cut_bits'],goals_native=native['final_bits'],goals_after=after['final_bits']))
    recover=[r for r in transitions if r['after']=='1' and r['native']=='0']
    assert len(recover)==16
    totals={a:{k:sum(int(r[k]) for r in rows if r['arm']==a) for k in ('success','stable_by_end','stable_ever')} for a in ('native','during','after','continuous')}
    summary=dict(cases=len(ids),trajectories=len(rows),totals=totals,improved_late=len(recover),
        secured_by_switch_among_improved=sum(int(r['stable_by_end']) for r in recover),
        stable_ever_native_among_improved=sum(int(r['stable_native']) for r in recover),
        stable_ever_late_among_improved=sum(int(r['stable_after']) for r in recover),
        checked_chunk_states=sum(int(r['checked_chunk_states']) for r in rows),exact_chunk_states=sum(int(r['exact_chunk_states']) for r in rows))
    save_csv(out/'all_trials.csv',rows);save_csv(out/'late_transitions.csv',transitions)
    (out/'completed.json').write_text(json.dumps(dict(summary,source=sha(HERE/'results/cases.csv'),physics=sha(__file__),rows=sha(out/'all_trials.csv')),indent=2))
    print(summary)

if __name__=='__main__':
    if sys.argv[1]=='report':summarize(Path(sys.argv[2]))
    else:run(int(sys.argv[1]),Path(sys.argv[2]))
