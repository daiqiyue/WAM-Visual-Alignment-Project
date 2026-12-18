"""Locate physical failure stages from the 40 completed background action traces."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

from v33.common import ROOT,digest,now,sha,write
from v149_background_contact_replay.replay import Trace
from v149_background_contact_replay.verify import row as telemetry
from v160_control_change_replay.replay_pairs import read,record
from v160_control_change_replay.readback import milestones
from v166_clean_object_motion_readout.probe import slurm_done
from v243_target_approach import replay as old
from v406_texture_activated_wrist_atlas import development as atlas


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
PRIOR=BASE.parent/'v208_query_free_background_mechanics/verified_mechanics.json'


def freeze(job):
    slurm_done(job)
    proof=atlas.BASE/'verified_direct.json'
    scored=atlas.OUT/'paired.json'
    final,paired=read(proof),read(scored)
    assert final['actual_completed']==140 and final['final_summary_sha256']==sha(scored)
    _,protocol=atlas.engine.evaluator.endpoint.REFERENCE.checked()
    protocol_id=protocol['identity_sha256']
    assert protocol_id==final['protocol']
    anchors=read(old.PLAN)['cases']
    previous={r['case']:r for r in read(PRIOR)['rows']}
    candidates={r['case_id']:r for r in paired['rows'][atlas.ARM] if r['category']=='Background Textures'}
    assert set(candidates)==set(previous) and len(previous)==40
    cases={}
    files=[Path(__file__),proof,scored,old.PLAN,PRIOR,*sorted(BASE.glob('*.sbatch'))]
    for case, src in sorted(candidates.items()):
        baseline=anchors[case]
        recorded=record(src,baseline['case'],protocol_id)
        detail=Path(recorded['metadata']).parent
        raw=read(detail/'raw_initial_state_guard.json')
        assert raw['passed'] and raw['canonical_float64_sha256']==baseline['raw']
        initial=detail/'initial_sim_state.npy'
        assert np.array_equal(np.load(initial,allow_pickle=False),np.load(baseline['initial'],allow_pickle=False))
        old_data=previous[case]
        assert old_data['task']==baseline['case']['task_index']
        files.extend([initial,detail/'raw_initial_state_guard.json',Path(recorded['actions']),Path(recorded['metadata']),
                      Path(baseline['bddl']),Path(baseline['init'])])
        cases[case]=dict(recorded,initial=str(initial),raw=raw['canonical_float64_sha256'],target=old_data['first_moved_object_in_clean_reference'],
            bddl=baseline['bddl'],init=baseline['init'],baseline=old_data['query_free']['background'])
    assert all(case['target'] is not None for case in cases.values())
    p=dict(utc=now(),protocol=protocol_id,cases=cases,policy_inference=False,new_scored_rollouts=0,
           sources={str(f):sha(f) for f in files})
    p['identity_sha256']=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    print('ATLAS_BACKGROUND_REPLAY_LOCKED',len(cases),p['identity_sha256'],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    return p


def physical(rec,env,out):
    import torch
    from robosuite.utils.transform_utils import quat2axisangle

    case=rec['case']
    spec=case['spec']
    seed=spec['policy_seed']
    select=torch.load(Path(rec['init']),map_location='cpu',weights_only=False)[spec['init_state_id']]
    assert old.array_hash(np.asarray(select,dtype=np.float64))==rec['raw']
    env.seed(seed)
    env.reset()
    env.set_init_state(select)
    for _ in range(10):
        obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    start=np.load(rec['initial'],allow_pickle=False)
    np.testing.assert_allclose(env.sim.get_state().flatten(),start,rtol=0,atol=1e-10)
    proprio=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']].astype(np.float32)
    assert old.array_hash(proprio)==read(case['canonical_start_reference'])['proprio_sha256']
    actions=np.load(rec['actions'],allow_pickle=False)
    assert actions.shape==(rec['steps'],7) and sha(rec['actions'])==rec['actions_sha256']
    trace=Trace(env)
    trace.record(env,None)
    for i,action in enumerate(actions,1):
        _,_,finished,_=env.step(action.tolist())
        trace.record(env,bool(action[6]>0))
        if finished:
            assert i==len(actions)
    assert env.check_success()==rec['success']
    trace_path=out/f"{case['case_id']}.json"
    trace.save(trace_path)
    analysis=telemetry(read(trace_path),actions,.02)
    assert all(analysis['final_goals'])==rec['success']
    return dict(case=case['case_id'],task=case['task_index'],target=rec['target'],baseline=rec['baseline'],
                atlas=milestones(dict(telemetry=analysis,success=rec['success'],steps=rec['steps']),rec['target']),
                trace=str(trace_path),trace_sha256=sha(trace_path),same_exact_initial_and_termination=True)


def replay(part):
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'SLURM_JOB_ID' in os.environ
    p=checked()
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(old.VENDOR))
    out=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    from libero.libero.envs.env_wrapper import ControlEnv

    rows=[]
    for rec in p['cases'].values():
        if rec['case']['task_index']//5!=part:
            continue
        env=ControlEnv(rec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        try:
            result=physical(rec,env,out)
        finally:
            env.close()
        rows.append(result)
        print('ATLAS_PHYSICAL_REPLAY',result['case'],result['atlas']['success'],flush=True)
    assert len(rows)==20
    write(out/'completed.json',dict(plan=p['identity_sha256'],part=part,rows=rows,new_rollouts=0,training_updates=0))


def audit(jobs):
    p=checked()
    rows=[]
    for part,job in enumerate(jobs):
        slurm_done(job)
        replayed=read(BASE/f'CPU_{job}/completed.json')
        assert replayed['plan']==p['identity_sha256'] and replayed['part']==part
        assert replayed['training_updates']==replayed['new_rollouts']==0
        for row in replayed['rows']:
            assert sha(row['trace'])==row['trace_sha256'] and row['same_exact_initial_and_termination']
            assert row['atlas']['success']==p['cases'][row['case']]['success']
        rows.extend(replayed['rows'])
    assert len(rows)==40 and set(r['case'] for r in rows)==set(p['cases'])
    def phase(r):
        if r['success']:
            return 'success'
        if r['first_contact'] is None:
            return 'failed_no_target_contact'
        if r['first_move_2cm'] is None:
            return 'failed_contact_no_2cm_motion'
        return 'failed_after_target_moved'
    tally={arm:dict(Counter(phase(r[arm]) for r in rows)) for arm in ('baseline','atlas')}
    write(BASE/'verified.json',dict(utc=now(),plan=p['identity_sha256'],tally=tally,rows=rows,new_rollouts=0,training_updates=0))
    print('ATLAS_BACKGROUND_STAGES',tally,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('freeze').add_argument('job')
    sub.add_parser('replay').add_argument('part',type=int,choices=(0,1))
    sub.add_parser('audit').add_argument('jobs',nargs=2)
    args=vars(cli.parse_args())
    {'freeze':freeze,'replay':replay,'audit':audit}[args.pop('stage')](**args)
