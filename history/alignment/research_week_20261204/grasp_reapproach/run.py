"""Test clean demonstration reapproach at archived missed-grasp states."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ALIGN = WORK.parent
ROOT = ALIGN.parent
VENDOR = ROOT / 'phase1/vendor/LIBERO'
PLAN = HERE / 'execution.json'
PRIOR = WORK / 'missed_grasp_localization' / 'GPU_7555883'
BANK = WORK / 'object_relative_grasp' / 'CPU_7556055'
NATIVE = ALIGN / 'v184_query_free_wrist_policy' / 'development' / 'summary.json'
DEADLINES = WORK / 'acquisition_release' / 'CPU_7555539' / 'deadline_cases.csv'
ARMS = ('native', 'remembered_wait', 'prior_reapproach', 'remembered_reapproach')
HORIZON = 72


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def array_digest(array):
    return sha256(np.asarray(array).tobytes()).hexdigest()


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def freeze():
    detail, trace, reference = (PRIOR / f for f in ('cases.csv', 'action_hashes.csv', 'completed.json'))
    old = read(reference)
    assert old['group'] == 'plus' and old['episodes'] == 27 and old['exact_archived_chunks'] == 54
    assert old['new_rollouts'] == old['policy_updates'] == 0
    assert digest(detail) == old['cases_sha256'] and digest(trace) == old['action_hashes_sha256']
    original_lock = PRIOR.parent / 'lock.json'
    assert digest(original_lock) == old['lock']
    assert all(digest(path) == expected for path, expected in read(original_lock)['sources'].items())
    split_path = ROOT / 'dataset_split_v3.json'
    clean = defaultdict(set)
    for r in read(split_path)['episodes']:
        if r['split'] == 'train':
            clean[r['task_index']].add(r['episode_index'])
    protocol = ALIGN / 'v110_key_selected_evaluation' / 'evaluation_protocol.json'
    checks = {(r['case'], int(r['step'])): r for r in rows(trace)}
    details = {(r['case'], r['phase'], r['model']): r for r in rows(detail)}
    commands = {r['case_id']: r for r in read(NATIVE)['rows'] if r['arm'] == 'query_free_wrist_alignment'}
    specs = {r['case_id']: r['spec'] for r in read(protocol)['cases']}
    warmed = BANK.parent / 'warm_7556340' / 'verified.json'
    prior_banks = read(warmed)['assets']
    sources = {HERE / name for name in ('run.py', 'CPU.sbatch', 'protocol.md')}
    sources.update((detail, trace, reference, original_lock, split_path, protocol, NATIVE, DEADLINES, warmed,
                    WORK / 'acquisition_release' / 'replay.py', ALIGN / 'v149_background_contact_replay' / 'replay.py'))
    banks = {}
    for task in range(10):
        bank = BANK / f'task_{task}' / 'bank.npz'
        assert digest(bank) == prior_banks[str(bank)]
        with np.load(bank, allow_pickle=False) as data:
            assert set(data['episode']) == clean[task] and len(data['episode']) == len(clean[task])
        sources.add(bank)
        banks[str(task)] = str(bank)
    assert sum(map(len, clean.values())) == 308
    cases = {}
    assets = VENDOR / 'libero/libero'
    for alarm in rows(DEADLINES):
        if not alarm['warning']:
            continue
        cid, task, warning = alarm['case'], int(alarm['task']), int(alarm['warning'])
        before = details[cid, 'onset', 'dino']
        prior = details[cid, 'onset', 'position_prior']
        late = details[cid, 'warning', 'dino']
        onset = int(before['step'])
        assert int(late['step']) == warning and warning % 8 == onset % 8 == 0 and onset < warning
        assert before['target'] == late['target'] and int(late['task']) == task
        record, spec = commands[cid], specs[cid]
        assert record['category'] == 'Background Textures' and record['policy_seed'] == spec['policy_seed'] == 7
        assert record['steps'] == int(alarm['steps']) > warning and int(record['success']) == int(alarm['success'])
        folder = Path(record['metadata']).parent
        assert digest(folder / 'actions.npy') == record['executed_action_array_sha256']
        assert digest(folder / 'metadata.json') == record['metadata_sha256']
        trace_path = folder / 'action_trace.jsonl'
        packets = [json.loads(line) for line in trace_path.read_text().splitlines()]
        for step in (onset,warning):
            old_packet, check = packets[step//8], checks[cid,step]
            assert old_packet['action_sha256']==check['actual_action_sha256']
            assert old_packet['video_seed']+1==int(check['action_seed'])
        name = spec['base_task_name']
        initial = assets / 'init_files' / 'libero_10' / f'{name}.pruned_init'
        bddl = assets / 'bddl_files' / 'libero_10' / f'{name}.bddl'
        sources.update((initial,bddl,trace_path))
        sources.update(folder / f for f in ('metadata.json', 'actions.npy', 'initial_sim_state.npy',
                       'first_input.json', 'raw_initial_state_guard.json'))
        cases[cid] = dict(task=task, onset=onset, warning=warning, seed=7, target=before['target'],
                          remembered=[float(before['pred_'+v]) for v in 'xyz'],
                          prior=[float(prior['pred_'+v]) for v in 'xyz'],
                          audit={str(int(r['step'])):dict(xyz=[float(r['truth_'+v]) for v in 'xyz'],
                                 physics=checks[cid,int(r['step'])]['physics']) for r in (before,late)},
                          initial=str(initial), initial_index=spec['init_state_id'], bddl=str(bddl),
                          prefix=str(folder), native_success=bool(record['success']), native_steps=record['steps'],
                          native_acquisition=int(alarm['truth']) if alarm['truth'] else None)
    assert len(cases) == 27 and {cid for cid,_ in checks} == set(cases)
    write(PLAN, dict(cases=cases, banks=banks, sources={str(f):digest(f) for f in sorted(sources)},
                     arms=list(ARMS), horizon=HORIZON,
                     min_gain_vs_native=4, min_gain_vs_controls=3, plus_training_inputs=0))


def locked():
    plan = read(PLAN)
    assert plan['plus_training_inputs'] == 0 and plan['arms'] == list(ARMS) and plan['horizon'] == HORIZON
    assert all(digest(path) == expected for path, expected in plan['sources'].items())
    return plan


def load_bank(path):
    with np.load(path, allow_pickle=False) as data:
        return [dict(episode=int(e), point=point, poses=poses, commands=cmd) for e,point,poses,cmd in
                zip(data['episode'],data['point'],data['poses'],data['command'],strict=True)]


class Primitive:
    def __init__(self, bank, target, hand, reapproach):
        self.target = np.asarray(target)
        self.reapproach = reapproach
        self.initial_hand = hand.copy()
        self.source = min(bank, key=lambda b: np.sum((b['poses'][0,:3]-b['point']-(hand[:3]-self.target))**2)
                          + (.1*self.orientation_error(b['poses'][0,3:6],hand[3:6]).magnitude())**2)
        self.shift = self.target-self.source['point']
        self.entry = self.source['poses'][0,:3]+self.shift
        self.height = max(self.entry[2],hand[2])+.04

    @staticmethod
    def orientation_error(goal, hand):
        return Rotation.from_rotvec(goal) * Rotation.from_rotvec(hand).inv()

    def correction(self, xyz, rot, hand):
        r = self.orientation_error(rot,hand[3:6]).as_rotvec()
        return np.clip(.25*np.r_[(xyz-hand[:3])/.05,r/.5],-.4,.4)

    def packet(self, hand, step):
        assert step % 8 == 0 and 0 <= step < HORIZON
        entry_rot = self.source['poses'][0,3:6]
        if step < 24:
            cmd = np.r_[np.zeros(6),-1.]
            if self.reapproach:
                if step == 0:
                    position = np.r_[self.initial_hand[:2], self.height]
                    orientation = self.initial_hand[3:6]
                else:
                    position = np.r_[self.entry[:2],self.height] if step == 8 else self.entry
                    orientation = entry_rot
                cmd[:6] = self.correction(position,orientation,hand)
            return np.repeat(cmd[None,:],8,axis=0)
        k = step-24
        pose = self.source['poses'][k]
        commands = self.source['commands'][k:k+8].copy()
        commands[:,:6] = np.clip(commands[:,:6]+self.correction(pose[:3]+self.shift,pose[3:6],hand),-1,1)
        assert commands.shape == (8,7) and np.isin(commands[:,6],(-1,1)).all()
        return commands


def case_rollouts(cid, case, bank):
    import torch
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    from research_week_20261204.acquisition_release.replay import event
    from v149_background_contact_replay.replay import Trace,touching

    def hand(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),
                      obs['robot0_gripper_qpos']].astype(np.float32)

    folder = Path(case['prefix'])
    raw = torch.load(case['initial'],map_location='cpu',weights_only=False)[case['initial_index']]
    assert array_digest(np.asarray(raw,dtype=np.float64)) == read(folder/'raw_initial_state_guard.json')['canonical_float64_sha256']
    reference = np.load(folder/'initial_sim_state.npy',allow_pickle=False)
    native = np.load(folder/'actions.npy',allow_pickle=False)
    assert native.shape == (case['native_steps'],7) and np.isin(native[:,6],(-1,1)).all()
    reached = None
    output, all_actions = {}, {}
    for arm in ARMS:
        random.seed(case['seed']);np.random.seed(case['seed']);torch.manual_seed(case['seed'])
        env = ControlEnv(case['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        try:
            env.seed(case['seed']);env.reset();env.set_init_state(raw)
            for _ in range(10):
                obs,_,_,_ = env.step([0,0,0,0,0,0,-1])
            np.testing.assert_allclose(env.sim.get_state().flatten(),reference,rtol=0,atol=1e-10)
            assert array_digest(hand(obs))==read(folder/'first_input.json')['proprio_sha256']
            trace = Trace(env)
            ix = trace.names.index(case['target'])
            xyz, contact, audit, applied = [], [], {}, []
            observe_until = case['warning']+HORIZON
            last = len(native) if arm=='native' else min(520,observe_until)
            controller = None
            done = False
            for step in range(last+1):
                data = env.sim.data
                pairs = [(data.contact[i].geom1,data.contact[i].geom2) for i in range(data.ncon)]
                contact.append(touching(pairs,*trace.finger_geoms,[trace.targets[ix]])[0])
                xyz.append(data.body_xpos[trace.bodies[ix]].copy())
                if str(step) in case['audit']:
                    original = case['audit'][str(step)]
                    np.testing.assert_allclose(xyz[-1],original['xyz'],rtol=0,atol=1e-8)
                    state = array_digest(env.sim.get_state().flatten())
                    audit[str(step)] = dict(cpu=state,archived=original['physics'],exact=state==original['physics'])
                if step == case['warning']:
                    state = audit[str(step)]['cpu']
                    if reached is None:
                        reached = state
                    assert state == reached
                success = bool(env.check_success())
                if step == last or success or done:
                    break
                if arm=='native' or step<case['warning']:
                    action = native[step]
                else:
                    index = step-case['warning']
                    if controller is None:
                        target = case['prior'] if arm=='prior_reapproach' else case['remembered']
                        controller = Primitive(bank,target,hand(obs),arm!='remembered_wait')
                    if index%8==0:
                        packet = controller.packet(hand(obs),index)
                    action = packet[index%8]
                    applied.append(action)
                obs,_,done,_ = env.step(action.tolist())
            if arm=='native':
                assert step==case['native_steps'] and success==case['native_success'],(cid,step,success)
                assert event(contact,xyz)[1]==case['native_acquisition'],(cid,event(contact,xyz),case['native_acquisition'])
            assert str(case['warning']) in audit
            before = event(contact[:case['warning']+1],xyz[:case['warning']+1])[1]
            after = event(contact[:observe_until+1],xyz[:observe_until+1])[1]
            result = dict(before=before,confirmed_by_window=after,full_steps=step,success_in_window=success and step<=observe_until,
                          warning_audit=audit,donor=controller.source['episode'] if controller else None)
            if arm!='native':
                all_actions[arm]=np.asarray(applied)
                assert all_actions[arm].shape==(step-case['warning'],7)
            output[arm]=result
        finally:
            env.close()
    assert len({r['before'] for r in output.values()})==1
    return dict(case=cid,task=case['task'],arms=output),all_actions


def run(shard, out, smoke):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan = locked()
    from simulator_logging import prepare_simulator_logging
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(VENDOR))
    dest = out / ('smoke' if smoke else f'shard_{shard}')
    dest.mkdir()
    prepare_simulator_logging(dest)
    ids = sorted(plan['cases']); ids=ids[:1] if smoke else ids[shard::4]
    banks = {}
    records = []
    for cid in ids:
        c = plan['cases'][cid]
        if c['task'] not in banks:
            banks[c['task']] = load_bank(plan['banks'][str(c['task'])])
        proof, actions = case_rollouts(cid,c,banks[c['task']])
        arrays = dest/f'{cid}.npz';np.savez_compressed(arrays,**actions)
        records.append(dict(proof,assets={str(arrays):digest(arrays)}))
        print(cid,{a:r['confirmed_by_window'] for a,r in proof['arms'].items()},flush=True)
    write(dest/'verified.json',dict(plan=digest(PLAN),records=records,smoke=smoke))


def summarize(out):
    plan = locked(); reports = []
    for index in range(4):
        r = read(out/f'shard_{index}/verified.json')
        assert r['plan']==digest(PLAN) and not r['smoke']
        assert all(digest(path)==expected for x in r['records'] for path,expected in x['assets'].items())
        reports.extend(r['records'])
    assert len(reports)==len({r['case'] for r in reports})==27 and {r['case'] for r in reports}==set(plan['cases'])
    eligible = [r for r in reports if r['arms']['native']['before'] is None]
    scores = {arm:sum(c['arms'][arm]['confirmed_by_window'] is not None for c in eligible) for arm in ARMS}
    candidate = 'remembered_reapproach'
    effects={a:dict(gains=[r['case'] for r in eligible if r['arms'][candidate]['confirmed_by_window'] is not None
                          and r['arms'][a]['confirmed_by_window'] is None],
                    losses=[r['case'] for r in eligible if r['arms'][candidate]['confirmed_by_window'] is None
                            and r['arms'][a]['confirmed_by_window'] is not None]) for a in ARMS if a!=candidate}
    advance = scores[candidate]-scores['native']>=plan['min_gain_vs_native'] and all(
        scores[candidate]-scores[arm]>=plan['min_gain_vs_controls'] for arm in ('remembered_wait','prior_reapproach'))
    write(out/'verified.json',dict(advance=advance,scores=scores,comparisons=effects,eligible=len(eligible),
                                  warning_cases=len(reports),plan=digest(PLAN),records=reports,plus_training_inputs=0))
    print(scores,'eligible',len(eligible),'advance',advance,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','smoke','run','summary'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--shard',type=int,choices=range(4),default=0)
    args=parser.parse_args()
    if args.stage=='freeze':
        freeze()
    elif args.stage=='summary':
        summarize(args.out)
    else:
        run(args.shard,args.out,args.stage=='smoke')
