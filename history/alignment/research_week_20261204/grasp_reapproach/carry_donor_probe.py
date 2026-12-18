"""Rebuild clean donor identities from the exact archived first sensor inputs."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..first_grasp_gate import shadow as original
from ..layout_support_diagnostic.closure_timing import read_bank
from . import carry_check


HERE = carry_check.HERE
LOCK = HERE/'carry_donor_probe_lock.json'
PLAN = HERE.parent/'clean_appearance_router'/'fresh_panel_lock.json'
SCENE_BANK = HERE.parent/'scene_visual'/'bank_7557976'


def freeze():
    from ..clean_appearance_router.certified_replica_renderer import CERTIFICATE

    carry, panel, base = read(carry_check.LOCK), original.checked(), read(PLAN)
    first = read(carry_check.BASE)
    assert carry['plus_training_inputs'] == base['plus_training_inputs'] == first['plus_training_inputs'] == 0
    assert set(carry['cases']) == set(panel['records'])
    eligible = {r['task'] for r in carry['roles'].values()}
    files = [Path(__file__), HERE/'CARRY_DONOR_GPU.sbatch', carry_check.LOCK, PLAN,original.PLAN, CERTIFICATE,
             Path(base['ranking_models']),Path(base['camera_calibration']),Path(base['instruction_map'])]
    for task in eligible:
        source = SCENE_BANK/f'task_{task}'/'library.npz'
        receipt = source.with_name('verified.json')
        assert read(receipt)['bank'] == sha(source)
        files.extend((source,receipt))
    groups = {}
    for cid,item in sorted(panel['records'].items()):
        if item['actor'] != 'retrieval':
            continue
        path = Path(item['receipt'])
        reference = read(path)
        task = read(Path(base['instruction_map']))['instruction_map'][reference['first']['instruction']]
        if task in eligible:
            assert reference['condition'] == reference['method'] == 'router' and sha(path) == item['digest']
            groups[cid] = task
            files.append(path)
    assert groups
    write(LOCK,dict(sources={str(p):sha(p) for p in files},cases=groups,plus_training_inputs=0,new_policy_scores=0))


def confirmed(case):
    matches = list(HERE.glob(f'carry_donor_GPU_*/{case}.json'))
    if matches:
        path, = matches
        value = read(path)
        assert value['lock']==sha(LOCK) and value['case']==case
        return dict(value,source=str(path))
    return None


def run(task):
    import torch
    from expanded_plus.environment import bind_renderer,current_observation, hash_array, initialized,signature
    from PIL import Image
    from ..clean_appearance_router import certified_replica_renderer as cert
    from ..grasp_offset_transfer.visual_fit import Vision,setup
    from ..scene_registered_demo.run import choose,displacement
    from ..scene_retrieval_alignment.rank import posterior
    from ..scene_visual.commands import commands
    from ..scene_visual.validate import load
    from v125_plus_glass_replay.exact_glass import build_fast

    allocation = setup()
    probe,carry,panel,base = read(LOCK),read(carry_check.LOCK),original.checked(),read(PLAN)
    assert all(sha(Path(p))==h for p,h in probe['sources'].items())
    assert probe['new_policy_scores'] == probe['plus_training_inputs'] == 0
    cases = [cid for cid,t in probe['cases'].items() if t==task]
    output = HERE/f"carry_donor_GPU_{allocation['JobId']}"
    output.mkdir()
    if not cases:
        write(output/'completed.json',dict(lock=sha(LOCK),task=task,cases=[]))
        return
    _,env_type = bind_renderer(output)
    from libero.libero.envs import env_wrapper

    config = cert.load(cert.CERTIFICATE,sha(cert.CERTIFICATE))
    ordinary = env_wrapper.glass_blur
    faster = build_fast(config['library'],ordinary)

    def glass(image,severity=1):
        return (faster if 40+severity in config['glass_codes'] else ordinary)(image,severity)

    env_wrapper.glass_blur = glass
    vision = Vision()
    cameras = read(Path(base['camera_calibration']))['camera_calibration']
    coefficients = read(Path(base['ranking_models']))[str(task)]
    original_actions,events,_ = read_bank()
    bank_receipt,bank = load(task)
    assert bank_receipt['names'] == [r['name'] for r in coefficients]
    clean = original_actions[task]
    assert {row['e'] for row in bank} == clean.keys()
    floors = {r['role']:r['floor_m'] for r in carry['roles'].values() if r['task']==task}
    errors = []
    for cid in cases:
        if confirmed(cid):
            continue
        try:
            item = panel['records'][cid]
            case,receipt = item['case'],Path(item['receipt'])
            reference = read(receipt)
            assert sha(receipt)==item['digest'] and reference['choice']=='retrieval'
            with initialized(env_type,case,10) as (env,obs):
                observed = signature(env,obs,case)
                assert observed==reference['first'],[k for k in observed if observed[k]!=reference['first'][k]]
                rgb, wrist, pose = current_observation(obs)
            views = [np.asarray(Image.fromarray(i).resize((128,128),Image.Resampling.BOX)) for i in (rgb,wrist)]
            with torch.inference_mode():
                features = vision.grid(views)
            target,_ = posterior(features,pose,cameras[observed['instruction']]['geometry'],coefficients)
            initial = np.asarray(pose,dtype=np.float64)
            selected = choose(bank,initial,target)
            xyz = selected['pose'][:,:3]
            shift = displacement(xyz,np.vstack([xyz[0],selected['points']]),np.vstack([initial[:3],target]))
            packet = commands(selected,shift,pose,0).astype(np.float64)
            assert packet.shape==(8,7) and hash_array(packet)==reference['first_packet']
            path = receipt.with_name('actions.npy')
            assert sha(path)==reference['assets'][path.name]
            executed = np.load(path,allow_pickle=False)
            first_row = packet.copy()
            first_row[:,6] = np.where(packet[:,6]<.5,1,-1)
            np.testing.assert_array_equal(first_row,executed[:8])
            donor = int(selected['e'])
            still_active = min(len(executed)-1,len(clean[donor])-1,carry['prior_switches'].get(cid,len(executed))-1)
            check = carry_check.schedule(clean[donor],events[task][donor]['labels'])
            options = [(tick,role) for tick,role in check.items() if tick <= still_active and role in floors]
            alarms = []
            if options:
                stop = options[-1][0]
                np.testing.assert_array_equal(clean[donor][:stop],executed[:stop,6])
                from libero.libero.envs.env_wrapper import ControlEnv
                poses = original.prefix_pose(case,ControlEnv,executed,receipt,stop)
                aperture = carry_check.widths(poses)
                for tick,role in options:
                    maximum = float(max(aperture[tick//8-1:tick//8+1]))
                    if maximum < floors[role]:
                        alarms.append(dict(tick=tick,role=role,aperture_m=maximum,floor_m=floors[role]))
            write(output/f'{cid}.json',dict(lock=sha(LOCK),case=cid,task=task,category=case['category'],donor=donor,
                  archived_first_packet=reference['first_packet'],archived_actions=sha(path),
                  checked_ticks=len(options),proposal=next(iter(alarms),None)))
            print('Verified frozen donor',cid,donor,len(options),len(alarms),flush=True)
        except (AssertionError,RuntimeError,ValueError) as error:
            errors.append(cid)
            print('Donor probe not verified',cid,type(error).__name__,error,flush=True)
    assert not errors,errors
    write(output/'completed.json',dict(lock=sha(LOCK),task=task,cases=cases))


def report():
    probe = read(LOCK)
    assert all(sha(Path(p))==h for p,h in probe['sources'].items())
    prior = {r['case']:r['later_grasp'] for r in read(carry_check.BASE)['rows']}
    rows = [confirmed(cid) for cid in probe['cases']]
    assert all(rows)
    proposals = [dict(r,prior_success=bool(prior[r['case']])) for r in rows if r['proposal']]
    write(HERE/'carry_donor_probe_verified.json',dict(lock=sha(LOCK),rows=rows,proposals=proposals,
          eligible=sum(r['checked_ticks']>0 for r in rows),plus_training_inputs=0,new_policy_scores=0))
    print('Exact donor carry opportunities',len(rows),len(proposals),Counter(r['prior_success'] for r in proposals),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run','report'))
    cli.add_argument('task',type=int,nargs='?')
    args = cli.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(args.task)
    else:
        report()
