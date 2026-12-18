"""Check the sealed confirmation inputs without making policy observations."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path, PurePosixPath
import random
import re
import sys
import traceback
from zipfile import ZipFile

import numpy as np

from evaluation_exposure.heldout_scene_assets import VENDOR, arena_roots, archive_info, classify, indexed
from evaluation_exposure.layout_asset_coverage import object_asset_paths
from evaluation_exposure.smoke_layout_reset import WARMUP, digest_array
from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.joint_action_selection.preserve import CAP, TEAM, disk_use

from .layout_dependencies import ASSETS, RESERVED, missing_local
from .layout_resume import BufferedRanges, batches, valid
from .verify_reservation import DOWNLOAD, HERE, RECEIPT, SOURCE


PLAN = HERE/'post_route_headless_execution.json'
VISUAL_AND_LANGUAGE = {
    'Light Conditions', 'Background Textures', 'Sensor Noise', 'Camera Viewpoints', 'Language Instructions',
}


def freeze():
    sources = [Path(__file__),HERE/'HEADLESS.sbatch',SOURCE,RECEIPT,DOWNLOAD,
               HERE/'layout_dependencies.py',HERE/'layout_resume.py',VENDOR/'envs/env_wrapper.py',
               VENDOR/'envs/objects/custom_objects.py',
               VENDOR.parents[3]/'evaluation_exposure/qualify_all_locked_physics.py']
    proof = read(RECEIPT)
    assert proof['reservation']==sha(SOURCE) and proof['cases']==160 and proof['scored_rollouts']==0
    write(PLAN,dict(sources={str(p):sha(p) for p in sources}, cases=160, warmups=10, repeats=2,
                    policy_steps=0, rendered_observations=0, plus_training_inputs=0))
    print('Frozen headless qualification',sha(PLAN),flush=True)


def model_roots(cases):
    object_assets = object_asset_paths(VENDOR/'envs/objects/custom_objects.py')
    roots = set(arena_roots(cases))
    for case in cases:
        bddl = Path(case['bddl']).read_text()
        objects = re.findall(r'\(:(?:objects|fixtures)\s+([^()]*)\)',bddl)
        categories = set(re.findall(r'\s-\s+([\w-]+)','\n'.join(objects)))
        roots.update(str(Path(object_assets[name]).relative_to('assets')) for name in categories & object_assets.keys())
    return sorted(roots)


def stage(cases, out):
    roots = model_roots(cases)
    local = missing_local(roots)
    write(out/'local_closure.json',dict(roots=roots,missing=local))
    if not local:
        print('Official scene dependencies already present',len(roots),flush=True)
        return {'fetched':0,'archive_bytes':0,'http_bytes':0}
    upstream, item, url = archive_info()
    stream = BufferedRanges(url,item['size'])
    product = out/'scene_assets'
    copied = {}
    with stream, ZipFile(stream) as archive:
        lookup = indexed(archive)
        records = classify(archive,lookup,roots)
        missing = {k:v for k,v in records.items() if v['state']=='missing'}
        size = sum(record['archive_bytes'] for record in missing.values())
        write(out/'official_closure.json',dict(revision=upstream['revision'],archive_sha256=item['lfs']['sha256'],
              closure=records,missing_bytes=size))
        assert disk_use(TEAM)+size+16384*len(missing)+RESERVED+1_000_000<CAP
        inverse = {lookup[name].filename:name for name in missing}
        ranges = list(batches((lookup[name] for name in missing),sorted(x.header_offset for x in archive.infolist()),
                             archive.start_dir))
        assert sum(end-start for start,end,_ in ranges)<256*1024**2
        for start,end,entries in ranges:
            stream.fetch(start,end)
            for entry in entries:
                name = inverse[entry.filename]
                relative = PurePosixPath(name)
                assert not relative.is_absolute() and '..' not in relative.parts
                content = archive.read(entry)
                assert valid(content,missing[name])
                path = product/relative
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as handle:
                    handle.write(content)
                copied[str(path)] = sha(path)
    if copied:
        publish(product,copied,'post_route_holdout_scene_assets','shared_receipt.json',reserved_bytes=RESERVED)
    for name in missing:
        target = ASSETS/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not os.path.lexists(target):
            target.symlink_to((product/name).resolve())
        assert sha(target)==copied[str(product/name)]
    assert not missing_local(roots)
    print('Additional official scene dependencies verified',len(missing),size,flush=True)
    return {'fetched':len(missing),'archive_bytes':size,'http_bytes':stream.downloaded}


def observe(env_type, case, state, warmups):
    import torch

    seed = case['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = env_type(bddl_file_name=case['virtual_bddl'], has_renderer=False,
                   has_offscreen_renderer=False,use_camera_obs=False)
    try:
        env.seed(seed)
        obs = env.reset()
        assert not any(k.endswith('_image') for k in obs)
        assert env.get_sim_state().shape==state.shape
        env.set_init_state(state.copy())
        for _ in range(warmups):
            # The vendor wrapper applies sensor corruption to camera pixels only.
            obs, _, _, _ = env.env.step(WARMUP)
        assert not any(k.endswith('_image') for k in obs)
        expected = case['expected_robot_variant']
        robots = [type(r.robot_model).__name__ for r in env.robots]
        assert len(robots)==1 and robots[0].endswith('Panda'+(str(expected) if expected else ''))
        assert env.noise==case['expected_noise_code']
        actual = env.get_sim_state()
        assert actual.shape==state.shape and np.isfinite(actual).all()
        return dict(physics=digest_array(actual),robot=robots[0],noise=env.noise)
    finally:
        env.close()


def run():
    import torch

    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    plan = read(PLAN)
    assert all(sha(Path(p))==h for p,h in plan['sources'].items())
    reservation = read(SOURCE)
    assert reservation['scored_rollouts']==reservation['plus_training_inputs']==0
    cases = sorted(reservation['cases'],key=lambda c:(c['category']!='Clean',c['task_index'],c['case_id']))
    assert len(cases)==plan['cases']
    job=os.environ['SLURM_JOB_ID']
    out = HERE/f'headless_CPU_{job}'
    out.mkdir()
    assets = stage(cases,out)
    torch.set_num_threads(1)
    from expanded_plus.environment import official_state
    from expanded_plus.protocol import CONFIG
    from simulator_logging import prepare_simulator_logging

    sys.path.insert(0,str(VENDOR.parents[1]))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    prepare_simulator_logging(out)
    from libero.libero.envs import env_wrapper
    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    anchors, rows, errors = {}, [], []
    for case in cases:
        cid, group = case['case_id'],case['category']
        key = (case['task_index'],case['init_state_id'])
        try:
            state = official_state(case)
            first, second = [observe(env_wrapper.ControlEnv,case,state,plan['warmups']) for _ in range(plan['repeats'])]
            assert first==second
            if group=='Clean':
                anchors[key] = first['physics']
            elif group in VISUAL_AND_LANGUAGE:
                assert anchors[key]==first['physics'], 'Headless reset differs from matching clean physics'
            rows.append(dict(case=cid,category=group,two_resets_exact=True,**first))
        except Exception:
            errors.append(dict(case=cid,category=group,trace=traceback.format_exc()))
            print('Headless check failed',cid,errors[-1]['trace'],flush=True)
        if (len(rows)+len(errors))%20==0:
            print('Headless starts checked',len(rows)+len(errors),'passed',len(rows),flush=True)
    passed = not errors and len(rows)==160
    write(out/'verified.json',dict(lock=sha(PLAN),job=job,passed=passed,checks=rows,errors=errors,
          passed_by_category=dict(Counter(r['category'] for r in rows)),assets=assets,
          policy_actions=0,rendered_observations=0,scored_rollouts=0,plus_training_inputs=0))
    assert passed,(len(rows),len(errors))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[parser.parse_args().mode]()
