"""Calibrate local wrist-backed layout repair on original clean demonstrations."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research_week_20261204.local_grasp_likelihood.geometry import predict, project, sample_grid
from . import qualify as source
from .wrist_only import distillation, width


HERE = Path(__file__).resolve().parent
LOCK = HERE/'landmark_repair_lock.json'
WRIST = HERE/'wrist_only/width_GPU_7587380'
OFFSETS = [(0,0), *((dx*r,dy*r) for r in (8,16) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))]


def freeze():
    data = source.read(source.LOCK)
    proof = source.read(WRIST/'verified.json')
    assert data['original_clean_only'] and data['plus_rows']==proof['plus_inputs']==0
    assert proof['lock']==source.sha(width.LOCK) and proof['selected_width']==64
    assert (proof['training_episodes'],proof['validation_episodes'])==(308,70)
    assert proof['sources'][str(WRIST/'models.json')]==source.sha(WRIST/'models.json')
    paths = (Path(__file__),HERE/'LANDMARK_REPAIR.sbatch',HERE/'landmark_repair_protocol.md',source.LOCK,
             WRIST/'verified.json',WRIST/'models.json',width.LOCK)
    source.write(LOCK,dict(sources={str(p):source.sha(p) for p in paths},original_clean_only=True,plus_inputs=0,
                           train_episodes=308,validation_episodes=70,shift_pixels=OFFSETS,
                           cutoff_quantile=.98,wrist_spread_quantile=.75,disagreement_scale_quantile=.75,
                           disagreement_scale_floor_cm=1.0,minimum_wrist_support=.8,minimum_wrist_examples=8))
    print('Locked per-landmark repair',source.sha(LOCK),flush=True)


def estimates(wide, narrow, pose, camera, joint_head, wrist_head, shift):
    assert wide.shape==(2,14,14,64) and narrow.shape==(2,14,14,32)
    locations = []
    for joint,wrist in zip(joint_head,wrist_head,strict=True):
        assert joint['name']==wrist['name'] and joint['fixed']==wrist['fixed']
        if joint['fixed']:
            locations.append(dict(joint=joint['mean'], wrist=joint['mean'], fixed=True))
            continue
        xyz = np.asarray(joint['points'])
        prior = np.asarray(joint['prior'])
        assert joint['points']==wrist['points'] and joint['prior']==wrist['prior']
        external_uv, outside = project(xyz,pose,camera,'external')
        wrist_uv, inside = project(xyz,pose,camera,'wrist')
        offset = np.asarray(shift)/128
        if np.any(offset):
            external_uv = external_uv+offset
            outside = outside & (external_uv>=0).all(1) & (external_uv<1).all(1)
        a = sample_grid(narrow[0],external_uv,outside)
        b = sample_grid(narrow[1],wrist_uv,inside)
        joint_mean = predict(np.column_stack((a,b)),prior,joint['dino'])@xyz
        local = predict(sample_grid(wide[1],wrist_uv,inside),prior,wrist['64'])
        wrist_mean = local@xyz
        radius = float(100*np.sqrt(local@np.square(xyz[:,:2]-wrist_mean[:2]).sum(axis=1)))
        discrepancy = float(100*np.linalg.norm(joint_mean[:2]-wrist_mean[:2]))
        locations.append(dict(joint=joint_mean.tolist(),wrist=wrist_mean.tolist(),fixed=False,spread_cm=radius,
                              disagreement_cm=discrepancy,wrist_support=float(inside.mean()),name=joint['name']))
    return locations


def eligible(point, calibration, settings):
    return calibration is not None and point['wrist_support']>=settings['minimum_wrist_support'] and point['spread_cm']<=calibration['radius_limit_cm']


def calibrate(train, joint_head, settings):
    items = {}
    for i,head in enumerate(joint_head):
        if head['fixed']:
            continue
        records = [(r['estimates'][i],r['xyz'][i]) for r in train]
        supported = [(point,actual) for point,actual in records if point['wrist_support']>=settings['minimum_wrist_support']]
        if len(supported)<settings['minimum_wrist_examples']:
            continue
        limit = float(np.quantile([p['spread_cm'] for p,_ in supported],settings['wrist_spread_quantile'],method='higher'))
        sharper = [(point,actual) for point,actual in supported if point['spread_cm']<=limit]
        if len(sharper)<settings['minimum_wrist_examples']:
            continue
        wrist_error = np.mean([np.square(np.subtract(p['wrist'],y)[:2]).sum() for p,y in sharper])
        mean_error = np.mean([np.square(np.subtract(head['mean'],y)[:2]).sum() for _,y in sharper])
        if wrist_error>=mean_error:
            continue
        scale = max(settings['disagreement_scale_floor_cm'],float(np.quantile([p['disagreement_cm'] for p,_ in sharper],
                    settings['disagreement_scale_quantile'],method='higher')))
        items[head['name']] = dict(radius_limit_cm=limit,scale_cm=scale,sharp_training_rows=len(sharper),
                                   wrist_mse_cm2=float(1e4*wrist_error),mean_mse_cm2=float(1e4*mean_error))
    return items


def fused(locations, calibration, threshold, settings):
    scored = []
    for point in locations:
        item = calibration.get(point.get('name'))
        active = eligible(point,item,settings)
        value = point['disagreement_cm']/item['scale_cm'] if active else 0.
        scored.append(value)
    return [p['wrist'] if v>threshold else p['joint'] for p,v in zip(locations,scored,strict=True)],scored


def summarize(rows):
    scores = {}
    for magnitude in (0,8,16):
        batch = [r for r in rows if max(map(abs,r['shift_px']))==magnitude]
        scores[str(magnitude)] = dict(cases=len(batch), episodes=len({r['episode'] for r in batch}),
                                      triggered=sum(bool(r['overrides']) for r in batch),
                                      errors_cm={k:float(np.mean([r['error_cm'][k] for r in batch])) for k in ('joint','wrist64','repair')},
                                      improved=sum(r['error_cm']['repair']<r['error_cm']['joint']-1e-8 for r in batch),
                                      worsened=sum(r['error_cm']['repair']>r['error_cm']['joint']+1e-8 for r in batch))
    return scores


def run():
    import h5py
    import torch
    from transformers import Dinov2WithRegistersModel
    from v150_clean_demo_physics.range_h5 import RangeFile
    from v315_raw_camera_probe_recovery.extract import teacher_grid
    from v499_authorized_ice_evaluation.dispatch import live_allocation
    from wrappers.models import CurrentObservation

    plan, data = source.read(LOCK),source.read(source.LOCK)
    for contents in (plan,data,source.read(WRIST/'verified.json')):
        distillation.verify_manifest(contents)
    assert plan['original_clean_only'] and plan['plus_inputs']==data['plus_rows']==0
    allocation = live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    encoder, meta = Dinov2WithRegistersModel.from_pretrained(str(source.DINO),local_files_only=True,output_loading_info=True)
    assert not any(meta.get(key) for key in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    encoder.eval().requires_grad_(False).cuda()
    projection = torch.randn((768,64),generator=torch.Generator().manual_seed(24601)).cuda()/64**.5
    reduction = torch.randn((64,32),generator=torch.Generator().manual_seed(26502)).cuda()/32**.5
    raw = source.read(source.RAW)['tasks']
    cameras = source.read(source.CALIBRATION)['camera_calibration']
    joint = source.read(source.FITTED/'models.json')
    joint_reference = source.read(source.FITTED/'validation_predictions.json')
    wrist = source.read(WRIST/'models.json')
    wrist_reference = {r['episode']:r['estimates']['64'] for r in source.read(WRIST/'clean_validation.json')['rows']}
    output = HERE/f"repair_GPU_{allocation['JobId']}"
    output.mkdir()
    calibrations, training_scores, heldout_rows = {}, [], []
    seen = {'train':set(),'validation':set()}
    with torch.inference_mode():
        for task,split in data['tasks'].items():
            spec = raw[task]
            assert 'libero_10' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
            instruction = split['instruction']
            geometry = cameras[instruction]['geometry']
            folder = source.BANK/f'task_{task}'
            approval, bank = source.read(folder/'verified.json'),folder/'library.npz'
            assert source.sha(bank)==approval['bank'] and set(approval['train_ids'])==set(split['train'])
            assert set(approval['val_ids'])==set(split['validation'])
            train, val = [], []
            truth = source.read(folder/'validation_labels.json')
            with np.load(bank,allow_pickle=False) as archive, RangeFile(spec['url'],byte_limit=256*1024**2) as stream,h5py.File(stream,'r') as database:
                for sample in spec['samples']:
                    episode, fold = sample['episode'],sample['split']
                    assert episode in split[fold] and episode not in (seen['train']|seen['validation'])
                    seen[fold].add(episode)
                    demo = database['data'][sample['raw_demo']]
                    images = [np.ascontiguousarray(demo['obs/'+key][0][::-1,::-1]) for key in ('agentview_rgb','eye_in_hand_rgb')]
                    pose = np.r_[demo['obs/ee_states'][0],demo['obs/gripper_states'][0]].astype(np.float32)
                    observation = CurrentObservation(*images,pose,instruction)
                    features = teacher_grid(encoder,observation,projection)
                    wide = features.reshape(2,14,14,64).cpu().numpy()
                    narrow = (features@reduction).reshape(2,14,14,32).cpu().numpy()
                    variants = OFFSETS if fold=='validation' else OFFSETS[:1]
                    for shift in variants:
                        result = estimates(wide,narrow,pose,geometry,joint[task],wrist[task],shift)
                        if fold=='train':
                            train.append(dict(episode=episode,estimates=result,xyz=archive[f'e{episode}_points'].tolist()))
                        else:
                            if shift==(0,0):
                                np.testing.assert_allclose([p['joint'] for p in result],joint_reference[str(episode)]['dino'],rtol=0,atol=2e-6)
                                np.testing.assert_allclose([p['wrist'] for p in result],wrist_reference[episode],rtol=0,atol=2e-6)
                            val.append(dict(task=task,episode=episode,shift_px=list(shift),estimates=result,xyz=truth[str(episode)]))
            calibrations[task] = calibrate(train,joint[task],plan)
            for r in train:
                _, scores = fused(r['estimates'],calibrations[task],np.inf,plan)
                training_scores.append(dict(task=task,episode=r['episode'],max_score=max(scores)))
            heldout_rows.extend(val)
            print('Verified repair features',task,len(train),len(val)//len(OFFSETS),flush=True)
    assert len(seen['train'])==len(training_scores)==308 and len(seen['validation'])==70 and len(heldout_rows)==70*len(OFFSETS)
    threshold = float(np.quantile([r['max_score'] for r in training_scores],plan['cutoff_quantile'],method='higher'))
    rows = []
    for r in heldout_rows:
        locations = r['estimates']
        estimate, scores = fused(locations,calibrations[r['task']],threshold,plan)
        movable = np.array([not p['fixed'] for p in locations])
        truth = np.asarray(r['xyz'])[movable]
        predictions = dict(joint=[p['joint'] for p in locations],wrist64=[p['wrist'] for p in locations],repair=estimate)
        errors = {k:float(100*np.linalg.norm(np.asarray(v)[movable]-truth,axis=1).mean()) for k,v in predictions.items()}
        changed = [p['name'] for p,v in zip(locations,scores,strict=True) if v>threshold]
        rows.append(dict(task=r['task'],episode=r['episode'],shift_px=r['shift_px'],overrides=changed,error_cm=errors))
    summary = summarize(rows)
    clean = summary['0']['errors_cm']
    eligible_num = sum(map(len,calibrations.values()))
    flags = dict(usable_landmarks=eligible_num>0,clean_excess_at_most_0_05_cm=clean['repair']-clean['joint']<=.05,
                 benefits_under_each_shift_size=all(summary[k]['errors_cm']['repair']<summary[k]['errors_cm']['joint'] for k in ('8','16')))
    fitted, details = output/'calibration.json',output/'clean_validation.json'
    source.write(fitted,dict(threshold=threshold,calibrations=calibrations,training_scores=training_scores))
    source.write(details,dict(rows=rows,summary=summary))
    source.write(output/'verified.json',dict(lock=source.sha(LOCK),job=allocation['JobId'],train=308,validation=70,
                 calibration=source.sha(fitted),validation_sha256=source.sha(details),summary=summary,
                 qualifying=flags,screen_passed=all(flags.values()),plus_inputs=0,policy_rollouts=0))
    print('Clean and proxy-shift results',summary,flags,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run'))
    mode = cli.parse_args().mode
    freeze() if mode=='freeze' else run()
