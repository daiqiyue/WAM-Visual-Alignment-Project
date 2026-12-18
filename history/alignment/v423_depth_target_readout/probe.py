"""Check above-table depth as a separate wrist target signal."""

from argparse import ArgumentParser
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v400_rgb_occlusion_guard import study as depth
from v401_wrist_surface_atlas import preflight as atlas
from v402_wrist_surface_consensus import verify as projection
from v422_contrastive_target_gallery import probe as gallery


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
MIX = .25
HEIGHT_FLOOR, HEIGHT_FULL, MAX_HEIGHT = .025, .12, .30
SHIFT = (5, 7)
ARMS = ('appearance', 'height', 'combined', 'shifted_height')
V422_CLEAN = gallery.BASE / 'verified_clean.json'
V422_TRANSFER = gallery.BASE / 'verified_transfer.json'
DEPTH_LOCK = projection.FIXED
REPORT = 'verified.json'
read = gallery.read


def foreground(raw_depth, expected_depth, valid, support, ray_vertical, fixed_scale):
    """Estimate height in metres by differencing the current ray and table ray."""
    valid_depth = np.isfinite(raw_depth) & (raw_depth > 0)
    selected = support & valid_depth
    scale = float(np.median(expected_depth[selected] / raw_depth[selected])) if selected.sum() >= projection.MIN_PIXELS else fixed_scale
    height = (raw_depth * scale - expected_depth) * ray_vertical
    allowed = valid & valid_depth & (ray_vertical < 0) & (height < MAX_HEIGHT)
    evidence = np.where(allowed, np.clip((height - HEIGHT_FLOOR) / (HEIGHT_FULL - HEIGHT_FLOOR), 0., 1.), 0.)
    return evidence, scale


def fixture():
    plane = np.full((64, 64), .4)
    raw = plane.copy() * 2
    raw[8:16, 10:18] = .6
    valid = np.ones_like(plane, dtype=bool)
    evidence, scale = foreground(raw, plane, valid, valid, -np.ones_like(plane), 1.)
    assert scale == .5
    assert np.array_equal(evidence > 0, raw < .8)
    assert np.allclose(evidence[8:16, 10:18], (.1 - HEIGHT_FLOOR) / (HEIGHT_FULL - HEIGHT_FLOOR))


def clean_calibration():
    info = read(DEPTH_LOCK)
    surface = read(projection.FIT)
    previous = read(atlas.BASE / 'verified.json')
    assert info['train_episodes'] == 20 and info['plus_inputs'] == info['optimizer_updates'] == 0
    assert float(info['scale']) > 0 and sha(info['source']) == info['sha256']
    assert previous['no_plus_inputs'] and surface['plan'] == previous['plan']
    assert set(surface['cells']) == set(map(str, range(10)))
    palettes = {}
    for task, values in surface['cells'].items():
        ids, colors = zip(*sorted((int(k), v) for k, v in values.items()), strict=True)
        palettes[int(task)] = np.array(ids), np.array(colors)
    return info['scale'], palettes


def freeze():
    fixture()
    clean_calibration()
    past = gallery.checked()
    archive = read(V422_TRANSFER)
    assert archive['plan'] == past['identity_sha256'] and archive['no_train_or_new_policy_rollouts']
    assert archive['total_pairs'] == 40 and archive['paired_visible'] == 36
    assert all(sha(f) == h for f, h in archive['sources'].items())
    clean = read(V422_CLEAN)
    assert clean['plan'] == past['identity_sha256'] and clean['source_bank_sha256'] == sha(gallery.BANK)
    assert clean['plus_used_for_fit'] == 0
    files = [Path(__file__), *BASE.glob('*.sbatch'), V422_CLEAN, V422_TRANSFER, gallery.PLAN, gallery.BANK,
             depth.PLAN, DEPTH_LOCK, projection.FIT, atlas.BASE / 'verified.json', depth.SOURCE / 'model.safetensors',
             *map(Path, archive['sources'])]
    plan = dict(utc=now(), reference=archive['plan'], cases=past['pairs'], lead=past['lead'], arms=ARMS, height_weight=MIX,
                height_metres=[HEIGHT_FLOOR, HEIGHT_FULL, MAX_HEIGHT], shifted_geometry=SHIFT,
                original_clean_only=True, new_optimizer_updates=0, scored_rollouts=0, formal_cases=0,
                sources={str(f): sha(f) for f in files})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('DEPTH_TARGET_READOUT_LOCKED', plan['identity_sha256'], flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in plan['sources'].items())
    return plan


def height_grid(raw, pose, rig, table_z, palette, fixed_scale):
    support, expected, _ = projection.project(pose, rig, table_z, *palette)
    origin, _ = depth.geometry.stereo.camera.camera(pose, rig['wrist'])
    okay = (expected >= .07) & (expected <= 1.5)
    vertical = np.divide(table_z - origin[2], expected, where=okay, out=np.zeros_like(expected))
    evidence, scale = foreground(raw, expected, okay, support, vertical, fixed_scale)
    grid = projection.GRID_IDS.ravel()
    average = np.bincount(grid, weights=evidence.ravel(), minlength=196) / np.bincount(grid, minlength=196)
    return average, scale, int(support.sum())


def localization(visual_score, height, center):
    rgb_rank = (rankdata(visual_score, method='average') - 1) / 195
    height_rank = (rankdata(height, method='average') - 1) / 195
    shifted = np.roll(height_rank.reshape(14, 14), SHIFT, axis=(0, 1)).ravel()
    options = (visual_score, height, rgb_rank + MIX * height_rank, rgb_rank + MIX * shifted)
    peaks = {name: int(x.argmax()) for name, x in zip(ARMS, options, strict=True)}
    error = {name: float(256 * np.linalg.norm(gallery.gallery.GRID[peak] - center)) for name, peak in peaks.items()}
    return peaks, error


def encoder_setup():
    import torch

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    # Keep parameter version counters available for the frozen-model audit.
    with torch.no_grad():
        model = depth.build_model()
    return model


def inference(model, state, vector, bank, rgb, pose, rig, table, calibration, center):
    fixed, palettes = calibration
    task = int(np.argmax(state[:10]))
    score, _, refs = gallery.score(state, vector, bank)
    estimated, seconds = depth.predict(model, [rgb], rig['wrist']['fovy'])
    heights, scale, support = height_grid(estimated[0], pose, rig, table, palettes[task], fixed)
    peaks, error = localization(score, heights, center)
    return dict(error_px=error, peaks=peaks, template_episodes=refs.tolist(), projected_table_pixels=support,
                depth_seconds=seconds, scale=scale, nonzero_height_cells=int(np.count_nonzero(heights)))


def run(suite):
    import torch

    plan = checked()
    model = encoder_setup()
    versions = [p._version for p in model.parameters()]
    calib = clean_calibration()
    rigs = {gallery.normalized_text(key): value for key, value in depth.geometry.rigs().items()}
    original = read(gallery.CLEAN)
    episodes = {row['episode_index']: row for row in original['episodes']}
    tasks = {gallery.normalized_text(row['instruction']): row['task_index'] for row in episodes.values()}
    assert set(tasks) == rigs.keys() and len(tasks) == 10
    with np.load(gallery.BANK, allow_pickle=False) as loaded:
        bank = dict(loaded)
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    if suite == 'held':
        rows = run_held(model, bank, calib, rigs, original, episodes)
    else:
        rows = run_replay(suite, model, bank, calib, rigs, tasks, plan, out)
    assert versions == [p._version for p in model.parameters()]
    write(out / 'completed.json', dict(plan=plan['identity_sha256'], suite=suite, rows=rows, scored_rollouts=0, policy_updates=0))
    print('DEPTH_TARGET_READOUT_MEASURED', suite, len(rows), flush=True)


def run_held(model, bank, calib, rigs, original, episodes):
    _, held = gallery.clean_rows()
    reference = read(V422_CLEAN)['held_rows']
    keys = {}
    for i, row in enumerate(held['rows']):
        ep, frame = row['window']['episode_index'], row['window']['frame']
        assert (ep, frame) not in keys and episodes[ep]['split'] == 'validation'
        keys[ep, frame] = i
    root = ROOT / 'phase1/assets' / original['repo_id']
    output = []
    for (ep, frame), rgb, pose in atlas.samples(root, sorted(keys)):
        i = keys[ep, frame]
        state = held['states'][i]
        np.testing.assert_allclose(state[10:16], pose, atol=1e-7, rtol=0)
        instruction = gallery.normalized_text(episodes[ep]['instruction'])
        rig, table_z = rigs[instruction]
        result = inference(model, state, held['visual'][i], bank, rgb, pose, rig, table_z, calib, held['coords'][i])
        assert result['peaks']['appearance'] == reference[i]['peaks']['target_only']
        output.append(dict(episode=ep, frame=frame, row=i, **result))
    assert len(output) == len(keys) == 47
    return output


def run_replay(suite, model, bank, calib, rigs, tasks, plan, out):
    import torch
    from transformers import Dinov2WithRegistersModel
    from wrappers.models import CurrentObservation

    past = read(V422_TRANSFER)
    referee = {row[suite]['case']: row[suite] for row in past['rows']}
    render = gallery.render_and_score
    past_render = gallery.paired_states.checked()
    case_assets = render.inputs(gallery.paired_states.SNAPSHOT_JOB)
    _, _, protocol, _ = case_assets
    assert len(referee) == (18 if suite == 'clean' else 36)
    dino, info = Dinov2WithRegistersModel.from_pretrained(str(gallery.ENCODER), local_files_only=True, output_loading_info=True)
    assert not any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    dino = dino.eval().requires_grad_(False).cuda()
    projection_weights = torch.randn((768, 64), generator=torch.Generator().manual_seed(24601)).cuda() / 8
    rows = []
    lead = plan['lead']
    prior_run = 7231774 if suite == 'clean' else 7231775
    references = read(gallery.paired_states.BASE / f'GPU_{prior_run}/completed.json')['rows']
    with TemporaryDirectory(dir='/tmp', prefix='researcher_depth_target_') as temp:
        with patch.multiple(render, BASE=BASE, inputs=lambda _: case_assets):
            render.render(gallery.paired_states.SNAPSHOT_JOB, suite, temp)
        for key, previous in referee.items():
            receipt = read(out / suite / f'{key}.json')
            assert receipt == read(past_render['old_frame_reports'][key]) and receipt['start_exact']
            stamp = receipt['frames'][str(lead)]
            assert stamp == previous['stamp']
            with np.load(Path(temp) / f'{key}.npz', allow_pickle=False) as data:
                gallery.registered_score.check_arrays(data, lead, stamp)
                rgb, wrist, pose = (data[f'{lead}_{k}'] for k in ('image', 'wrist', 'pose'))
            instruction = protocol['cases'][key]['actual']['instruction']
            normalized = gallery.normalized_text(instruction)
            query = CurrentObservation(rgb, wrist, pose, instruction)
            state = np.r_[np.eye(10)[tasks[normalized]], pose, stamp['frame'] / 520]
            with torch.no_grad():
                vector = gallery.gallery.source.teacher_grid(dino, query, projection_weights)[1].cpu().numpy().astype(np.float16).astype(np.float32)
            label = references[key]['views']['robot0_eye_in_hand']['center']
            assert label['in_frame']
            center = np.array(label['pixel_128']) / 128
            rig, table_z = rigs[normalized]
            result = inference(model, state, vector, bank, wrist, pose[:6], rig, table_z, calib, center)
            assert result['peaks']['appearance'] == previous['peaks']['target_only']
            assert result['template_episodes'] == previous['neighbors']
            assert abs(result['error_px']['appearance'] - previous['error_px']['target_only']) < 1e-9
            rows.append(dict(case=key, clean=previous['clean'], stamp=stamp, **result))
    return rows


def aggregate(rows, episode_key):
    labels = sorted({r[episode_key] for r in rows})
    errors = np.array([[np.mean([r['error_px'][a] for r in rows if r[episode_key] == e]) for a in ARMS] for e in labels])
    samples = np.random.default_rng(423).integers(len(labels), size=(3000, len(labels)))
    comparison = {ref: np.quantile((errors[:, 2] - errors[:, i])[samples].mean(axis=1), [.025, .975]).tolist()
                  for i, ref in enumerate(ARMS) if ref != 'combined'}
    return dict(windows=len(rows), episodes=len(labels), error_px=dict(zip(ARMS, errors.mean(axis=0).tolist(), strict=True)),
                combined_minus_control_interval_px=comparison, frames_with_height=sum(r['nonzero_height_cells'] > 0 for r in rows))


def audit(jobs):
    plan = checked()
    assert len(jobs) == 3
    output, paths = {}, {}
    for name, job, count in zip(('held', 'clean', 'plus'), jobs, (47, 18, 36), strict=True):
        slurm_done(job)
        source = BASE / f'GPU_{job}/completed.json'
        result = read(source)
        assert result['plan'] == plan['identity_sha256'] and result['suite'] == name and len(result['rows']) == count
        assert result['policy_updates'] == result['scored_rollouts'] == 0
        paths[str(source)] = sha(source)
        output[name] = result['rows']
    clean = {r['case']: r for r in output['clean']}
    for row in output['plus']:
        paired = clean[plan['cases'][row['case']]]
        assert paired['template_episodes'] == row['template_episodes']
        assert all(paired['stamp'][k] == row['stamp'][k] for k in ('frame', 'proprio', 'exact_physics_hash'))
    summary = {name: aggregate(rows, 'episode' if name == 'held' else 'clean') for name, rows in output.items()}
    write(BASE / REPORT, dict(utc=now(), plan=plan['identity_sha256'], score=summary, rows=output, source_sha256=paths,
                             total_exposed_plus_cases=40, scored_policy_rollouts=0, formal_cases=0))
    print('DEPTH_TARGET_READOUT_VERIFIED', summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('fixture')
    stages.add_parser('freeze')
    stages.add_parser('run').add_argument('suite', choices=('held', 'clean', 'plus'))
    stages.add_parser('audit').add_argument('jobs', nargs='+')
    args = vars(parser.parse_args())
    {'fixture': fixture, 'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
