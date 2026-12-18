"""Compare frozen one- and two-camera corrections at exact archived physical states."""

from argparse import ArgumentParser
from contextlib import ExitStack
import os
from pathlib import Path
import sys

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v415_visual_recovery_bound import probe as replay


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
EXTERIOR = BASE.parent / 'v368_clean_robust_background'
WRIST = BASE.parent / 'v406_texture_activated_wrist_atlas'
WRIST_CORE = BASE.parent / 'v404_dino_protected_atlas/core.py'
EXTERIOR_CORE = BASE.parent / 'v367_clean_static_background/atlas.py'
REFERENCE = replay.BASE / 'verified.json'
STEPS = (64, 192)
ARMS = ('native', 'exterior', 'wrist', 'dual', 'matched_clean')
read = replay.read


def combine(current, exterior, wrist):
    assert all(o.proprio is current.proprio and o.instruction == current.instruction for o in (exterior, wrist))
    assert exterior.wrist_image is current.wrist_image and wrist.image is current.image
    return type(current)(exterior.image, wrist.wrist_image, current.proprio, current.instruction)


def fixture():
    from collections import namedtuple

    observation = namedtuple('Observation', 'image wrist_image proprio instruction')
    current = observation(object(), object(), object(), 'task')
    exterior = current._replace(image=object())
    wrist = current._replace(wrist_image=object())
    assert combine(current, exterior, wrist) == current._replace(image=exterior.image, wrist_image=wrist.wrist_image)
    assert combine(current, current, current) == current


def freeze():
    fixture()
    old = replay.checked()
    reference = read(REFERENCE)
    assert reference['plan'] == old['identity_sha256'] and reference['actual_continuations'] == 72
    assert reference['privileged_diagnostic'] and all(sha(f) == h for f, h in reference['sources'].items())
    exterior, wrist, admission = (read(EXTERIOR / 'verified.json'), read(WRIST / 'plan.json'), read(WRIST / 'verified.json'))
    atlas_path = EXTERIOR / 'clean_external_atlas.npz'
    assert sha(atlas_path) == exterior['artifact_sha256']
    assert exterior['source_train_episodes'] == 308 and exterior['plus_inputs'] == 0
    assert wrist['identity_sha256'] == admission['plan'] and admission['no_plus_inputs'] and admission['no_model_updates']
    assert wrist['checkpoint'] == old['source_checkpoint']['receipt']['sha256']
    wrist_weights = Path(wrist['readout'])
    files = [Path(__file__), *BASE.glob('*.sbatch'), *BASE.glob('*.sh'), replay.PLAN, REFERENCE, EXTERIOR_CORE, WRIST_CORE,
             EXTERIOR / 'verified.json', WRIST / 'plan.json', WRIST / 'verified.json', atlas_path, wrist_weights]
    proof = dict(utc=now(), replay=old['identity_sha256'], cases=old['shards'], steps=STEPS, arms=ARMS,
                 wrist_cutoff=wrist['training_only_cutoff'], wrist_readout=str(wrist_weights),
                 train_data='existing original clean LIBERO-10 fit only', new_optimizer_updates=0, scored_rollouts=0,
                 test_data_fit=0, formal_cases=0, shared_writes=0, sources={str(path): sha(path) for path in files},
                 primary='equal-case first-four XYZ command RMSE to unchanged v184 on exact matched clean pixels at step 64')
    proof['identity_sha256'] = digest(proof)
    assert not PLAN.exists()
    write(PLAN, proof)
    print('TWO_VIEW_ATLAS_LOCKED', proof['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


class Correction:
    def __init__(self, plan):
        from v367_clean_static_background import atlas
        from v404_dino_protected_atlas.core import ARMS as WRIST_ARMS, AtlasCorrection

        with np.load(EXTERIOR / 'clean_external_atlas.npz', allow_pickle=False) as values:
            self.bank = dict(zip(values['instructions'].tolist(), zip(values['low'], values['high'], values['allowed'], strict=True), strict=True))
        self.project = atlas.project
        self.wrist = AtlasCorrection(plan['wrist_readout'])
        self.wrist_arm = WRIST_ARMS[1]
        self.cutoff = plan['wrist_cutoff']

    def views(self, current):
        fit = self.bank.get(current.instruction)
        if fit is None:
            return current, current, current
        image, edits = self.project(current.image, *fit)
        exterior = type(current)(image, current.wrist_image, current.proprio, current.instruction) if edits.any() else current
        wrist, edits, _ = self.wrist.apply(current, (self.wrist_arm,))[self.wrist_arm]
        if edits.sum() <= self.cutoff:
            wrist = current
        return exterior, wrist, combine(current, exterior, wrist)


def measure(runtime, env_class, record, archived, initial, correction, historical):
    start_reference = read(record['case']['canonical_start_reference'])
    key = record['case']['case_id']
    instruction = start_reference['instruction']
    results = []
    with ExitStack() as stack:
        def create(bddl):
            env = env_class(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            stack.callback(env.close)
            return env, replay.initialize(env, initial)

        plus, raw = create(record['plus_bddl'])
        clean, pristine = create(record['clean_bddl'])
        first = replay.observe(raw, instruction)
        state = replay.physics(plus)
        assert start_reference == dict(image_sha256=replay.array_hash(first.image), wrist_sha256=replay.array_hash(first.wrist_image),
                                       proprio_sha256=replay.array_hash(first.proprio), instruction=instruction,
                                       post_warmup_simulator_state_sha256=replay.array_hash(state))
        np.testing.assert_array_equal(state, np.load(record['initial'], allow_pickle=False))
        replay.same_physics(plus, clean)
        for step, cmd in enumerate(archived[:max(STEPS)], 1):
            raw, pristine, done, success = replay.step_pair(plus, clean, cmd)
            assert not done and not success
            if step not in STEPS:
                continue
            old = historical[key, step]
            state_hash = replay.array_hash(replay.physics(plus))
            assert state_hash == old['branch_physics_sha256']
            current, twin = [replay.observe(raw_view, instruction) for raw_view in (raw, pristine)]
            np.testing.assert_array_equal(current.proprio, twin.proprio)
            witnesses = {view: [replay.array_hash(getattr(obs, view)) for obs in (current, twin)] for view in ('image', 'wrist_image')}
            assert witnesses == old['raw_and_reference_rgb']
            seed = replay.BASE_SEED + step // replay.BLOCK
            inputs = (current, *correction.views(current), twin)
            actions = {arm: replay.predict(runtime, obs, seed) for arm, obs in zip(ARMS, inputs, strict=True)}
            np.testing.assert_array_equal(actions['native'], archived[step:step + replay.BLOCK])
            np.testing.assert_array_equal(actions['matched_clean'], np.load(old['actions'], allow_pickle=False)[:replay.BLOCK])
            edits = {arm: [int(np.any(getattr(current, view) != getattr(obs, view), axis=-1).sum()) for view in ('image', 'wrist_image')]
                     for arm, obs in zip(ARMS, inputs, strict=True)}
            assert edits['dual'] == [edits['exterior'][0], edits['wrist'][1]] and not (edits['exterior'][1] or edits['wrist'][0])
            results.append(dict(case=key, step=step, seed=seed, physics=state_hash, edits=edits,
                                actions={k: v.tolist() for k, v in actions.items()}))
    return results


def history():
    return {(row['case'], row['branch_step']): row for row in read(REFERENCE)['rows'] if row['condition'].startswith('both_')}


def run(shard):
    import torch
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, old, historical = checked(), replay.checked(), history()
    assert plan['replay'] == old['identity_sha256']
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(replay.ROOT / 'alignment/configs/libero_plus')
    sys.path.insert(0, str(replay.VENDOR))
    bind_egl_to_current_cuda(out / 'binding')
    from libero.libero.envs import OffScreenRenderEnv, env_wrapper

    assert Path(env_wrapper.__file__).is_relative_to(replay.VENDOR)
    checkpoint = old['source_checkpoint']
    source = gallery.checked()
    assert source['source_checkpoint'] == checkpoint
    runtime = native.restored(out, {'checkpoint': checkpoint['receipt']['sha256']}, checkpoint, source)
    fingerprint = FrozenCheckpointFingerprint()
    assert fingerprint(runtime.model) == checkpoint['fingerprint']
    runtime.model.requires_grad_(False)
    correction = Correction(plan)
    rows = []
    with torch.no_grad():
        for key in plan['cases'][str(shard)]:
            record = old['cases'][key]
            initial = torch.load(record['plus_init'], map_location='cpu', weights_only=False)[record['case']['spec']['init_state_id']]
            assert replay.array_hash(np.asarray(initial, dtype=np.float64)) == record['raw']
            archived = np.load(record['actions'], allow_pickle=False)
            rows.extend(measure(runtime, OffScreenRenderEnv, record, archived, initial, correction, historical))
            write(out / 'progress.json', dict(plan=plan['identity_sha256'], rows=rows))
            print('TWO_VIEW_ATLAS_MEASURED', key, flush=True)
    assert fingerprint(runtime.model) == checkpoint['fingerprint']
    write(out / 'completed.json', dict(plan=plan['identity_sha256'], shard=shard, rows=rows, optimizer_updates=0,
                                       checkpoint=checkpoint['receipt']['sha256'], scored_rollouts=0))


def audit(jobs):
    from v166_clean_object_motion_readout.probe import slurm_done

    p, old, historical = checked(), replay.checked(), history()
    assert len(jobs) == len(p['cases'])
    records, sources = [], {}
    for shard, job in enumerate(jobs):
        slurm_done(job)
        file = BASE / f'GPU_{job}/completed.json'
        data = read(file)
        assert data['plan'] == p['identity_sha256'] and data['shard'] == shard
        assert data['checkpoint'] == old['source_checkpoint']['receipt']['sha256']
        assert data['optimizer_updates'] == data['scored_rollouts'] == 0
        assert [(r['case'], r['step']) for r in data['rows']] == [(case, step) for case in p['cases'][str(shard)] for step in STEPS]
        sources[str(file)] = sha(file)
        for row in data['rows']:
            case, step = row['case'], row['step']
            match = historical[case, step]
            assert row['seed'] == match['first_seed'] and row['physics'] == match['branch_physics_sha256']
            actions = {k: np.asarray(v, dtype=np.float32) for k, v in row['actions'].items()}
            assert set(actions) == set(ARMS) and all(a.shape == (8, 7) and np.isfinite(a).all() for a in actions.values())
            display = match['actions']
            assert sha(display) == match['actions_sha256']
            np.testing.assert_array_equal(actions['matched_clean'], np.load(display, allow_pickle=False)[:8])
            np.testing.assert_array_equal(actions['native'], np.load(old['cases'][case]['actions'], allow_pickle=False)[step:step + 8])
            error = {k: (a[:4] - actions['matched_clean'][:4]) for k, a in actions.items() if k != 'matched_clean'}
            row['metrics'] = {k: dict(xyz=float(np.sqrt(np.mean(e[:, :3]**2))), rotation=float(np.sqrt(np.mean(e[:, 3:6]**2))),
                                     gripper=int(np.count_nonzero(e[:, 6]))) for k, e in error.items()}
            records.append(row)
    assert len(records) == len(historical) == 48
    summary = {}
    for step in STEPS:
        rows = [row for row in records if row['step'] == step]
        summary[step] = {arm: {metric: float(np.mean([r['metrics'][arm][metric] for r in rows]))
                               for metric in ('xyz', 'rotation', 'gripper')} for arm in ARMS[:-1]}
    result = dict(utc=now(), plan=p['identity_sha256'], states=len(records), checkpoint=old['source_checkpoint']['receipt']['sha256'],
                  summary=summary, rows=records, sources=sources, scored_rollouts=0, optimizer_updates=0)
    assert not (BASE / 'verified.json').exists()
    write(BASE / 'verified.json', result)
    print('TWO_VIEW_ATLAS_VERIFIED', summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('fixture')
    stages.add_parser('freeze')
    stages.add_parser('run').add_argument('shard', type=int, choices=range(replay.SHARDS))
    stages.add_parser('audit').add_argument('jobs', nargs='+')
    args = vars(parser.parse_args())
    {'fixture': fixture, 'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
