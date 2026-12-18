"""Validate foreground-protected wrist spectral correction against an equal-edit control."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v415_visual_recovery_bound import probe as replay
from v418_two_view_clean_atlas import probe as paired
from v429_phase_preserving_spectrum import probe as spectral_probe, spectrum


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
PREVIOUS = spectral_probe.BASE / 'verified.json'
FIT = BASE.parent / 'v403_wrist_foreground_protection/verified.json'
MASK_BANK = FIT.parent / 'GPU_7243269/readout.npz'
DINO = BASE.parent / 'assets/facebook/dinov2-with-registers-base'
ARMS = ('native', 'exterior', 'dual', 'semantic', 'geometry_equal_count', 'matched_clean')
STEPS = (64, 192)
read = replay.read


def protect(raw, corrected, semantic_mask, geometry_scores):
    proposed = np.any(raw != corrected, axis=-1)
    protected = proposed & semantic_mask
    indexes = np.flatnonzero(proposed.ravel())
    count = int(protected.sum())
    # Match the number of actual nonzero edits removed, regardless of 14x14 raster widths.
    allocation = indexes[np.argsort(-geometry_scores.ravel()[indexes], kind='stable')[:count]]
    control = np.zeros(proposed.shape, dtype=bool)
    control.ravel()[allocation] = True
    outputs = []
    for mask in (protected, control):
        candidate = np.where(mask[..., None], raw, corrected)
        assert int(np.any(candidate != raw, axis=-1).sum()) == len(indexes) - count
        outputs.append(raw if count == len(indexes) else candidate)
    return outputs, dict(proposed=int(len(indexes)), protected=count, mask_pixels=int(semantic_mask.sum()),
                         overlap=int((protected & control).sum()))


def fixture():
    raw = np.zeros((4, 4, 3), dtype=np.uint8)
    edited = raw.copy()
    edited[:2, :3] = 8
    mask = np.zeros((4, 4), dtype=bool)
    mask[0,:] = True
    geo = np.arange(16).reshape(4,4)
    (sem, control), record = protect(raw, edited, mask, geo)
    assert record == dict(proposed=6, protected=3, mask_pixels=4, overlap=0)
    np.testing.assert_array_equal(sem[0], raw[0])
    np.testing.assert_array_equal(control[1], raw[1])
    outputs, _ = protect(raw, raw, mask, geo)
    assert outputs[0] is raw and outputs[1] is raw


def freeze():
    fixture()
    base = spectral_probe.checked()
    old = read(PREVIOUS)
    assert old['plan'] == base['identity_sha256'] and len(old['rows']) == 48 and old['direct_scored_rollouts'] == 0
    training = read(FIT)
    assert training['train_only'] and training['plus_samples'] == training['policy_updates'] == 0
    assert training['full_input_split'] and sha(training['source']) == training['source_sha256']
    source = read(training['source'])
    assert source['model_receipt_sha256'] == sha(MASK_BANK)
    files = (Path(__file__), *sorted(BASE.glob('*.sbatch')), PREVIOUS, spectral_probe.PLAN, Path(spectrum.__file__),
             spectrum.FIT, FIT, Path(training['source']), MASK_BANK, DINO/'model.safetensors', DINO/'config.json',
             FIT.parent/'fit.py', BASE.parent/'v402_wrist_surface_consensus/verify.py',
             replay.PLAN, paired.REFERENCE, Path(paired.__file__), *map(Path, old['sources']))
    p = dict(utc=now(), replay=base['replay'], cases=base['cases'], steps=STEPS, arms=ARMS,
             release_checkpoint=replay.checked()['source_checkpoint']['receipt']['sha256'], original_clean_fit=True,
             new_optimizer_updates=0, plus_input_fit=0, direct_rollouts=0, formal_cases=0,
             control='preserve an equal number of actually edited wrist pixels ranked by task and pixel geometry only',
             sources={str(f): sha(f) for f in files})
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('WRIST_PROTECTED_SPECTRUM_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == digest_ for path, digest_ in p['sources'].items())
    return p


class Correction:
    def __init__(self, plan):
        import cv2
        from transformers import Dinov2WithRegistersModel
        from v403_wrist_foreground_protection import fit
        from v402_wrist_surface_consensus import verify as surface

        assert plan['original_clean_fit']
        cv2.setNumThreads(1)
        self.control = spectrum.Operator()
        self.fit = fit
        self.points = surface.GRID_IDS
        self.encoder = Dinov2WithRegistersModel.from_pretrained(str(DINO), local_files_only=True).eval().requires_grad_(False).cuda()
        with np.load(MASK_BANK, allow_pickle=False) as bank:
            self.geometry = bank['geometry']
            self.semantic = bank['geometry_and_dino']
            self.threshold = float(bank['thresholds'][1])
        self.tasks = {spectrum.periodic.label(e['instruction']): e['task_index'] for e in
                      fit.read(fit.depth.geometry.CLEAN)['episodes'] if e['split'] == 'train'}

    def variants(self, current):
        image, _ = self.control.corrected(current.instruction, 'image', current.image)
        wrist, _ = self.control.corrected(current.instruction, 'wrist_image', current.wrist_image)
        result = {'native': current}

        def observation(right):
            return current if image is current.image and right is current.wrist_image else type(current)(
                image, right, current.proprio, current.instruction)

        result['exterior'], result['dual'] = observation(current.wrist_image), observation(wrist)
        if wrist is current.wrist_image:
            result['semantic'] = result['geometry_equal_count'] = result['dual']
            return result, dict(proposed=0, protected=0, mask_pixels=None, overlap=0)
        code = self.tasks[spectrum.periodic.label(current.instruction)]
        positional = self.fit.spatial(code)
        features = self.fit.model_features(self.encoder, [current.wrist_image])[0]
        semantic = self.fit.pixels_protected(np.column_stack((positional, features)) @ self.semantic, self.threshold)[self.points]
        (left, right), counts = protect(current.wrist_image, wrist, semantic, (positional @ self.geometry)[self.points])
        result['semantic'], result['geometry_equal_count'] = observation(left), observation(right)
        return result, counts


def previous_actions():
    check = read(PREVIOUS)
    return {(r['case'], r['step']): r for f in check['sources'] for r in read(f)['rows']}


def measure(runtime, env_class, record, archived, initial, correction, historical, prior):
    start = read(record['case']['canonical_start_reference'])
    instr = start['instruction']
    case = record['case']['case_id']
    rows = []
    with ExitStack() as stack:
        def init(bddl):
            env = env_class(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            stack.callback(env.close)
            return env, replay.initialize(env, initial)

        plus, raw = init(record['plus_bddl'])
        clean, target = init(record['clean_bddl'])
        ah = replay.array_hash
        first = replay.observe(raw, instr)
        origin = replay.physics(plus)
        assert start == dict(image_sha256=ah(first.image), wrist_sha256=ah(first.wrist_image),
                             proprio_sha256=ah(first.proprio), instruction=instr, post_warmup_simulator_state_sha256=ah(origin))
        np.testing.assert_array_equal(origin, np.load(record['initial'], allow_pickle=False))
        replay.same_physics(plus, clean)
        for step, commands in enumerate(archived[:max(STEPS)], 1):
            raw, target, done, success = replay.step_pair(plus, clean, commands)
            assert not done and not success
            if step not in STEPS:
                continue
            current, twin = (replay.observe(x, instr) for x in (raw, target))
            np.testing.assert_array_equal(current.proprio, twin.proprio)
            receipt = historical[case, step]
            rgb = {v: [ah(getattr(obs, v)) for obs in (current, twin)] for v in spectrum.CAMERAS}
            assert rgb == receipt['raw_and_reference_rgb'] and ah(replay.physics(plus)) == receipt['branch_physics_sha256']
            seed = replay.BASE_SEED + step // replay.BLOCK
            forms, counts = correction.variants(current)
            forms['matched_clean'] = twin
            results = {arm: replay.predict(runtime, forms[arm], seed) for arm in ARMS}
            old = prior[case, step]
            for name in ('native', 'exterior', 'dual', 'matched_clean'):
                np.testing.assert_array_equal(results[name], np.asarray(old['actions'][name]), err_msg=f'{case}:{step}:{name}')
            rows.append(dict(case=case, step=step, seed=seed, physics=receipt['branch_physics_sha256'], mask=counts,
                             actions={arm: a.tolist() for arm, a in results.items()}))
    return rows


def run(shard):
    p = checked()
    prior = previous_actions()
    assert len(prior) == 48

    def measured(*args):
        return measure(*args, prior=prior)

    with patch.multiple(paired, BASE=BASE, checked=lambda: p, Correction=Correction, measure=measured):
        paired.run(shard)


def audit(jobs):
    p = checked()
    assert len(jobs) == len(set(jobs)) == 4
    prior = previous_actions()
    rows, sources = [], {}
    for shard, job in enumerate(jobs):
        state = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode'], text=True).strip()
        assert state == f'{job}|COMPLETED|0:0'
        path = BASE / f'GPU_{job}/completed.json'
        data = read(path)
        assert data['shard'] == shard and data['plan'] == p['identity_sha256']
        assert data['optimizer_updates'] == data['scored_rollouts'] == 0 and data['checkpoint'] == p['release_checkpoint']
        assert [(r['case'], r['step']) for r in data['rows']] == [(k, s) for k in p['cases'][str(shard)] for s in STEPS]
        sources[str(path)] = sha(path)
        for r in data['rows']:
            case, step = r['case'], r['step']
            old = prior[case, step]
            value = {k: np.asarray(a) for k, a in r['actions'].items()}
            assert r['seed'] == old['seed'] and r['physics'] == old['physics'] and set(r['actions']) == set(ARMS)
            for name in ('native', 'exterior', 'dual', 'matched_clean'):
                np.testing.assert_array_equal(value[name], np.asarray(old['actions'][name]))
            mask = r['mask']
            assert mask['proposed'] == old['edits']['dual'][1] and 0 <= mask['overlap'] <= mask['protected'] <= mask['proposed']
            for name in ('semantic', 'geometry_equal_count'):
                if mask['protected'] == 0:
                    np.testing.assert_array_equal(value[name], value['dual'])
                if mask['protected'] == mask['proposed']:
                    np.testing.assert_array_equal(value[name], value['exterior'])
            rows.append(dict(case=case, step=step, mask=mask,
                             errors={k: spectral_probe.errors(v, value['matched_clean']) for k,v in value.items() if k != 'matched_clean'}))
    assert len(rows) == 48
    summary = {}
    for step in STEPS:
        group = [r for r in rows if r['step'] == step]
        table = {key: np.mean([r['errors'][key] for r in group], axis=0).tolist() for key in ARMS[:-1]}
        summary[step] = dict(means=table, cases=len(group),
                             protected_cases=sum(bool(r['mask']['protected']) for r in group),
                             semantic_beats_geometry_xyz=sum(r['errors']['semantic'][0] < r['errors']['geometry_equal_count'][0] for r in group),
                             semantic_beats_dual_xyz=sum(r['errors']['semantic'][0] < r['errors']['dual'][0] for r in group))
    assert not (BASE / 'verified.json').exists()
    write(BASE / 'verified.json', dict(plan=p['identity_sha256'], rows=rows, summary=summary, source_sha256=sources,
                                      optimizer_updates=0, direct_rollouts=0))
    print('WRIST_PROTECTED_SPECTRUM_VERIFIED', summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest='stage', required=True)
    phases.add_parser('freeze')
    phases.add_parser('run').add_argument('shard', type=int)
    phases.add_parser('audit').add_argument('jobs', nargs=4)
    args = vars(cli.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
