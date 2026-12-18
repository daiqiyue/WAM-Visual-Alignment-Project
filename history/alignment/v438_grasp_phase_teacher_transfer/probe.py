"""Check whether frozen teacher descriptions preserve grasp phase under texture shifts."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v325_temporal_background_causality import slots
from v332_spatial_teacher_transfer import probe as spatial


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
REFERENCE = slots.BASE / 'verified.json'
LEADS = (32, 16)
read = spatial.read


def measures(clean_far, clean_near, plus_far, plus_near):
    def rms(a, b):
        return np.sqrt(np.mean((a - b) ** 2, axis=-1))

    cf, cn, pf, pn = (np.asarray(x, dtype=np.float64) for x in (clean_far, clean_near, plus_far, plus_near))
    assert cf.shape == cn.shape == pf.shape == pn.shape and cf.shape[0] == 2
    clean = cn - cf
    plus = pn - pf
    norm = np.linalg.norm(clean, axis=-1) * np.linalg.norm(plus, axis=-1)
    agreement = np.divide((clean * plus).sum(axis=-1), norm, out=np.full(2, np.nan), where=norm > 1e-12)
    original_scale = rms(cf, cn)
    return dict(
        same_far=rms(cf, pf).tolist(),
        same_near=rms(cn, pn).tolist(),
        clean_phase_change=original_scale.tolist(),
        plus_phase_change=rms(pf, pn).tolist(),
        near_margin=(rms(cf, pn) - rms(cn, pn)).tolist(),
        far_margin=(rms(cn, pf) - rms(cf, pf)).tolist(),
        direction=[float(a) if np.isfinite(a) else None for a in agreement],
    )


def fixture():
    far = np.zeros((2, 4))
    near = np.ones((2, 4))
    additive = np.full((2, 4), 5.0)
    z = measures(far, near, far + additive, near + additive)
    assert z['near_margin'] == [1.0, 1.0] and z['far_margin'] == [-1.0, -1.0]
    assert z['direction'] == [1.0, 1.0] and z['same_near'] == [5.0, 5.0]
    assert measures(far, near, near, far)['direction'] == [-1.0, -1.0]
    assert measures(far, far, near, near)['direction'] == [None, None]


def freeze():
    fixture()
    source, reference, teachers = slots.checked(), read(REFERENCE), spatial.checked()
    assert reference['plan'] == source['identity_sha256'] and reference['measured_pairs'] == 80
    assert set(source['leads']) == set(LEADS) and len(source['pairs']) == 40
    assert all(sha(p) == h for p, h in reference['sources'].items())
    paths = (Path(__file__), Path(slots.__file__), Path(spatial.__file__), Path(slots.replay.__file__),
             slots.PLAN, REFERENCE, spatial.PLAN, ROOT / 'CPU.sbatch', ROOT / 'GPU.sbatch',
             *[model / name for model in (spatial.DINO, spatial.DINO3) for name in ('config.json', 'model.safetensors')])
    p = dict(source=source['identity_sha256'], teacher_source=teachers['identity_sha256'],
             parts=source['parts'], pairs=source['pairs'], leads=LEADS, views=('external', 'wrist'),
             modes=spatial.MODES, models=spatial.TEACHERS, post_training_updates=0,
             scoring_rollouts=0, registered_holdout_accessed=False, plus_fitting_inputs=0,
             fit=False, sources={str(file): sha(file) for file in paths})
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('GRASP_PHASE_TEACHER_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == h for path, h in p['sources'].items())
    return p


def render(part, suite, path):
    with patch.object(slots, 'BASE', ROOT):
        slots.render(part, suite, path)


def measure(part, tmp, out, p, original, starts, archive):
    from wrappers.models import CurrentObservation

    refs = read(slots.parent.OLD_ACTIONS)['rows']
    rows = {}
    for name in spatial.TEACHERS:
        encoder = spatial.model_loader(name)
        cache = {}
        measured = {}
        for case in p['parts'][part]:
            anchor = p['pairs'][case]
            ins = starts['cases'][case]['actual']['instruction']
            assert ins == starts['cases'][anchor]['actual']['instruction']
            paths = (Path(tmp) / f'{anchor}.npz', Path(tmp) / f'{case}.npz')
            with np.load(paths[0], allow_pickle=False) as clean, np.load(paths[1], allow_pickle=False) as plus:
                input_features = {}
                for lead in LEADS:
                    ref = refs[f'{case}:{lead}']
                    slots.regional.check_pair((clean, plus), out, anchor, case, lead, ref, original, archive)
                    for key, packet in ((anchor, clean), (case, plus)):
                        if (key, lead) not in cache:
                            obs = CurrentObservation(*(packet[f'{lead}_{k}'] for k in ('image', 'wrist', 'pose')), ins)
                            cache[key, lead] = encoder(obs)
                    input_features[lead] = (cache[anchor, lead], cache[case, lead])
                (cf, pf), (cn, pn) = (input_features[lead] for lead in LEADS)
                measured[case] = dict(task=refs[f'{case}:16']['task'],
                                      modes={mode: measures(cf[mode], cn[mode], pf[mode], pn[mode]) for mode in spatial.MODES})
        rows[name] = measured
        del encoder
        print('GRASP_PHASE_TEACHER_MEASURED', part, name, len(measured), flush=True)
    return rows


def run(part):
    import torch

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    assert 'H100' in torch.cuda.get_device_name().upper()
    p, original = checked(), slots.checked()
    assert p['source'] == original['identity_sha256']
    _, _, starts, archive = slots.replay.inputs(original['snapshot'])
    out = ROOT / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(dir='/tmp', prefix='grasp_phase_teacher_') as work:
        for suite in ('clean', 'plus'):
            subprocess.run([sys.executable, '-B', '-u', '-m', 'v438_grasp_phase_teacher_transfer.probe',
                            'render', part, suite, work], check=True)
        receipts = {str(f): sha(f) for suite in ('clean', 'plus') for f in (out / suite).glob('*.json')
                    if f.stem in original['archive_render']}
        assert len(receipts) == 30
        assert all(original['sources'][original['archive_render'][Path(path).stem]] == value
                   for path, value in receipts.items())
        rows = measure(part, work, out, p, original, starts, archive)
    write(out / 'completed.json', dict(plan=p['identity_sha256'], part=part, rows=rows, render_receipts=receipts,
                                       updates=0, scored_rollouts=0, plus_fitting_inputs=0,
                                       temporary_observations_removed=not Path(work).exists()))


def aggregate(cases):
    def score(records, view):
        phase = np.asarray([r['clean_phase_change'][view] for r in records])
        appearance = np.asarray([.5 * (r['same_far'][view] + r['same_near'][view]) for r in records])
        # A pair without an observable phase change cannot qualify as a match.
        valid = phase > 1e-10
        opposite = [(r['near_margin'][view] > 0 and r['far_margin'][view] > 0) for r in records]
        align = [r['direction'][view] for r in records if r['direction'][view] is not None]
        return dict(cases=len(records), both_correct=sum(opposite), nonzero_phase=int(valid.sum()),
                    median_appearance_to_phase=float(np.median(appearance[valid] / phase[valid])) if valid.any() else None,
                    median_temporal_direction=float(np.median(align)) if align else None)

    return {name: {mode: {view: score([r['modes'][mode] for r in data.values()], i)
                           for i, view in enumerate(('external', 'wrist'))}
                    for mode in spatial.MODES} for name, data in cases.items()}


def audit(job0, job1):
    p = checked()
    sources, scores = {}, defaultdict(dict)
    for part, job in enumerate((job0, job1)):
        slurm_done(job)
        path = ROOT / f'GPU_{job}/completed.json'
        receipt = read(path)
        assert receipt['plan'] == p['identity_sha256'] and int(receipt['part']) == part
        assert receipt['updates'] == receipt['scored_rollouts'] == receipt['plus_fitting_inputs'] == 0
        assert receipt['temporary_observations_removed'] and len(receipt['render_receipts']) == 30
        sources[str(path)] = sha(path)
        for name, rows in receipt['rows'].items():
            assert set(rows) == set(p['parts'][str(part)]) and not scores[name].keys() & rows.keys()
            scores[name].update(rows)
    assert scores.keys() == set(spatial.TEACHERS) and all(len(r) == 40 for r in scores.values())
    report = aggregate(scores)
    output = ROOT / 'verified.json'
    assert not output.exists()
    write(output, dict(plan=p['identity_sha256'], sources=sources, scores=report, rows=scores,
                       case_count=40, phase_pair=LEADS, zero_updates=True, zero_new_scored_trials=True))
    print('GRASP_PHASE_TEACHER_VERIFIED', report, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    options = parser.add_subparsers(dest='stage', required=True)
    options.add_parser('freeze')
    r = options.add_parser('render')
    r.add_argument('part', choices=('0', '1'))
    r.add_argument('suite', choices=('clean', 'plus'))
    r.add_argument('path')
    options.add_parser('run').add_argument('part', choices=('0', '1'))
    a = options.add_parser('audit')
    a.add_argument('job0')
    a.add_argument('job1')
    args = vars(parser.parse_args())
    {'freeze': freeze, 'render': render, 'run': run, 'audit': audit}[args.pop('stage')](**args)
