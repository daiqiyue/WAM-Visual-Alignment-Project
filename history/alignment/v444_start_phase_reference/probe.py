"""Compare first-frame and later-frame reference banks with the same first-frame calibration."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v442_clean_familiarity_transfer import probe as reference


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
MODES = ('later_bank', 'first_frame_bank')
read = reference.read


def freeze():
    src = read(reference.PLAN)
    measured = read(reference.ROOT / 'verified.json')
    assert src['identity_sha256'] == measured['plan']
    assert measured['audit']['Clean']['flagged'] == measured['audit']['Clean']['rows'] == 20
    files = [Path(__file__), ROOT / 'JOB.sbatch', ROOT / 'AUDIT.sbatch', reference.PLAN, Path(reference.__file__), reference.ROOT / 'verified.json']
    p = dict(sources={str(f): sha(f) for f in files}, reference_plan=src['identity_sha256'], modes=MODES,
             calibration='For both banks use frame zero of the same ten original clean calibration episodes. Use the lower empirical tenth percentile with strict less comparison.',
             bank='Each arm uses the same 60 distinct original clean training episodes and six per task. Vary only the reference frame: use fixed later frames or the very first stored frame.',
             validation='First stored frame of each of the same 51 isolated validation episodes, then same 140 saved simulation starts.',
             boundary='First stored frame can still differ from the reset observation in pose and scene. No assumption of identical physical state.',
             no_plus_fit=True, no_training=True, new_rollouts=0, formal_holdout_accessed=False)
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('START_PHASE_REFERENCE_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


def run():
    import torch
    from v6.data import Windows
    from wrappers.models import CurrentObservation

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    assert 'H100' in torch.cuda.get_device_name().upper()
    p, src = checked(), reference.checked()
    assert p['reference_plan'] == src['identity_sha256']
    encode = reference.retrieval.encoder(reference.DINO3)
    train, validation = Windows('train'), Windows('validation')
    banks = {m: {} for m in MODES}
    for name in MODES:
        for task in range(10):
            specs = [r if name == 'later_bank' else dict(r, frame=0) for r in src['train'] if r['task'] == task]
            assert len(specs) == 6
            banks[name][task] = torch.stack([encode(reference.prior.observation(train, r)[0]) for r in specs])

    def record(obs, task):
        query = encode(obs)
        return {m: float(reference.retrieval.select(query, bank[task])[1].median()) for m, bank in banks.items()}

    rows = {k: [] for k in ('calibration', 'clean_first_frames', 'starts')}
    held = {r['episode']: r for r in src['cold_clean']}
    for group, specs in (('calibration', src['calibration']), ('clean_first_frames', held.values())):
        for r in specs:
            spec = dict(r, frame=0)
            current, _ = reference.prior.observation(validation, spec)
            rows[group].append(dict(**spec, scores=record(current, r['task'])))
    print('START_PHASE_DEMONSTRATIONS_MEASURED', len(rows['calibration']), len(rows['clean_first_frames']), flush=True)
    for r in src['starts']:
        with np.load(r['observation'], allow_pickle=False) as packet:
            obs = CurrentObservation(packet['image'], packet['wrist_image'], packet['proprio'], str(packet['instruction'].item()))
        rows['starts'].append(dict(**r, scores=record(obs, r['task'])))
    dst = ROOT / f"GPU_{os.environ['SLURM_JOB_ID']}.json"
    assert not dst.exists()
    write(dst, dict(plan=p['identity_sha256'], rows=rows, weights_updated=0, additional_rollouts=0, plus_fit_inputs=0))


def audit(job):
    slurm_done(job)
    p, src = checked(), read(reference.PLAN)
    raw = ROOT / f'GPU_{job}.json'
    d = read(raw)
    assert d['plan'] == p['identity_sha256']
    assert d['weights_updated'] == d['additional_rollouts'] == d['plus_fit_inputs'] == 0
    rows = d['rows']
    bare = lambda items: [{k: v for k, v in r.items() if k != 'scores'} for r in items]
    assert bare(rows['starts']) == src['starts']
    assert bare(rows['calibration']) == [dict(r, frame=0) for r in src['calibration']]
    assert bare(rows['clean_first_frames']) == [dict(r, frame=0) for r in {r['episode']: r for r in src['cold_clean']}.values()]
    groups = dict(clean_demo=rows['clean_first_frames'])
    groups.update({cat: [r for r in rows['starts'] if r['category'] == cat] for cat in reference.CATEGORY_COUNTS})
    out = {}
    for mode in MODES:
        cal = [r['scores'][mode] for r in rows['calibration']]
        cutoff = float(np.quantile(cal, .1, method='lower'))
        results = {}
        for name, cohort in groups.items():
            scored = [dict(r, similarity=r['scores'][mode]) for r in cohort]
            assert all(-1.001 <= r['similarity'] <= 1.001 for r in scored)
            results[name] = reference.summarize(scored, cutoff, 'episode' if name == 'clean_demo' else 'case')
        out[mode] = dict(cutoff=cutoff, group=results)
    dst = ROOT / 'verified.json'
    assert not dst.exists()
    write(dst, dict(plan=p['identity_sha256'], raw_sha256=sha(raw), both_banks_original_clean=True,
                    summary=out, updates=0, scored_rollouts=0))
    for mode, metrics in out.items():
        print(mode, metrics['cutoff'], {g: (k['flagged'], k['rows']) for g, k in metrics['group'].items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest='stage', required=True)
    actions.add_parser('freeze')
    actions.add_parser('run')
    actions.add_parser('audit').add_argument('job')
    arguments = vars(cli.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[arguments.pop('stage')](**arguments)
