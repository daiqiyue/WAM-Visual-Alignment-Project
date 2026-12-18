"""Validate clean-support residual clipping on the fixed native Cosmos action interface."""

from argparse import ArgumentParser
from functools import lru_cache
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, sha, write
from v449_state_matched_visual_retrieval import qualify as baseline
from . import geometry


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
SOURCE = baseline.ROOT/'GPU_7250129/completed.json'
ARMS = ('native', 'envelope', 'equal_norm_center')
read = baseline.read


def freeze():
    geometry.fixture()
    original, verified = read(baseline.PLAN), read(baseline.ROOT/'verified.json')
    assert original['identity_sha256'] == verified['plan'] and verified['source'] == sha(SOURCE)
    assert verified['new_rollouts'] == verified['updated'] == 0
    paths = (Path(__file__), Path(geometry.__file__), ROOT/'GPU.sbatch', ROOT/'CPU.sbatch', baseline.PLAN,
             Path(baseline.__file__), baseline.ROOT/'verified.json', SOURCE)
    p = dict(sources={str(path): sha(path) for path in paths}, prior=original['identity_sha256'],
             hold=original['hold'], index=original['index'], checkpoint=original['checkpoint'],
             seed=original['seed'], arms=ARMS, mix_cap=geometry.ALPHA,
             procedure='Preserve the local affine support; subtract 25 percent of residual outside the maximum clean leave-one-reference-out radius.',
             comparison='Shrink toward the reference center under the same patch activation and nominal correction RMS.',
             same_training_references='Retrieval candidates recomputed from observed proprio and locked train index; byte-exact match with v449 selections required.',
             new_updates=0, new_rollouts=0, plus_fit_inputs=0, formal_holdout_accessed=False)
    p['identity_sha256'] = digest(p)
    assert not PLAN.exists()
    write(PLAN, p)
    print('CLEAN_MEMORY_ENVELOPE_LOCKED', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == h for path, h in p['sources'].items())
    return p


def run():
    import torch
    from v6.data import Windows
    from v259_gallery_attention import probe as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert 'H100' in torch.cuda.get_device_name().upper()
    p, old = checked(), baseline.checked()
    assert old['identity_sha256'] == p['prior']
    rt_out = ROOT/f"GPU_{os.environ['SLURM_JOB_ID']}"
    rt_out.mkdir()
    spec = native.checked()
    model = spec['source_checkpoint']
    rt = baseline.prior.slots.regional.restored(rt_out, p, model, spec)
    fingerprint = FrozenCheckpointFingerprint()
    assert fingerprint(rt.model) == model['fingerprint']
    rt.model.requires_grad_(False)
    slots = baseline.prior.slots
    indices = np.concatenate((slots.INDICES['current_external'], slots.INDICES['current_wrist']))
    assert np.array_equal(np.sort(indices), np.arange(392))
    positions = torch.as_tensor(indices, device='cuda')
    train, held = Windows('train'), Windows('validation')
    seed = p['seed']

    @lru_cache(maxsize=24)
    def memory(episode, frame, task):
        reference, _ = baseline.images(train, dict(episode=episode, frame=frame, task=task, split='train'))
        train.episode.cache_clear()
        return torch.stack([r[0, positions] for r in slots.regional.memory(rt, reference, seed)])

    expected = {r['episode']: r for r in read(SOURCE)['rows']}
    rows = []
    with torch.no_grad():
        for task in range(10):
            examples = [r for r in p['index'] if r['task'] == task]
            scale = np.asarray(old['scales'][str(task)])
            for r in (r for r in p['hold'] if r['task'] == task):
                current, y = baseline.images(held, r)
                held.episode.cache_clear()
                q = baseline.support.descriptor(current.proprio)
                elig, _ = baseline.support.nearest(q, examples, scale, old['neighbors'])
                chosen = [{k:v for k,v in examples[i].items() if k != 'state'} for i in elig]
                target = expected[r['episode']]
                assert target['frame'] == r['frame'] and target['references'] == chosen and target['demonstrated'] == y.tolist()
                actual = slots.regional.memory(rt, current, seed)
                action = slots.regional.action(rt, current, seed, actual).tolist()
                assert action == target['blocks']['native']
                ref = torch.stack([memory(a['episode'], a['frame'], task) for a in chosen], dim=1)
                corrected, controls, activated = [], [], []
                for layer, support in zip(actual, ref, strict=True):
                    a, b, mask = geometry.edit(layer, support, positions)
                    corrected.append(a)
                    controls.append(b)
                    activated.append(int(mask.sum()))
                blocks = dict(native=action, envelope=slots.regional.action(rt, current, seed, corrected).tolist(),
                              equal_norm_center=slots.regional.action(rt, current, seed, controls).tolist())
                rows.append(dict(**r, demonstrated=y.tolist(), references=chosen, blocks=blocks, active_tokens=activated))
            print('CLEAN_MEMORY_ENVELOPE_TASK', task, len(rows), flush=True)
    assert len(rows) == 71 and fingerprint(rt.model) == model['fingerprint']
    write(rt_out/'completed.json', dict(plan=p['identity_sha256'], rows=rows, updates=0, plus_inputs=0, new_rollouts=0))


def audit(job):
    with patch.multiple(baseline, ROOT=ROOT, checked=checked, ARMS=ARMS):
        baseline.audit(job)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage', required=True)
    sub.add_parser('freeze')
    sub.add_parser('run')
    sub.add_parser('audit').add_argument('job')
    args = vars(cli.parse_args())
    {'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
