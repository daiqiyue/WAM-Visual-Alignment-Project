"""Select a frozen camera-attention setting using only original clean validation."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from v166_clean_object_motion_readout.probe import slurm_done
from v218_proprio_memory_projection.screen import losses
from v259_gallery_attention import probe as gallery
from v273_wrist_region_action_causality import diagnose as native
from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
from v33.common import allocation, digest, now, sha, write
from v363_shared_noise_flow.sensor_input_audit import observation, read
from wrappers.models import CurrentObservation
from .attention import ARM, BLOCKS, FRACTIONS, attenuate, fixture


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
RUN_ARMS = (ARM,)
CLEAN_TOLERANCE = 1.03


def freeze():
    assert not PLAN.exists()
    fixture()
    spec = gallery.checked()
    anchor = BASE.parent / 'v184_query_free_wrist_policy/development/verified_shard0.json'
    record = read(anchor)['rows'][0]
    assert record['case_id'] == 'clean_t00_i07' and record['suite'] == 'clean'
    assert record['checkpoint_sha256'] == spec['source_checkpoint']['receipt']['sha256']
    files = (anchor, Path(__file__), BASE / 'attention.py', BASE / 'development.py', gallery.PLAN,
             Path(native.__file__), *sorted(BASE.glob('*.sbatch')))
    p = dict(utc=now(), checkpoint=record['checkpoint_sha256'], fixture=record,
             validation=spec['validation_indices'], input_hashes=observation(record)['hashes'],
             blocks=BLOCKS, fractions=FRACTIONS, camera_route='external both time keys to current wrist queries',
             optimizer_updates=0, plus_inputs_for_selection=0, clean_tolerance=CLEAN_TOLERANCE,
             required_clean_successes=19, sources={str(f): sha(f) for f in files})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('LOCKED_DIRECTIONAL_VIDEO_ATTENTION', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['optimizer_updates'] == p['plus_inputs_for_selection'] == 0
    assert all(sha(f) == h for f, h in p['sources'].items())
    return p


@torch.no_grad()
def memory(runtime, current, seed, arm, fraction, trace=None):
    assert arm == ARM
    with attenuate(runtime.e.transformer, fraction, trace):
        return native.memory(runtime, current, seed)


def run():
    from v6.data import Windows

    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, spec = checked(), gallery.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime = native.restored(out, plan, spec['source_checkpoint'], spec)
    stamp = FrozenCheckpointFingerprint()
    fingerprint = stamp(runtime.model)
    assert fingerprint == spec['source_checkpoint']['fingerprint']
    runtime.model.eval().requires_grad_(False)
    record = plan['fixture']; fixture_obs = observation(record)
    assert fixture_obs['hashes'] == plan['input_hashes']
    current = CurrentObservation(*(fixture_obs[k] for k in ('external', 'wrist', 'proprio', 'instruction')))
    seed = record['policy_seed']
    path = Path(record['metadata']).with_name('actions.npy')
    assert sha(path) == record['executed_action_array_sha256']
    old = np.load(path, allow_pickle=False)[:8].copy()
    old[:, 6] = old[:, 6] < 0
    intact = native.memory(runtime, current, seed)
    np.testing.assert_array_equal(native.action(runtime, current, seed, intact), old)
    trace = []
    changed = memory(runtime, current, seed, ARM, FRACTIONS[-1], trace)
    assert len(trace) == len(BLOCKS) and all(delta > 0 and finite for delta, finite in trace)
    assert any(not torch.equal(a, b) for a, b in zip(intact, changed, strict=True))
    restored = memory(runtime, current, seed, ARM, 0.)
    assert all(torch.equal(a, b) for a, b in zip(intact, restored, strict=True))
    write(out / 'intervention_check.json', dict(checkpoint=plan['checkpoint'], blocks=BLOCKS,
          selected_rows=196, external_keys=392, selected_attention_output_rms=trace,
          archived_action_exact=True, restored_memory_exact=True))
    rows, data = [], Windows('validation')
    for index in plan['validation']:
        item = data.get(index)
        assert item['split'] == 'validation'
        current, seed = item['current'], 168000 + index
        before = torch.get_rng_state(), torch.cuda.get_rng_state()
        start = monotonic()
        original = native.action(runtime, current, seed, native.memory(runtime, current, seed))
        variants = {}
        for fraction in FRACTIONS:
            action = native.action(runtime, current, seed, memory(runtime, current, seed, ARM, fraction))
            variants[str(fraction)] = dict(loss=losses(runtime, action, item), changed=not np.array_equal(action, original))
        assert all(torch.equal(a, b) for a, b in zip(before, (torch.get_rng_state(), torch.cuda.get_rng_state()), strict=True))
        rows.append(dict(index=index, episode=item['episode_index'], base=losses(runtime, original, item),
                         results=variants, seconds=monotonic() - start))
        if len(rows) % 20 == 0:
            print('DIRECTIONAL_CLEAN', len(rows), flush=True)
    assert stamp(runtime.model) == fingerprint
    write(out/'completed.json', dict(utc=now(), node=node, plan=plan['identity_sha256'], rows=rows,
                                    no_plus_inputs=True, no_model_updates=True))


def audit(job):
    slurm_done(job)
    plan = checked()
    path = BASE / f'GPU_{job}' / 'completed.json'
    raw = read(path)
    assert raw['plan'] == plan['identity_sha256'] and raw['no_plus_inputs'] and raw['no_model_updates']
    intervention = read(path.with_name('intervention_check.json'))
    assert intervention['archived_action_exact'] and intervention['restored_memory_exact']
    assert [r['index'] for r in raw['rows']] == plan['validation'] and len(raw['rows']) == 142
    cohort = defaultdict(list)
    for row in raw['rows']:
        cohort[row['episode']].append([row['base'], *[row['results'][str(f)]['loss'] for f in FRACTIONS]])
    matrix = np.array([np.mean(v, axis=0) for v in cohort.values()])
    assert matrix.shape == (71, len(FRACTIONS) + 1, 2) and np.isfinite(matrix).all()
    scores = matrix.mean(axis=0)
    variants = {}
    for fraction, pair in zip(FRACTIONS, scores[1:], strict=True):
        changed = sum(r['results'][str(fraction)]['changed'] for r in raw['rows'])
        variants[str(fraction)] = dict(mae=pair.tolist(), ratio=(pair / scores[0]).tolist(), changed_windows=changed,
                                       eligible=bool(changed and np.all(pair <= plan['clean_tolerance'] * scores[0])))
    admitted = [f for f in FRACTIONS if variants[str(f)]['eligible']]
    selected = {ARM: max(admitted)} if admitted else {}
    report = dict(utc=now(), job=job, plan=plan['identity_sha256'], clean_windows=142, clean_episodes=71,
                  native_score=scores[0].tolist(), variants=variants, selected=selected, source=str(path),
                  source_sha256=sha(path), no_plus_inputs=True, no_model_updates=True)
    destination = BASE / 'verified.json'
    assert not destination.exists()
    write(destination, report)
    print('DIRECTIONAL_SELECTION', selected, variants, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run', 'audit'))
    cli.add_argument('job', nargs='?')
    args = cli.parse_args()
    if args.stage == 'audit':
        audit(args.job)
    else:
        {'freeze': freeze, 'run': run}[args.stage]()
