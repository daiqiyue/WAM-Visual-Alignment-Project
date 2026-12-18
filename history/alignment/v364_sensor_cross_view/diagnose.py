"""Isolate external-camera corruption while holding the wrist input byte-identical."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from statistics import mean, median

import numpy as np

from v166_clean_object_motion_readout.probe import slurm_done
from v259_gallery_attention import probe as source
from v273_wrist_region_action_causality import diagnose as native
from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
from v325_temporal_background_causality.slots import INDICES, fixture
from v33.common import allocation, digest, now, sha, write
from v363_shared_noise_flow import sensor_input_audit as sensory


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
SLOTS = ('current_external', 'current_wrist', 'future_external', 'future_wrist')
SWAPS = ('external_both', 'wrist_both')


def freeze():
    fixture()
    assert not PLAN.exists()
    archive = sensory.ALIGN / 'v184_query_free_wrist_policy/development/summary.json'
    pairs = sensory.BASE / 'sensor_cross_variant_and_commands_20261122.json'
    inspected = sensory.read(pairs)
    assert inspected['two_noise_variants_in_plus_wrist_equal'] == 20
    assert inspected['two_noise_variants_in_plus_external_equal'] == 0
    original = {r['case_id']: r for r in sensory.read(archive)['rows'] if r['arm'] == 'query_free_wrist_alignment'}
    spec = source.checked()
    checkpoint = spec['source_checkpoint']['receipt']['sha256']
    items = []
    for pair in inspected['paired_plus_rows']:
        keys = [pair['case1'], pair['case2']]
        records = [original[k] for k in keys]
        assert keys == sorted(keys) and all(x['checkpoint_sha256'] == checkpoint for x in records)
        assert all(records[0][k] == records[1][k] for k in ('task_index', 'policy_seed', 'init_state_id', 'protocol_sha256'))
        obs = [sensory.observation(r) for r in records]
        assert all(np.array_equal(obs[0][k], obs[1][k]) for k in ('wrist', 'proprio', 'state'))
        assert obs[0]['instruction'] == obs[1]['instruction'] and not np.array_equal(obs[0]['external'], obs[1]['external'])
        for r in records:
            assert sha(Path(r['metadata']).with_name('actions.npy')) == r['executed_action_array_sha256']
        items.append(dict(cases=keys, records=records, observations={k: h for o in obs for k, h in o['hashes'].items()}))
    assert len(items) == 20 and len({k for x in items for k in x['cases']}) == 40
    paths = [Path(__file__), BASE / 'GPU.sbatch', archive, pairs, source.PLAN, Path(native.__file__),
             Path(sensory.__file__), sensory.ALIGN / 'v325_temporal_background_causality/slots.py']
    p = dict(utc=now(), checkpoint=checkpoint, items=items, slots=list(SLOTS), order='fixed case ID in both directions',
             original_training_clean_only=True, diagnostic_exposed_inputs_only=True, optimizer_updates=0,
             simulator_rollouts=0, measure='model action-facing memory, and swaps before the action head',
             sources={str(f): sha(f) for f in paths})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('Frozen 20 exact-wrist observation pairs and 40 archived action blocks', flush=True)


def checked():
    p = sensory.read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['diagnostic_exposed_inputs_only'] and p['optimizer_updates'] == p['simulator_rollouts'] == 0
    assert p['slots'] == list(SLOTS) and all(sha(f) == h for f, h in p['sources'].items())
    return p


def action_error(x, reference):
    assert x.shape == reference.shape == (8, 7)
    delta = x[:4].astype(np.float64) - reference[:4].astype(np.float64)
    return dict(translation_rms=float(np.sqrt(np.mean(delta[:, :3] ** 2))),
                rotation_rms=float(np.sqrt(np.mean(delta[:, 3:6] ** 2))),
                grip_different_steps=int(np.count_nonzero(delta[:, 6])))


def run():
    import torch
    from wrappers.models import CurrentObservation

    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, spec = checked(), source.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime = native.restored(out, p, spec['source_checkpoint'], spec)
    fingerprint = FrozenCheckpointFingerprint()
    model_state = fingerprint(runtime.model)
    assert model_state == spec['source_checkpoint']['fingerprint'] and len(fingerprint.parameters) == 336
    runtime.model.eval().requires_grad_(False)
    indices = {name: torch.as_tensor(INDICES[name].copy(), device='cuda') for name in SLOTS}
    pairs = []
    with torch.no_grad():
        for group in p['items']:
            a, b = group['records']
            seed = a['policy_seed']
            observations, memories, commands = [], [], []
            cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            for recorded in (a, b):
                o = sensory.observation(recorded)
                assert all(group['observations'][k] == h for k, h in o['hashes'].items())
                c = CurrentObservation(*(o[k] for k in ('external', 'wrist', 'proprio', 'instruction')))
                m = native.memory(runtime, c, seed)
                planned = native.action(runtime, c, seed, m)
                path = Path(recorded['metadata']).with_name('actions.npy')
                assert sha(path) == recorded['executed_action_array_sha256']
                saved = np.load(path, allow_pickle=False)[:8].copy()
                saved[:, 6] = saved[:, 6] < 0
                if not np.array_equal(planned, saved):
                    write(out / 'mismatched_archive_action.json', dict(case=recorded['case_id'], plan=p['identity_sha256'],
                          planned=planned.tolist(), recorded=saved.tolist()))
                    raise AssertionError(f"Archived action did not reproduce on {recorded['case_id']}")
                observations.append(c)
                memories.append(m)
                commands.append(planned)
            assert np.array_equal(observations[0].wrist_image, observations[1].wrist_image)
            detail = {}
            for name, idx in indices.items():
                values = []
                for layer, (x, y) in enumerate(zip(*memories, strict=True)):
                    u, v = (z.index_select(1, idx).float() for z in (x, y))
                    scale = ((u.square().mean() + v.square().mean()) / 2).sqrt()
                    values.append(dict(reader=layer, normalized_rms=float((u-v).square().mean().sqrt() / scale),
                                       exact=bool(torch.equal(u, v))))
                detail[name] = values
            counterfactuals = []
            for first, second in ((0, 1), (1, 0)):
                intact = action_error(commands[first], commands[second])
                deviations = {'unchanged': intact}
                for path in SWAPS:
                    edited = native.swap(memories[second], memories[first], INDICES[path])
                    changed = native.action(runtime, observations[first], seed, edited)
                    deviations[path] = action_error(changed, commands[second])
                counterfactuals.append(dict(from_case=group['cases'][first], reference_case=group['cases'][second],
                                            compared=deviations))
            assert torch.equal(torch.get_rng_state(), cpu_rng) and torch.equal(torch.cuda.get_rng_state(), cuda_rng)
            pairs.append(dict(cases=group['cases'], task=a['task_index'], bitwise_archived_action_replay=2,
                              by_reader=detail, both_directions=counterfactuals))
            print('SENSOR_PAIR', group['cases'], flush=True)
    assert fingerprint(runtime.model) == model_state and fingerprint.calls == 2
    write(out / 'completed.json', dict(job=os.environ['SLURM_JOB_ID'], node=node, plan=p['identity_sha256'],
          rows=pairs, model_state_unchanged=True, optimizer_updates=0, new_rollouts=0))


def audit(job):
    slurm_done(job)
    p = checked()
    path = BASE / f'GPU_{job}/completed.json'
    q = sensory.read(path)
    assert q['plan'] == p['identity_sha256'] and q['model_state_unchanged']
    assert q['new_rollouts'] == q['optimizer_updates'] == 0
    rows = q['rows']
    assert [x['cases'] for x in rows] == [x['cases'] for x in p['items']]
    assert len(rows) == 20 and sum(row['bitwise_archived_action_replay'] for row in rows) == 40
    changes, action = defaultdict(list), defaultdict(list)
    for row in rows:
        for key, values in row['by_reader'].items():
            assert [item['reader'] for item in values] == list(range(8))
            changes[key].append(mean(x['normalized_rms'] for x in values))
        for direction in row['both_directions']:
            for key, values in direction['compared'].items():
                action[key].append(values['translation_rms'])
    result = dict(source=str(path), sha256=sha(path), plan=p['identity_sha256'], job=job,
                  normalized_memory_rms_median={k: median(v) for k, v in changes.items()},
                  translation_rms_to_other_noise_variant_median={k: median(v) for k, v in action.items()},
                  exact_wrist_observation_pairs=20, exact_archived_action_blocks=40, new_rollouts=0)
    target = BASE / 'verified.json'
    assert not target.exists()
    write(target, result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run', 'audit'))
    parser.add_argument('job', nargs='?')
    args = parser.parse_args()
    if args.stage == 'audit':
        audit(args.job)
    else:
        {'freeze': freeze, 'run': run}[args.stage]()
