"""Evaluate a clean-fitted projection on cross-scene same-image distractors."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path

import numpy as np

from v166_clean_object_motion_readout.probe import slurm_done
from v360_cross_scene_object_identity import probe as gallery

from . import probe


BASE = probe.BASE
PLAN = BASE / 'hard_pairs_plan.json'
ORIGINAL = gallery.BASE / 'GPU_7235581/completed.json'
CONFIG_TAG = 'same image positive versus distractor'


def freeze():
    old = gallery.checked()
    reference = probe.read(ORIGINAL)
    assert reference['plan'] == old['identity_sha256'] and reference['original_clean_only']
    slurm_done('7235581')
    pairs = [row['pair'] for row in reference['samples'] if row['pair']['view'] == 'wrist_image']
    assert pairs == [row for row in old['pairs']['validation'] if row['view'] == 'wrist_image']
    assert len(pairs) == 37 and len({row['query_episode'] for row in pairs}) == 28
    prior = probe.read(BASE / 'verified.json')
    assert prior['train_sites'] == 213 and prior['validation_sites'] == 37 and prior['plus_inputs'] == 0
    paths = (Path(__file__), BASE / 'HARD_PAIRS_GPU.sbatch', BASE / 'plan.json', BASE / 'verified.json',
             gallery.PLAN, gallery.MASKS, ORIGINAL, probe.BANK / 'train.npz')
    probe.save_new(PLAN, dict(utc=datetime.now(timezone.utc).isoformat(), descriptor_replay='native_centered',
                              projection_ranks=probe.RANKS, optimizer_updates=0, plus_inputs=0,
                              comparison=CONFIG_TAG, pairs=pairs, required_pair_margin_abs_error=2e-6,
                              sources={str(path): probe.hash_file(path) for path in paths}))


def checked():
    plan = probe.read(PLAN)
    assert plan['projection_ranks'] == list(probe.RANKS) and plan['optimizer_updates'] == plan['plus_inputs'] == 0
    assert all(probe.hash_file(Path(path)) == h for path, h in plan['sources'].items())
    return plan


def extract():
    import torch
    from v33.common import allocation
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v362_native_scene_invariance.prepare import pooled

    node = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, p = checked(), gallery.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}_hard_pairs"
    out.mkdir()
    runtime = screen.restore(out / 'runtime', screen.checked())
    assert load(p['checkpoint']['receipt'], runtime, probe.read(Path(p['body_plan'])))['step'] == 10000
    state = fingerprint(runtime.model)
    assert state == p['checkpoint']['fingerprint'] and runtime.teacher is None
    runtime.model.eval()
    sites = p['object_sites']
    _, input_vectors, inputs = probe.observations('train', sites)
    _, _, _, (scene, _), (total, _) = probe.fit(input_vectors, inputs)
    bases = {'native': scene[:0]}
    for rank in probe.RANKS:
        bases[f'scene_rank{rank}'] = scene[:rank]
        bases[f'total_rank{rank}'] = total[:rank]
    needed = {row[k] for row in plan['pairs'] for k in ('anchor', 'positive', 'negative')}
    with np.load(gallery.MASKS, allow_pickle=False) as stored:
        coverage = stored['coverage']
    all_frames = defaultdict(list)
    for index, site in enumerate(sites):
        window = site['window']
        if window['split'] == 'validation':
            all_frames[window['episode_index'], window['frame']].append(index)
    data = Windows('validation')
    vectors = {}
    with torch.no_grad():
        for order, ids in enumerate(all_frames.values()):
            selected = [i for i in ids if i in needed]
            if not selected:
                continue
            item = data.at(sites[ids[0]]['window'])
            current = item['current']
            features, meta = runtime.action_conditioning_pass(current, 360000 + order)
            assert not meta['GT_future_in_condition'] and meta['camera_order'] == ['external', 'wrist']
            memory = runtime.memories(features, current)[0]
            for index in selected:
                weights = torch.as_tensor(coverage[index:index+1].astype(np.float32), device='cuda')
                # Use the same pooled kernel as the frozen training bank and score one region at a time.
                vectors[index] = pooled(memory, weights).cpu().numpy()[0]
    assert set(vectors) == needed and fingerprint(runtime.model) == state
    old = [row for row in probe.read(ORIGINAL)['samples'] if row['pair']['view'] == 'wrist_image']
    scores = []
    for pair, history in zip(plan['pairs'], old, strict=True):
        assert pair == history['pair']
        a, b, c = [sites[pair[k]] for k in ('anchor', 'positive', 'negative')]
        assert b['window'] == c['window'] and a['scene'] != b['scene'] and a['kind'] == b['kind'] != c['kind']
        triple = np.stack([vectors[pair[k]] for k in ('anchor', 'positive', 'negative')])
        measurements = {}
        for name, basis in bases.items():
            x = probe.remove(triple, basis)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            measurements[name] = float(x[0] @ (x[1] - x[2]))
        delta = abs(measurements['native'] - history['margins'][1])
        assert delta <= plan['required_pair_margin_abs_error'], (pair, delta)
        scores.append(dict(pair=pair, margins=measurements, original_native_difference=delta))
    probe.save_new(out / 'completed.json', dict(plan_sha256=probe.hash_file(PLAN), node=node['NodeList'],
                                                scores=scores, raw_sites=len(vectors), weight_updates=0,
                                                new_rollouts=0))


def audit(job):
    slurm_done(job)
    p = checked()
    raw = BASE / f'GPU_{job}_hard_pairs/completed.json'
    d = probe.read(raw)
    assert d['plan_sha256'] == probe.hash_file(PLAN) and d['weight_updates'] == d['new_rollouts'] == 0
    assert [r['pair'] for r in d['scores']] == p['pairs']
    keys = list(d['scores'][0]['margins'])
    episodes = [r['pair']['query_episode'] for r in d['scores']]
    grouped = probe.group_means([np.array([r['margins'][k] for k in keys]) for r in d['scores']], episodes)
    outcomes = probe.group_means([np.array([(r['margins'][k] > 0)+.5*(r['margins'][k] == 0) for k in keys])
                                  for r in d['scores']], episodes)
    margins, counts = np.stack(list(grouped.values())), np.stack(list(outcomes.values()))
    assert margins.shape == counts.shape == (28, 5) and np.isfinite(margins).all()
    draws = np.random.default_rng(366).integers(len(margins), size=(10000, len(margins)))
    scores = {}
    for i, key in enumerate(keys):
        deltas = margins[:, i] - margins[:, 0]
        scores[key] = dict(accuracy=float(counts[:, i].mean()), margin=float(margins[:, i].mean()),
                           margin_difference_95=np.quantile(deltas[draws].mean(axis=1), [.025, .975]).tolist())
    probe.save_new(BASE / 'verified_hard_pairs.json', dict(source=str(raw), sha256=probe.hash_file(raw), job=job,
                                                         phases='held clean only', results=scores))
    print(scores, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'extract', 'audit'))
    parser.add_argument('job', nargs='?')
    args = parser.parse_args()
    if args.stage == 'audit':
        audit(args.job)
    else:
        {'freeze': freeze, 'extract': extract}[args.stage]()
