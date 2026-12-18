"""Test whether clean-derived object support improves frozen visual phase retrieval."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import digest, sha, write
from v463_clean_grasp_target_prior import cue as exterior
from v468_dynamic_wrist_grasp_prior import cue as wrist
from v478_uniform_visual_phase import probe as uniform


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
SOURCE = uniform.ROOT / 'verified.json'
reference, compare, read = uniform.REFERENCE, uniform.compare, uniform.read
ARMS = ('global', 'global_causal', 'task_region', 'task_region_causal', 'shifted', 'shifted_causal')
GRID = 14
MAX_EDGE = GRID * (GRID - 1)
MIN_EDGES = 4


def statistics(edge, anchors):
    selected = edge[anchors]
    if len(selected) < MIN_EDGES:
        return None
    return float(selected.mean()), float(selected.std())


def local_statistics(feature, region):
    """Use offset-one edges with both ends inside the ROI; shift their exact anchor count."""
    assert region.shape == (GRID, GRID)
    masks = (region[1:] & region[:-1], region[:, 1:] & region[:, :-1])
    edges = (feature[:MAX_EDGE].reshape(GRID - 1, GRID), feature[MAX_EDGE:2 * MAX_EDGE].reshape(GRID, GRID - 1))
    count = tuple(int(mask.sum()) for mask in masks)
    if min(count) < MIN_EDGES:
        return None, None, count
    correct, shifted = [], []
    for edge, support in zip(edges, masks, strict=True):
        wrong = np.roll(support, (7, 7), axis=(0, 1))
        assert support.sum() == wrong.sum()
        correct.extend(statistics(edge, support))
        shifted.extend(statistics(edge, wrong))
    return correct, shifted, count


def fixture():
    feature = np.zeros(4 * MAX_EDGE, dtype=np.float32)
    region = np.zeros((GRID, GRID), dtype=bool)
    region[:3, :3] = True
    feature[:MAX_EDGE].reshape(GRID-1, GRID)[:2, :3] = 1
    feature[MAX_EDGE:2*MAX_EDGE].reshape(GRID, GRID-1)[:3, :2] = 2
    base, wrong, count = local_statistics(feature, region)
    assert count == (6, 6)
    assert base == [1., 0., 2., 0.] and wrong == [0., 0., 0., 0.]
    assert local_statistics(feature, np.zeros_like(region)) == (None, None, (0, 0))


def freeze():
    assert not PLAN.exists()
    fixture()
    prior, p = read(SOURCE), uniform.checked()
    assert prior['plan'] == p['identity_sha256'] and not prior['eligible']
    assert prior['optimizer_updates'] == prior['plus_fit_inputs'] == 0 and prior['held_timestamps'] == 4462
    features = {}
    for raw, expected in prior['proofs'].items():
        doc = read(raw)
        assert sha(raw) == expected
        vectors = Path(raw).with_name('features.npz')
        assert sha(vectors) == doc['arrays_sha256'] and doc['labels_read'] is False
        features[raw] = str(vectors)
    sources = (Path(__file__), ROOT / 'CPU.sbatch', SOURCE, uniform.PLAN, compare.PLAN,
               Path(uniform.__file__), Path(compare.__file__), Path(reference.__file__), reference.SPLIT,
               Path(exterior.__file__), Path(wrist.__file__), Path(wrist.probe.__file__),
               exterior.SUPPORT, exterior.CAMERA, wrist.probe.ROOT / 'cue_verified.json')
    plan = dict(sources={str(path): sha(path) for path in sources}, feature_bins=features,
                arms=ARMS, primary='Every fourth usable unaltered original clean frame. Open-start 5/7 vote and AUC.',
                candidate='In each view use mean and spread of offset-one DINOv3 edges with both endpoints in the projected clean grasp support.',
                control='Roll the same edge-anchor masks by seven in each direction, preserving the exact per-map counts.',
                fallback='Any pair without sufficient local edges on either end uses the original global distance for that camera.',
                gate='Task-region causal must add at least five hits without more false alerts versus global causal and shifted causal.',
                optimizer_updates=0, new_scored_rollouts=0, plus_fit_inputs=0)
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('LOCAL_VISUAL_PHASE_LOCKED', plan['identity_sha256'], flush=True)


def load(plan):
    original, report = read(compare.PLAN), read(SOURCE)
    previous, frames, poses = compare.load_archive(original)
    train = [i for i, row in enumerate(previous) if row['split'] == 'train']
    rows, images, motions = [previous[i] for i in train], [frames[train]], [poses[train]]
    validation = {(r['episode'], r['frame']): r for r in report['rows']}
    for receipt, vector in plan['feature_bins'].items():
        doc = read(receipt)
        assert sha(receipt) == report['proofs'][receipt] and sha(vector) == doc['arrays_sha256']
        rows.extend(dict(**r, label=validation[r['episode'], r['frame']]['label']) for r in doc['rows'])
        with np.load(vector, allow_pickle=False) as values:
            images.append(values['frame'])
            motions.append(values['proprio'])
    assert len({(r['episode'], r['frame']) for r in rows}) == len(rows)
    assert len({r['episode'] for r in rows if r['split'] == 'train'}) == 308
    assert len({r['episode'] for r in rows if r['split'] == 'validation'}) == 71
    return rows, np.concatenate(images), np.concatenate(motions), validation


def project(rows, images, motions):
    instructions = {r['task_index']: r['instruction'] for r in read(reference.SPLIT)['episodes'] if r['split'] == 'train'}
    camera, hand = exterior.CleanExternalCue(), wrist.CleanWristCue()
    external = {task: camera.weights(instruction) > 0 for task, instruction in instructions.items()}
    features = np.zeros((len(rows), 2, 2, 4), dtype=np.float32)
    counts = np.zeros((len(rows), 2, 2), dtype=np.int16)
    for i, row in enumerate(rows):
        task = row['task']
        regions = external[task], hand.weights(instructions[task], motions[i, :8]) > 0
        for view, region in enumerate(regions):
            correct, shifted, count = local_statistics(images[i, view], region)
            counts[i, view] = count
            if correct is not None:
                features[i, view] = correct, shifted
    return features, counts


def visual_distance(library, query, raw_library, raw_query, valid_library, valid_query):
    value = reference.distance(raw_library, raw_query)
    if valid_library.any() and valid_query.any():
        local = reference.distance(library[valid_library], query[valid_query])
        value[np.ix_(valid_query, valid_library)] = local
    return value


def score(rows, images, poses, features, counts):
    index = defaultdict(list)
    for i, row in enumerate(rows):
        index[row['split'], row['task']].append(i)
    valid = (counts >= MIN_EDGES).all(axis=-1)
    results = []
    for task in range(10):
        a, b = (index[split, task] for split in ('train', 'validation'))
        train, held = ([rows[i] for i in selection] for selection in (a,b))
        position = reference.distance(poses[a], poses[b])
        base = reference.distance(images[a], images[b])
        distances = [base]
        for branch in range(2):
            per_view = [visual_distance(features[a, v:v+1, branch], features[b, v:v+1, branch],
                                        images[a, v:v+1], images[b,v:v+1], valid[a,v], valid[b,v]) for v in range(2)]
            distances.append(np.mean(per_view, axis=0))
        votes = []
        for visual in distances:
            static = .5 * (position + visual)
            dynamic = compare.causal_distance(static, train, held)
            votes += [np.asarray(reference.nearest(distances, train))[:,1] for distances in (static, dynamic)]
        for j, row in enumerate(held):
            results.append(dict(episode=row['episode'], task=task, frame=row['frame'], label=row['label'],
                                votes={name:float(values[j]) for name,values in zip(ARMS,votes,strict=True)},
                                region_edges=counts[b[j]].tolist()))
    return results


def evaluate(rows):
    kept = [r for r in rows if r['label'] in (0,1)]
    positive = np.asarray([r['label']==1 for r in kept])
    result = {}
    for arm in ARMS:
        votes = np.asarray([r['votes'][arm] for r in kept])
        ordering = votes[positive,None] - votes[~positive][None,:]
        claim = votes >= compare.VOTE_THRESHOLD
        result[arm] = dict(auc=float(np.mean((ordering>0)+.5*(ordering==0))),
                           hits=int(np.count_nonzero(claim & positive)), false_alerts=int(np.count_nonzero(claim & ~positive)))
    return result


def run():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k != 'identity_sha256'})
    assert all(sha(path)==expected for path,expected in plan['sources'].items())
    rows, images, motions, old = load(plan)
    mapped, counts = project(rows, images, motions)
    evaluated = score(rows, images, motions, mapped, counts)
    assert len(evaluated) == len(old) == 4462
    for r in evaluated:
        previous = old[r['episode'],r['frame']]['votes']
        assert r['votes']['global'] == previous['visual_pose']
        assert r['votes']['global_causal'] == previous['visual_pose_causal']
    metrics = evaluate(evaluated)
    proposed = metrics['task_region_causal']
    eligible = all(proposed['hits'] >= metrics[control]['hits'] + 5
                   and proposed['false_alerts'] <= metrics[control]['false_alerts']
                   for control in ('global_causal','shifted_causal'))
    coverage = {}
    for subset in ('train','validation'):
        selected = counts[[i for i,r in enumerate(rows) if r['split']==subset]]
        coverage[subset] = dict(windows=len(selected), localized_by_view=(selected >= MIN_EDGES).all(-1).sum(0).tolist())
    output = ROOT / 'verified.json'
    assert not output.exists()
    write(output, dict(plan=plan['identity_sha256'], metrics=metrics, rows=evaluated, coverage=coverage,
                       eligible=eligible, optimizer_updates=0, new_scored_rollouts=0, plus_fit_inputs=0))
    print('LOCAL_VISUAL_PHASE_VERIFIED', metrics, coverage, 'eligible', eligible, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze','run'))
    {'freeze':freeze, 'run':run}[cli.parse_args().stage]()
