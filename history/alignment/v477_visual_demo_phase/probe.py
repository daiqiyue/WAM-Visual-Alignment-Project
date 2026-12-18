"""Compare static and causal frozen visual retrieval on original clean demonstrations."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import digest, sha, write
from v439_clean_grasp_phase_retrieval import probe as reference


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
SOURCE = reference.ROOT / 'verified.json'
JOBS = (7249347, 7249336, 7249337, 7249338)
HISTORY_WEIGHT = .75
VOTE_THRESHOLD = 5 / reference.NEIGHBORS
ARMS = ('visual', 'visual_causal', 'visual_pose', 'visual_pose_causal')
read = reference.read


def advance(previous, source_delta, elapsed):
    """Allow each demonstration to pause or advance by at most 1.5× observed time plus four frames."""
    supported = (source_delta >= 0) & (source_delta <= elapsed * 1.5 + 4)
    return np.min(np.where(supported, previous[None, :], np.inf), axis=1)


def causal_distance(distance, training, held):
    held_episodes = defaultdict(list)
    train_episodes = defaultdict(list)
    for index, row in enumerate(held):
        held_episodes[row['episode']].append(index)
    for index, row in enumerate(training):
        train_episodes[row['episode']].append(index)
    result = distance.copy()
    for indices in train_episodes.values():
        frames = np.array([training[i]['frame'] for i in indices])
        source_delta = frames[:, None] - frames[None, :]
        for episode in held_episodes.values():
            ordered = sorted(episode, key=lambda i: held[i]['frame'])
            for before, now in zip(ordered, ordered[1:]):
                elapsed = held[now]['frame'] - held[before]['frame']
                assert elapsed > 0
                past = advance(result[before, indices], source_delta, elapsed)
                result[now, indices] = (distance[now, indices] + HISTORY_WEIGHT * past) / (1 + HISTORY_WEIGHT)
    assert np.isfinite(result).all()
    return result


def test():
    # Current phase cannot go backward or skip arbitrarily far toward a late target.
    frames = np.array([0, 3, 8, 12, 18])
    delta = frames[:, None] - frames[None, :]
    np.testing.assert_array_equal(advance(np.array([8, 1, 4, 0, 2]), delta, 4), [8, 1, 1, 0, 0])
    episodes = [{'episode': e, 'frame': t} for e in (1, 2) for t in (0, 4)]
    bank = [{'episode': 0, 'frame': t} for t in frames]
    original = np.arange(20, dtype=float).reshape(4, 5)
    estimate = causal_distance(original, bank, episodes)
    np.testing.assert_array_equal(estimate[::2], original[::2])
    changed = original.copy()
    changed[1] *= 3
    np.testing.assert_array_equal(causal_distance(changed, bank, episodes)[[0, 2, 3]], estimate[[0, 2, 3]])


def freeze():
    assert not PLAN.exists()
    test()
    historical = read(SOURCE)
    assert historical['only_original_clean'] and historical['actual_updates'] == historical['scored_rollouts'] == 0
    sources = (Path(__file__), ROOT / 'CPU.sbatch', SOURCE, reference.PLAN, Path(reference.__file__), reference.SPLIT)
    artifacts = []
    for part, job in enumerate(JOBS):
        proof = reference.ROOT / f'GPU_{job}/completed.json'
        receipt = read(proof)
        assert sha(proof) == historical['sources'][str(proof)]
        assert receipt['part'] == str(part) and receipt['original_clean_only']
        arrays = proof.parent / 'reference.npz'
        assert sha(arrays) == receipt['arrays_sha256']
        artifacts.append(dict(proof=str(proof), proof_sha256=sha(proof), arrays=str(arrays), arrays_sha256=sha(arrays)))
    plan = dict(sources={str(path): sha(path) for path in sources}, artifacts=artifacts, arms=ARMS,
                history_weight=HISTORY_WEIGHT, max_advance='floor(1.5 * elapsed + 4)',
                history='Earlier archived observations in the same query episode, never later rows or held labels.',
                sampling='The archived grid includes regular and label-stratified times. Timing performance is diagnostic only.',
                fusion='Equal weight of squared standardized frozen DINOv3 and proprioceptive frame distances.',
                threshold=VOTE_THRESHOLD, fit_episodes=308, held_episodes=71,
                primary='On open-start held rows, report closing AUROC and paired hits/false alerts at five-of-seven votes.',
                sensitivity='Recheck the regular archive subset with a fresh path that has no event-stratified query history.',
                gate='Consider deployment only with more closing hits and no additional false alerts versus both matched static arms, plus nonnegative ordinary-grid AUC change.',
                optimizer_updates=0, plus_fit_inputs=0, new_rollouts=0)
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('VISUAL_DEMO_PHASE_LOCKED', plan['identity_sha256'], flush=True)


def load_archive(plan):
    features, poses, rows = [], [], []
    for item in plan['artifacts']:
        assert sha(item['proof']) == item['proof_sha256'] and sha(item['arrays']) == item['arrays_sha256']
        rows.extend(read(item['proof'])['rows'])
        with np.load(item['arrays'], allow_pickle=False) as archive:
            features.append(archive['frame'])
            poses.append(archive['proprio'])
    assert len({(row['episode'], row['frame']) for row in rows}) == len(rows)
    assert len({r['episode'] for r in rows if r['split'] == 'train'}) == 308
    assert len({r['episode'] for r in rows if r['split'] == 'validation'}) == 71
    return rows, np.concatenate(features), np.concatenate(poses)


def evaluate(rows, images, poses, regular=False):
    index = defaultdict(list)
    for i, row in enumerate(rows):
        if row['split'] == 'train' or not regular or row['ordinary']:
            index[row['split'], row['task']].append(i)
    scored = []
    for task in range(10):
        train, held = (index[split, task] for split in ('train', 'validation'))
        source, query = ([rows[i] for i in ids] for ids in (train, held))
        assert {r['episode'] for r in source}.isdisjoint({r['episode'] for r in query})
        visual = reference.distance(images[train], images[held])
        joint = .5 * (visual + reference.distance(poses[train], poses[held]))
        distances = (visual, causal_distance(visual, source, query), joint, causal_distance(joint, source, query))
        votes = {name: np.asarray(reference.nearest(matrix, source))[:, 1]
                 for name, matrix in zip(ARMS, distances, strict=True)}
        for j, row in enumerate(query):
            scored.append(dict(episode=row['episode'], task=task, frame=row['frame'], label=row['label'],
                               votes={key: float(value[j]) for key, value in votes.items()}))
    return scored


def score(rows):
    selected = [r for r in rows if r['label'] in (0, 1)]
    label = np.array([r['label'] == 1 for r in selected])
    assert label.any() and (~label).any()
    results = {}
    for name in ARMS:
        votes = np.array([r['votes'][name] for r in selected])
        pair = votes[label, None] - votes[~label][None, :]
        predicted = votes >= VOTE_THRESHOLD
        results[name] = dict(auc=float(np.mean((pair > 0) + .5 * (pair == 0))),
                             hits=int(np.count_nonzero(predicted & label)),
                             false_alerts=int(np.count_nonzero(predicted & ~label)))
    comparisons = {}
    for modality in ('visual', 'visual_pose'):
        before = np.array([r['votes'][modality] >= VOTE_THRESHOLD for r in selected])
        after = np.array([r['votes'][f'{modality}_causal'] >= VOTE_THRESHOLD for r in selected])
        comparisons[modality] = {name: dict(gained=int(np.count_nonzero(group & ~before & after)),
                                            lost=int(np.count_nonzero(group & before & ~after)))
                                 for name, group in (('hits', label), ('false_alerts', ~label))}
    return dict(closing=int(label.sum()), continue_open=int((~label).sum()), metrics=results, changes=comparisons)


def run():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(path) == expected for path, expected in plan['sources'].items())
    rows, image, pose = load_archive(plan)
    historical = {(r['episode'], r['frame']): r['scores']['frame'][1] for r in read(SOURCE)['rows']}
    all_rows = evaluate(rows, image, pose)
    assert len(historical) == len(all_rows) and all(historical[r['episode'], r['frame']] == r['votes']['visual'] for r in all_rows)
    regular = evaluate(rows, image, pose, regular=True)
    assert len(regular) == 142
    summary = dict(all=score(all_rows), regular=score(regular))
    full, ordinary = (summary[k]['metrics'] for k in ('all', 'regular'))
    candidate = full['visual_pose_causal']
    passes = all(candidate['hits'] > full[k]['hits'] and candidate['false_alerts'] <= full[k]['false_alerts']
                 for k in ('visual', 'visual_pose')) and ordinary['visual_pose_causal']['auc'] >= ordinary['visual_pose']['auc']
    path = ROOT / 'verified.json'
    assert not path.exists()
    write(path, dict(plan=plan['identity_sha256'], historical_static_visual_exact=True, result=summary, eligible=passes,
                     rows=all_rows, regular=regular, optimizer_updates=0, plus_fit_inputs=0, new_rollouts=0))
    print('VISUAL_DEMO_PHASE_VERIFIED', summary, 'eligible', passes, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().stage]()
