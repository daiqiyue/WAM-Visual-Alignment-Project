"""Fit a strict clean-only check that both camera views support goal completion."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..camera_geometry_gate.qualify import read, sha, write
from . import extract, fit


HERE = extract.HERE
BASE = HERE/'fit_CPU_7606870'
LOCK = HERE/'evidence_agreement_lock.json'
ARMS = ('joint_no_time', 'external_no_time', 'wrist_no_time')
CONTROLS = ('fixed_image_grid', 'proprio_time')


def freeze():
    baseline = read(BASE/'verified.json')
    assert baseline['episodes'] == {'train':308,'validation':70}
    assert baseline['plus_training_inputs'] == baseline['policy_rollouts'] == 0
    assert baseline['lock'] == sha(extract.LOCK)
    paths = [Path(__file__), Path(fit.__file__), extract.LOCK, BASE/'verified.json',
             BASE/'clean_validation_predictions.json', HERE/'evidence_agreement_protocol.md',
             HERE/'EVIDENCE_AGREEMENT.sbatch']
    assert sha(paths[4]) == baseline['predictions_sha256']
    references = {Path(k):v for k,v in baseline['sources'].items()}
    assert all(sha(p) == h for p,h in references.items())
    write(LOCK, dict(sources={str(p):sha(p) for p in paths}, samples={str(p):h for p,h in references.items()},
                    threshold=.5, plus_training_inputs=0))


def readouts(task, rows, descriptors, predictions, destination):
    matches = defaultdict(list)
    for index, row in enumerate(rows):
        matches[row['role']].append(index)
    keys, weights = [], {}
    proprio, source = descriptors['proprio_time'][:,2:], descriptors['fixed_image_grid']
    visual = source[:,descriptors['proprio_time'].shape[1]:].reshape(len(rows),3,3,2,32)
    designs = (np.column_stack((proprio,visual.reshape(len(rows),-1))),
               *(np.column_stack((proprio,visual[:,:,:,cam].reshape(len(rows),-1))) for cam in range(2)))
    for role_id,(role,ids) in enumerate(sorted(matches.items())):
        train = [i for i in ids if rows[i]['split'] == 'train']
        valid = [i for i in ids if rows[i]['split'] == 'validation']
        assert train and valid and {rows[i]['episode'] for i in train}.isdisjoint(rows[i]['episode'] for i in valid)
        existing = [predictions[task,rows[i]['episode'],rows[i]['frame'],role] for i in valid]
        assert all(result['label'] == rows[i]['label'] for result,i in zip(existing,valid,strict=True))
        ground = np.array([rows[i]['label'] for i in train])
        for arm, matrix in zip(ARMS,designs,strict=True):
            mean,scale,coef = fit.train(matrix[train],ground)
            probability = expit((matrix[valid]-mean)/scale @ coef[:-1] + coef[-1])
            token = f'role_{role_id}_{arm}'
            weights.update({token+'_mean':mean,token+'_scale':scale,token+'_linear':coef})
            for result,p in zip(existing,probability,strict=True):
                result['probabilities'][arm] = float(p)
        for result in existing:
            p = result['probabilities']
            p['both_views'] = min(p['external_no_time'],p['wrist_no_time'])
        keys.append(dict(index=role_id,role=role,train=len(train),validation=len(valid)))
    artifact = destination/f'task_{task}.npz'
    np.savez_compressed(artifact, **weights)
    return dict(task=task, path=str(artifact), sha256=sha(artifact), roles=keys)


def run(destination):
    lock = read(LOCK)
    assert all(sha(Path(p)) == h for p,h in lock['sources'].items())
    baseline = read(BASE/'verified.json')
    predictions = {}
    for row in read(BASE/'clean_validation_predictions.json'):
        predictions[row['task'],row['episode'],row['frame'],row['role']] = row
    assert len(predictions) == 1644
    design = extract.locked()
    destination.mkdir()
    models = []
    for t in range(10):
        rows, inputs, source = fit.load_task(t,design)
        assert str(source) in lock['samples'] and sha(source) == lock['samples'][str(source)]
        models.append(readouts(t,rows,inputs,predictions,destination))
        print('Clean camera agreement fit',t,len(rows),flush=True)
    items = list(predictions.values())
    assert len({row['episode'] for row in items}) == 70
    arms = (*CONTROLS, *ARMS, 'both_views')
    scores = {arm:fit.metrics(items,arm) for arm in arms}
    for arm in CONTROLS:
        assert scores[arm] == baseline['scores'][arm]
    prior = scores['fixed_image_grid']
    metrics = {}
    for arm,vals in scores.items():
        metrics[arm] = {k:v for k,v in vals.items() if k != 'roles'}
        metrics[arm]['false_completes'] = round(vals['false_complete']*vals['missing_goals'])
    main = metrics['both_views']
    gate = (main['false_completes'] <= metrics['fixed_image_grid']['false_completes']//2
            and main['partial_exact'] >= prior['partial_exact']-.03
            and main['balanced_accuracy'] >= prior['balanced_accuracy']-.03)
    predictions_path = destination/'clean_validation_predictions.json'
    write(predictions_path,items)
    write(destination/'verified.json',dict(lock=sha(LOCK),metrics=metrics,models=models,
        visual_agreement_gate=gate, predictions_sha256=sha(predictions_path),train_episodes=308,
        validation_episodes=70, plus_training_inputs=0, policy_rollouts=0))
    print('Clean view agreement gate',gate,metrics,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run'))
    parser.add_argument('destination',type=Path,nargs='?')
    args = parser.parse_args()
    if args.mode == 'freeze':
        freeze()
    else:
        run(args.destination)
