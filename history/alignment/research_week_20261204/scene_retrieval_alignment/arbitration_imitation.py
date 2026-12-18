"""Use only original clean first-packet imitation errors to learn a selector."""

from pathlib import Path
import sys

import numpy as np

from .full_panel import ALIGN, HERE, read, sha, write


def design(rows, center, standard):
    d = np.asarray([r['discrepancy'] for r in rows])
    tasks = np.asarray([r['task'] for r in rows],dtype=int)
    assert np.all((tasks>=0) & (tasks<10))
    return np.c_[np.ones(len(d)), (d-center)/standard, np.eye(10)[tasks]]


def fit(rows):
    assert all(r['split']=='train' for r in rows)
    d = np.asarray([r['discrepancy'] for r in rows])
    center, standard = d.mean(), d.std()
    x = design(rows,center,standard)
    target = np.asarray([r['native_expert_error']-r['retrieval_expert_error'] for r in rows])
    penalty = np.diag(np.r_[0.,np.full(x.shape[1]-1,10.)])
    weights = np.linalg.solve(x.T@x+penalty,x.T@target)
    return dict(center=float(center), standard=float(standard), weights=weights.tolist())


def readout(model, rows):
    x = design(rows,model['center'],model['standard'])
    return x@np.asarray(model['weights'])


def compare(rows, predictions):
    y = np.array([[r['native_expert_error'], r['retrieval_expert_error']] for r in rows])
    choose_visual = np.asarray(predictions)>0
    observed = np.where(choose_visual,y[:,1],y[:,0])
    errors = y.mean(0)
    minimum = np.min(y,axis=1).mean()
    selected = observed.mean()
    denom = errors.min()-minimum
    return dict(episodes=len(rows), selected_visual=int(choose_visual.sum()), native=float(errors[0]),
                retrieval=float(errors[1]), selected=float(selected), oracle=float(minimum),
                fraction_oracle_improvement=float((errors.min()-selected)/denom) if denom>0 else None,
                eligible=bool(selected<errors.min()))


def main(proof, output):
    old = read(proof)
    assert not old['plus_training_inputs'] and all(sha(Path(p))==h for p,h in old['sources'].items())
    ids = read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks']
    split = {e['episode']:e['split'] for conf in ids.values() for e in conf['samples']}
    assert len(split)==378 and split=={r['episode']:r['split'] for r in old['rows']}
    training = [r for r in old['rows'] if r['split']=='train']
    validation = [r for r in old['rows'] if r['split']=='validation']
    model = fit(training)
    predictions = readout(model,validation)
    metrics = compare(validation,predictions)
    summary = [{'task':task,**compare([r for r in validation if r['task']==task],
                                     [p for r,p in zip(validation,predictions,strict=True) if r['task']==task])}
               for task in range(10)]
    write(output,dict(model=model,metrics=metrics,per_task=summary,train=len(training),validation=len(validation),
                      training_source=sha(proof),contract=sha(HERE/'arbitration_imitation.md'),
                      plus_training_inputs=0,policy_rollouts=0,
                      validation_predictions=[dict(episode=r['episode'],predicted_reduction=float(p))
                                              for r,p in zip(validation,predictions,strict=True)]))
    print(metrics,flush=True)


if __name__=='__main__':
    main(*(Path(a).absolute() for a in sys.argv[1:]))
