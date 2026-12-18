"""Read only original clean observations, then fit and verify the frozen gate."""

from collections import Counter
from pathlib import Path
import sys

import h5py
import numpy as np

from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write
from research_week_20261204.scene_visual.validate import RangeFile, labels, load
from .appearance import descriptors, fit_task, pack, block_distances

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE/'protocol.md'


def extract_task(task,out):
    split,_ = load(task)
    entry = labels.checked()['tasks'][str(task)]
    ids = set(split['train_ids'])|set(split['val_ids'])
    rows = []
    with RangeFile(entry['url'],byte_limit=256*1024**2) as stream,h5py.File(stream,'r') as d:
        for r in entry['records']:
            e = r['episode']
            if e not in ids:
                continue
            assert (r['split']=='train')==(e in split['train_ids'])
            obs = d['data'][r['raw_demo']]['obs']
            images = [np.ascontiguousarray(obs[n][0][::-1,::-1]) for n in ('agentview_rgb','eye_in_hand_rgb')]
            values = descriptors(images)
            rows.append(dict(episode=e,split=r['split'],blocks=[v.tolist() for v in values]))
        downloaded = stream.downloaded
    assert len(rows)==len(ids)
    write(out/f'task_{task}.json',dict(task=task,rows=rows,protocol=sha(PROTOCOL),downloaded_bytes=downloaded))
    print(task,len(rows),downloaded,flush=True)


def fit(out):
    tasks = [read(out/f'task_{t}.json') for t in range(10)]
    all_ids = [r['episode'] for d in tasks for r in d['rows']]
    assert len(all_ids)==len(set(all_ids))==378
    assert all(d['protocol']==sha(PROTOCOL) for d in tasks)
    state, train_scores = {},[]
    for d in tasks:
        clean = [r for r in d['rows'] if r['split']=='train']
        matrix = [np.asarray([r['blocks'][i] for r in clean]) for i in range(4)]
        blocks,scores = fit_task(matrix)
        state[str(d['task'])] = blocks
        train_scores.extend(float(x) for x in scores)
    assert len(train_scores)==308
    threshold = float(np.quantile(train_scores,.99,method='higher'))
    weights = out/'weights.json'
    write(weights,dict(models=state,threshold=threshold,clean_train=len(train_scores),
                       code=sha(HERE/'appearance.py'),protocol=sha(PROTOCOL),plus_training_inputs=0))
    validation = []
    for d in tasks:
        params = pack(state[str(d['task'])])
        for r in d['rows']:
            if r['split']!='validation':
                continue
            score = max(block_distances(np.asarray(v),ref,scale)/norm for v,(ref,scale,norm) in zip(r['blocks'],params,strict=True))
            validation.append(dict(episode=r['episode'],task=d['task'],score=score,flag=score>threshold))
    assert len(validation)==70
    count = sum(r['flag'] for r in validation)
    write(out/'verified.json',dict(eligible=count<=2,flagged=count,heldout_clean=70,weights=sha(weights),
                                  threshold=threshold,train_flagged=sum(s>threshold for s in train_scores),
                                  sources={str(out/f'task_{t}.json'):sha(out/f'task_{t}.json') for t in range(10)},
                                  validation=validation,plus_training_inputs=0))
    print(f'threshold={threshold:.5f} validation_flagged={count}/70',flush=True)


if __name__=='__main__':
    out = Path(sys.argv[2]).absolute()
    if sys.argv[1]=='fit':
        fit(out)
    else:
        extract_task(int(sys.argv[1]),out)
