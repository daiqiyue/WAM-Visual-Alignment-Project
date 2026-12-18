"""Compare orientation-sensitive book retrieval choices without running a policy."""
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
W = HERE.parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    task = 9
    role = 'black_book_1'
    group = f'{task}/{role}'
    bank = HERE/'CPU_7573622'
    book_path = bank/f'task_{task}/labels.json'
    support = read(bank/'verified.json')
    assert sha(book_path)==support['source_sha256'][str(book_path.relative_to(W.parents[1]))]
    known = read(book_path)
    axis = support['roles'][group]['axis']
    y = {}
    for r in known:
        R = Rotation.from_quat(r['pose_xyzw'][role]).as_matrix()
        y[r['episode']]=float(np.arctan2(R[1,axis],R[0,axis]))
    tested = HERE/'GPU_7573736'
    path = tested/'validation_predictions.json'
    assert sha(path)==read(tested/'verified.json')['sources'][str(path)]
    raw = read(path)[group]
    p = W/'scene_visual/bank_7557976'/f'task_{task}/library.npz'
    split = read(p.parent/'verified.json')
    assert sha(p)==split['bank']
    idx = split['names'].index(role)
    source, = (W.parent/'v318_original_grasp_events').glob(f'CPU_*_t{task}/completed.json')
    assert sha(source)==read(source.parent.parent/'verified.json')['sources'][str(source)]
    annotations = {r['episode']:r['labels'] for r in read(source)['rows'] if r['split']=='train'}
    lever = {}
    with np.load(p,allow_pickle=False) as data:
        for e in split['train_ids']:
            step = min(r['contact_step'] for r in annotations[e] if r['target']==role)//8*8
            take = sorted(set((max(0,step-8),step)))
            diff = data[f'e{e}_pose'][take,:2]-data[f'e{e}_points'][idx,:2]
            lever[e] = float(np.square(diff).sum(1).mean())
    common = W/'grasp_aware_retrieval/CPU_7573480'
    proof = read(common/'verified.json')
    output = []
    for i,e in enumerate(raw['episodes']):
        assert e in split['val_ids'] and e not in lever
        f = common/f'task_{task}/episode_{e}_scores.json'
        assert sha(f)==proof['raw_evidence'][str(f.relative_to(W.parents[1]))]
        vals = {r['donor']:r['scores']['geometry'] for r in read(f)}
        angles = dict(matched=raw['matched'][i],mean=raw['mean'][i],oracle=y[e])
        ids = dict(base=min(vals,key=vals.get))
        for a,q in angles.items():
            ids[a]=min(vals,key=lambda d: vals[d]+2*lever[d]*(1-np.cos(q-y[d])))
        residual={a:float(np.abs(np.rad2deg(np.angle(np.exp(1j*(y[v]-y[e])))))) for a,v in ids.items()}
        output.append(dict(episode=e,selected=ids,true_yaw_mismatch_deg=residual))
    result = dict(episodes=len(output),changes={
        a:sum(r['selected'][a]!=r['selected']['base'] for r in output) for a in ('matched','mean','oracle')},
        absolute_donor_yaw_error_deg={a:float(np.mean([r['true_yaw_mismatch_deg'][a] for r in output]))
                                     for a in ('base','matched','mean','oracle')},cases=output,
        protocol=sha(HERE/'yaw_selection_protocol.md'))
    (HERE/'yaw_selection_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='cases'})


if __name__=='__main__':
    main()
