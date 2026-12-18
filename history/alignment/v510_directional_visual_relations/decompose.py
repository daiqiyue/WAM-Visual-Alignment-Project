"""Separate radial distance and within-ring direction in the real clean temporal contrast."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v506_paired_visual_readout.archive_readout import ARCHIVE, TEMPERATURE, log_softmax, read, relation
from v509_joint_target_specificity.check import HERE as PRIOR_DIR, LOCK as PRIOR_PLAN, VIEWS


HERE = Path(__file__).resolve().parent
LOCK = HERE/'plan.json'
PRIOR_RESULT = PRIOR_DIR/'verified.json'


def freeze():
    assert not LOCK.exists()
    prior = read(PRIOR_PLAN)
    result = read(PRIOR_RESULT)
    assert result['plan']==prior['identity_sha256'] and result['episodes']==10
    assert all(sha(path)==h for path,h in prior['sources'].items())
    plan = dict(samples=prior['pairs']['within_episode'],readers=prior['readers'],
                distance='Chebyshev distance on the locked 8x8 patch grids. Project each query row onto a separate mean for each of its eight distance rings and take the within-ring zero-mean residual. Repeat with transposed matrices.',
                primary='Split the exactly reconstructed balanced KL swap penalty into the distance-only dot product and the within-ring-direction dot product. Report four readers averaged for each of the ten independent validation demonstrations.',
                sources={str(f):sha(f) for f in (Path(__file__),PRIOR_PLAN,PRIOR_RESULT,ARCHIVE)})
    plan['identity_sha256'] = digest(plan)
    write(LOCK,plan)
    print('DIRECTIONAL_VISUAL_RELATIONS_LOCKED',plan['identity_sha256'],flush=True)


def run():
    plan = read(LOCK)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(path)==h for path,h in plan['sources'].items())
    prior = read(PRIOR_PLAN)
    assert all(sha(path)==h for path,h in prior['sources'].items())
    record = read(ARCHIVE)
    assert sha(record['GPU_result'])==record['GPU_result_sha256']
    archive = {r['index']:r for r in read(record['GPU_result'])['samples'] if r['split']=='validation'}
    reference = {(tuple(r['windows']),r['view']):r for r in read(PRIOR_RESULT)['rows'] if r['group']=='within_episode'}

    xy = np.stack(np.indices((8,8)),axis=-1).reshape(64,2)
    distance = np.max(np.abs(xy[:,None]-xy[None,:]),axis=-1)
    bands = [distance==radius for radius in range(8)]

    def radial(matrix):
        result = np.zeros_like(matrix)
        for mask in bands:
            count = mask.sum(axis=-1,keepdims=True)
            sums = (mask*matrix).sum(axis=-1,keepdims=True)
            result += mask*np.divide(sums,count,out=np.zeros_like(sums),where=count>0)
        return result

    def product(a,b):
        return float((a*b).sum(axis=-1).mean()/2)

    def split(a,b,ta,tb):
        scores = []
        for s,u,t,v in ((a,b,ta,tb),(a.T,b.T,ta.T,tb.T)):
            student = (s-u)/TEMPERATURE
            target = np.exp(log_softmax(t/TEMPERATURE))-np.exp(log_softmax(v/TEMPERATURE))
            student_mean,target_mean = radial(student),radial(target)
            stationary = product(student_mean,target_mean)
            directional = product(student-student_mean,target-target_mean)
            total = product(student,target)
            assert abs(total-stationary-directional)<1e-10
            scores.append((stationary,directional,total))
        return np.mean(scores,axis=0)

    def load(case):
        payload = archive[case]
        assert payload['actual_projection_replay_exact'] and sha(payload['relation_file'])==payload['relation_sha256']
        with np.load(payload['relation_file'],allow_pickle=False) as asset:
            return [np.asarray(asset[name],dtype=np.float64) for name in ('k_repeat','v_repeat','teacher_repeat')]

    rows = []
    for first,second in plan['samples']:
        k,v,t = load(first)
        other_k,other_v,other_t = load(second)
        for cam,view in enumerate(VIEWS):
            target,next_target = (relation(x[0,cam],x[0,cam]) for x in (t,other_t))
            reference_row = reference[(first,second),view]
            by_reader = {}
            for i in plan['readers']:
                current = relation(k[i,0,cam],v[i,0,cam])
                later = relation(other_k[i,0,cam],other_v[i,0,cam])
                distance_only,direction,total = split(current,later,target,next_target)
                assert abs(total-reference_row['delta_by_reader'][str(i)])<1e-9
                by_reader[str(i)] = [float(distance_only),float(direction),float(total)]
            values = np.mean(list(by_reader.values()),axis=0)
            rows.append(dict(windows=[first,second],view=view,readers=by_reader,
                             radial=float(values[0]),directional=float(values[1]),total=float(values[2])))
    summary = {}
    for view in VIEWS:
        group = [r for r in rows if r['view']==view]
        summary[view] = {key:dict(positive=sum(r[key]>0 for r in group),median=float(np.median([r[key] for r in group])))
                         for key in ('radial','directional','total')}
    out = HERE/'verified.json'
    assert not out.exists() and len(rows)==20
    write(out,dict(utc=now(),plan=plan['identity_sha256'],summary=summary,rows=rows,
                   verified_reader_contrasts=80,optimizer_updates=0,new_rollouts=0,plus_inputs=0))
    print(summary,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[parser.parse_args().mode]()
