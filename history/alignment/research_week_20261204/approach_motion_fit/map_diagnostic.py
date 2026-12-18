"""Separate forecast accuracy, conversion accuracy and the linear command span."""
import sys
from pathlib import Path
import numpy as np
from .fit import HERE, apply_readout, read, save_csv, sha, ridge


def main(jobs):
    out=HERE/'results'
    p=read(out/'completed.json')
    weights=read(out/'clean_motion_weights.json')
    assert sha(out/'clean_motion_weights.json')==p['checkpoint']
    rows=[]
    for t,receipt in enumerate(p['inputs']):
        source=HERE/('GPU_'+jobs[t//5])/f'task_{t}.json'
        assert sha(source)==receipt['sha256']
        rows.extend(read(source))
    def get(key):return np.array([r[key] for r in rows])
    tr=get('split')=='train'
    va=~tr
    state,native,expert,delta=(get(k) for k in ('state','native','expert','delta'))
    bs=np.eye(3)[get('block')]
    nominal=ridge(np.c_[state,expert,bs][tr],delta[tr],np.c_[state,native,bs][va])
    target=expert[va]-native[va]
    coeff=np.asarray(weights['weights'])
    q=np.linalg.lstsq(coeff.T,target.T,rcond=None)[0].T
    forecast=(delta[va]-nominal)/weights['scale']
    assert np.linalg.matrix_rank(coeff)==3
    correction={'native':np.zeros_like(target),'oracle_future':forecast@coeff,'oracle_span':q@coeff}
    for arm in ('state_only','dino','dino_shuffled','memory'):
        preds=[]
        for r in [r for r in rows if r['split']=='validation']:
            x=np.r_[r['state'],r['native'],np.eye(3)[r['block']]]
            if arm!='state_only':x=np.r_[x,100*(np.asarray(r['positions'][arm])-r['state'][:3])]
            preds.append(apply_readout(weights['tasks'][str(r['task'])][arm],x))
        correction[arm]=(np.asarray(preds)/weights['scale'])@coeff
    residual=target-correction['oracle_span']
    np.testing.assert_allclose(residual@coeff.T,0,atol=1e-12,rtol=0)
    counts=[]
    for block in ['all',0,1,2]:
        mask=np.ones(len(target),bool) if block=='all' else get('block')[va]==block
        for m,d in correction.items():
            err=np.mean((target[mask]-d[mask])**2)
            den=np.mean(target[mask]**2)
            cmds=native[va][mask]+d[mask]
            counts.append(dict(block=block,source=m,windows=int(mask.sum()),mse=err,
                           percent_error_reduction=100*(1-err/den),out_of_bounds_coordinates=np.sum(np.abs(cmds)>1)))
    save_csv(out/'command_span.csv',counts)
    r={e['source']:e for e in counts if e['block']=='all'}
    notes=['# 八步手位移能解释多少四步平移命令误差','',
           '相同 70 条验证示范，每条三个窗口。以原生命令的未裁切平方误差为参照，正值表示误差下降。','',
           '| 输入或参照 | 平方误差减少 | 越界坐标数 |','|---|---:|---:|']
    for k in ('native','state_only','dino','dino_shuffled','oracle_future','oracle_span'):
        notes.append(f"| {k} | {r[k]['percent_error_reduction']:.2f}% | {r[k]['out_of_bounds_coordinates']} |")
    notes+=['','oracle_future 已知真实未来手位移，仍使用部署时的命令映射。oracle_span 用每窗的专家命令求理论最小线性投影误差，衡量该三维子空间可以表示的命令变化。两者都仅用于离线计分。','',
            '[三块的完整分解](command_span.csv) · [分析范围](../map_diagnostic.md)']
    (out/'command_span.md').write_text('\n'.join(notes)+'\n')
    print('\n'.join(notes))
if __name__=='__main__':main(sys.argv[1:])
