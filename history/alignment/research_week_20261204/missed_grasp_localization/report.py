from pathlib import Path
import json
import numpy as np
from research_week_20261204.acquisition_release.detector import rows,sha,dump_rows

HERE=Path(__file__).resolve().parent

def main():
    f,=HERE.glob('GPU_*/completed.json')
    receipt=json.loads(f.read_bytes())
    assert receipt['lock']==sha(HERE/'lock.json') and receipt['exact_archived_chunks']==54
    records=rows(f.parent/'cases.csv');assert sha(f.parent/'cases.csv')==receipt['cases_sha256']
    pairs={(r['case'],r['model'],r['phase']):r for r in records}
    assert len(records)==len(pairs)==270
    def vector(r,prefix):return np.array([float(r[prefix+'_'+axis]) for axis in 'xyz'])
    rr=[]
    for case,model,phase in sorted(pairs):
        if phase!='warning':continue
        after=pairs[case,model,phase];before=pairs[case,model,'onset']
        truth=vector(after,'truth')
        movement=100*np.linalg.norm(truth-vector(before,'truth'))
        for key,data in [('current',after),('remembered',before)]:
            error=100*np.linalg.norm(truth-vector(data,'pred'))
            if key=='current':np.testing.assert_allclose(error,float(after['cm']),atol=1e-9)
            rr.append(dict(case=case,model=model,query=key,error_cm=error,within2=int(error<=2),shift_cm=movement,task=int(after['task']),
                           onset=int(before['step']),warning=int(after['step']),outcome=int(after['outcome'])))
    res=HERE/'results';res.mkdir(exist_ok=True)
    dump_rows(res/'cases.csv',rr)
    stats={}
    for m in ('position_prior','memory','dino','memory_shuffled','dino_shuffled'):
        stats[m]={}
        for k in ('current','remembered'):
            r=[x for x in rr if (x['model'],x['query'])==(m,k)]
            assert len(r)==27
            stats[m][k]=dict(mean_cm=np.mean([x['error_cm'] for x in r]),median_cm=np.median([x['error_cm'] for x in r]),
                             within2=sum(x['within2'] for x in r),n=len(r))
    loc=stats['position_prior']['current']['mean_cm']
    passed=[(m,k) for m in ('memory','dino') for k,s in stats[m].items() if s['within2']>=.75*s['n'] and s['mean_cm']<loc]
    (res/'verified.json').write_text(json.dumps(dict(stats=stats,cases=sha(res/'cases.csv'),met_feasibility=passed,source=sha(f)),indent=2))
    lines=['# 错过抓取后还能否定位目标','',
           '全部 27 次背景轨迹报警都纳入。当前定位与保留抓取准备时刻的估计均使用同一个 clean 训练定位器，误差相对报警时目标的真实三维位置计算。54 个抽查位置的原生动作块与历史轨迹逐字节相同。','',
           '| 表示 | 报警时读图：平均误差，2 cm 内 | 保留抓取前估计：平均误差，2 cm 内 |',
           '|---|---:|---:|']
    for m,v in stats.items():lines.append('| '+' | '.join([m]+[f"{v[k]['mean_cm']:.2f} cm，{v[k]['within2']}/27" for k in ('current','remembered')])+' |')
    lines+=['',f'达到预定定位条件的组合：{passed}。这里只验证定位，未执行位置驱动的修正动作。','',
            '[逐次报警的定位误差](cases.csv) · [协议](../protocol.md)']
    (res/'findings.md').write_text('\n'.join(lines)+'\n')
    print(stats,passed)
if __name__=='__main__':main()
