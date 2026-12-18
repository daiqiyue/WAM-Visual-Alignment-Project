import json
from pathlib import Path
import numpy as np
from research_week_20261204.acquisition_release.detector import rows,sha,dump_rows

HERE=Path(__file__).resolve().parent
def main():
    old=rows(HERE.parent/'overdue_acquisition/results/cases.csv')
    ref={r['case_id']:r for r in json.loads((HERE.parents[1]/'v184_query_free_wrist_policy/development/summary.json').read_bytes())['rows'] if r['arm']=='query_free_wrist_alignment'}
    data={};assets={}
    for f in HERE.glob('direct_*/completed.json'):
        manifest=json.loads(f.read_bytes());assert manifest['lock']==sha(HERE/'development_lock.json')
        for r in manifest['rows']:
            folder=f.parent/r['arm']/r['case']
            assert json.loads((folder/'verified.json').read_bytes())==r
            for filename,key in [('actions.npy','actions'),('initial_sim_state.npy','initial'),('metadata.json','metadata')]:
                loc=folder/filename;assert sha(loc)==r[key]
                if filename.endswith('.npy'):assets[str(loc)]=r[key]
            m=json.loads((folder/'metadata.json').read_bytes());assert m['status']=='completed' and m['steps']==r['steps'] and bool(m['success'])==bool(r['success'])
            v=ref[r['case']];assert v['metadata_sha256']==r['anchor']
            np.testing.assert_array_equal(np.load(folder/'initial_sim_state.npy'),np.load(Path(v['metadata']).parent/'initial_sim_state.npy'))
            key=r['case'],r['arm'];assert key not in data;data[key]=r
    assert len(data)==120
    rr=[];methods=('native','base','shuffled','rank');out=HERE/'results';out.mkdir(exist_ok=True)
    for x in old:
        cid=x['case'];r=dict(case=cid,category=x['category'],task=x['task'],native=int(x['native']))
        for a in methods[1:]:
            cell=data[cid,a];r[a]=cell['success'];r[a+'_source']=cell['source'];r[a+'_active_steps']=min(cell['horizon'],cell['steps'])
        rr.append(r)
    dump_rows(out/'cases.csv',rr);scores={};pairs={}
    for cat in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        part=[r for r in rr if (r['category']!='Clean' if cat=='OOD' else r['category']==cat)]
        scores[cat]=dict(n=len(part),**{a:sum(r[a] for r in part) for a in methods})
        pairs[cat]={a:dict(won=[r['case'] for r in part if r['rank']>r[a]],lost=[r['case'] for r in part if r['rank']<r[a]]) for a in methods[:-1]}
    (out/'verified.json').write_text(json.dumps(dict(scores=scores,pairs=pairs,assets=assets,rows=sha(out/'cases.csv'),jobs=sorted(set(f.parent.name for f in HERE.glob('direct_*/completed.json')))),indent=2))
    lines=['# 基于首帧视觉估计的示范排序：完整任务闭环','',
           '整段任务执行根据首帧场景位置检索的 clean 示范，沿途对手部命令做反馈修正；选定示范结束时如任务未完成，再由 v184 继续。三组使用同一批示范及控制代码。每臂 40 个同起点开发案例。','',
           '| 开发类别 | 原生 | 原视觉检索 | 错配排序监督 | clean 排序监督 |','|---|---:|---:|---:|---:|']
    for cat,s in scores.items():lines.append('| '+' | '.join([cat]+[f"{s[k]}/{s['n']}" for k in methods])+' |')
    for a,p in pairs['OOD'].items():lines.append(f"\n视觉排序对 {a} 的 30 个 OOD 开局增加 {len(p['won'])} 例、失去 {len(p['lost'])} 例成功。")
    lines+=['','同一个训练 seed 的已暴露开发子集，正式留出未打开。在线 DINOv2 成本为每个开局一对相机图像。','', '[逐例结果](cases.csv) · [配对及来源](verified.json)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    print(scores,pairs['OOD'])
if __name__=='__main__':main()
