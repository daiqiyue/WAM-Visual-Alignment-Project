import json
from pathlib import Path
import numpy as np
from research_week_20261204.acquisition_release.detector import rows,sha,dump_rows

HERE=Path(__file__).resolve().parent
def main():
    old=rows(HERE.parent/'initial_visual_grasp/results/cases.csv')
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
    rr=[];methods=('native','prior','dino_shuffled','dino');out=HERE/'results';out.mkdir(exist_ok=True)
    for x in old:
        cid=x['case'];r=dict(case=cid,category=x['category'],task=x['task'],native=int(x['native']))
        for a in methods[1:]:
            r['short_'+a]=int(x[a])
            cell=data[cid,a];r[a]=cell['success'];r[a+'_source']=cell['source'];r[a+'_active_steps']=min(cell['horizon'],cell['steps'])
        rr.append(r)
    dump_rows(out/'cases.csv',rr);scores={};pairs={}
    for cat in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        part=[r for r in rr if (r['category']!='Clean' if cat=='OOD' else r['category']==cat)]
        scores[cat]=dict(n=len(part),**{a:sum(r[a] for r in part) for a in (*methods,'short_dino','short_prior','short_dino_shuffled')})
        pairs[cat]={a:dict(won=[r['case'] for r in part if r['dino']>r[a]],lost=[r['case'] for r in part if r['dino']<r[a]]) for a in (*methods[:-1],'short_dino')}
    (out/'verified.json').write_text(json.dumps(dict(scores=scores,pairs=pairs,assets=assets,rows=sha(out/'cases.csv'),jobs=sorted(set(f.parent.name for f in HERE.glob('direct_*/completed.json')))),indent=2))
    lines=['# 首帧视觉引导接近及放置：完整任务闭环','',
           '首个物体的接近、搬运和松爪使用一条 clean 训练轨迹，之后由同一个 v184 原生视频动作模型继续执行。三个新臂的轨迹检索、位置平移和动作反馈完全相同，仅首帧目标定位输入不同。每臂 40 个同起点开发案例。','',
           '| 开发类别 | 原生 | 任务位置先验 | 错配视觉 | DINOv2 |','|---|---:|---:|---:|---:|']
    for cat,s in scores.items():lines.append('| '+' | '.join([cat]+[f"{s[k]}/{s['n']}" for k in methods])+' |')
    for a,p in pairs['OOD'].items():lines.append(f"\nDINOv2 对 {a} 的 30 个 OOD 开局增加 {len(p['won'])} 例、失去 {len(p['lost'])} 例成功。")
    lines+=['','同一个训练 seed 的已暴露开发子集，正式留出未打开。在线 DINOv2 成本为每个开局一对相机图像。','', '[逐例结果](cases.csv) · [配对及来源](verified.json)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n')
    print(scores,pairs['OOD'])
if __name__=='__main__':main()
