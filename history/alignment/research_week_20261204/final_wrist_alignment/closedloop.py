"""Check every actual rollout, native prefix, command and reset before paired scoring."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from pathlib import Path
from research_week_20261204.visual_flow_correction.fit import read,sha
HERE=Path(__file__).resolve().parent

def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def report(jobs):
    base=HERE.parent;align=base.parent
    cases=read(base/'motion_direct/lock.json')['cases']
    native={r['case_id']:r for r in read(align/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    def digest(p):return sha(Path(p))
    proof=read(HERE/'development_lock.json');assert all(digest(p)==v for p,v in proof['sources'].items())
    rows=[];actions=[];data={};arts={}
    for job in jobs:
        folder=HERE/('direct_'+job);completed=read(folder/'completed.json')
        assert completed['lock']==sha(HERE/'development_lock.json') and completed['weights']==read(HERE/'training_endpoint.json')['weights']
        assert len(completed['rows'])==30
        for result in completed['rows']:
            case,arm=result['case'],result['arm'];p=folder/arm/case;ref=native[case]
            assert result==read(p/'verified.json') and (case,arm) not in data
            for name,k in [('actions.npy','actions'),('initial_sim_state.npy','initial'),('metadata.json','metadata')]:
                assert sha(p/name)==result[k]
                if name.endswith('npy'):arts[str(p/name)]=result[k]
            assert digest(ref['metadata'])==result['reference']
            old=Path(ref['metadata']).parent
            assert digest(old/'actions.npy')==ref['executed_action_array_sha256']
            m=read(p/'metadata.json');reset=read(p/'reset.json');src=read(old/'first_input.json')
            assert m['status']=='completed' and not m['exceptions'] and m['reset_and_all_chunk_seeds_verified']
            assert all(reset[k]==0 for k in ('counter','action_chunk_index','reference_cache_entries_after')) and reset['RNG_seed']==7
            assert int(ref['success'])==result['native_success'] and int(m['success'])==result['success'] and m['termination_reason']==result['end']
            np.testing.assert_array_equal(np.load(p/'initial_sim_state.npy'),np.load(old/'initial_sim_state.npy'))
            assert read(p/'raw_initial_state_guard.json')['canonical_float64_sha256']==read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
            actual=np.load(p/'actions.npy');native_actions=np.load(old/'actions.npy');prefix=result['prefix']
            np.testing.assert_array_equal(actual[:prefix],native_actions[:prefix]);assert len(actual)==result['steps']==m['steps']
            trace=[json.loads(line) for line in (p/'action_trace.jsonl').read_text().splitlines()]
            for block,e in enumerate(result['events']):
                step=e['step'];assert block==e['block'] and e['base_action_seed']==8+step//8 and e['base_video_seed']==7+step//8 and trace[step//8]['action_sha256']==e['command_sha256']
                cmd=np.array(e['emitted']);original=np.array(e['native']);n=min(8,len(actual)-step)
                env=cmd[:n].copy();env[:,6]=np.where(env[:,6]<.5,1,-1);np.testing.assert_array_equal(env,actual[step:step+n])
                actions.append(dict(case=case,category=result['category'],arm=arm,step=step,n=n,gripper_commands_changed=int(np.sum(cmd[:n,6]!=original[:n,6])),max_command_change=np.abs(cmd[:n]-original[:n]).max()))
            record=dict(case=case,task=result['task'],category=result['category'],arm=arm,success=result['success'],native=result['native_success'],
                        first_command_change=result['first_change'],steps=result['steps'],end=result['end'],events=len(result['events']),metadata=str(p/'metadata.json'))
            rows.append(record);data[case,arm]=record
    arms=('native','control','aligned','shuffled');kinds=('Clean','Light Conditions','Background Textures','Sensor Noise','OOD')
    assert len(data)==120 and {c for c,a in data}=={r['case_id'] for r in cases}
    summary=[];paired=[]
    for kind in kinds:
        ids=[r['case_id'] for r in cases if (r['category']!='Clean' if kind=='OOD' else r['category']==kind)]
        vals={arm:np.array([int(native[c]['success']) if arm=='native' else data[c,arm]['success'] for c in ids]) for arm in arms}
        for arm in arms:summary.append(dict(category=kind,arm=arm,success=int(vals[arm].sum()),n=len(ids)))
        for comp in ('native','control','shuffled'):
            delta=vals['aligned']-vals[comp];task=np.array([data[c,'aligned']['task'] for c in ids])
            equal=np.array([delta[task==k].mean() for k in range(10)])
            ci=np.quantile(np.random.default_rng(27).choice(equal,(20000,10)).mean(1),[.025,.975])
            paired.append(dict(category=kind,reference=comp,net=int(delta.sum()),wins=' '.join(c for c,x in zip(ids,delta) if x>0),losses=' '.join(c for c,x in zip(ids,delta) if x<0),task_low=ci[0],task_high=ci[1]))
    out=HERE/'development';out.mkdir()
    save(out/'rollouts.csv',rows);save(out/'summary.csv',summary);save(out/'paired.csv',paired);save(out/'action_effect.csv',actions)
    counts={x['arm']:x['success'] for x in summary if x['category']=='OOD'}
    (out/'completed.json').write_text(json.dumps(dict(new=120,reused=40,allocation_ids=jobs,assets=arts,weights=read(HERE/'training_endpoint.json')['weights'],ood_success=counts,positive_vs_all=all(counts['aligned']>counts[a] for a in ('native','control','shuffled')),scores=sha(out/'rollouts.csv'),tables={'rollouts.csv':sha(out/'rollouts.csv')}),indent=2))
    text=['# 第四步腕部对齐的直接闭环实验','','三个分支各实际执行 40 个相同的开发开局。原生 v184 对照的 40 条轨迹按案例、权重和起点复用。各模型使用同一组既有任务、种子与相机协议。','',
    '| 子集 | 原生 | 同结构无对齐 | DINOv2 对齐 | 空间错配 |','|---|---:|---:|---:|---:|']
    for kind in kinds:text.append('| '+kind+' | '+' | '.join(f"{v['success']}/{v['n']}" for v in summary if v['category']==kind)+' |')
    text+=['','[逐条成功与终止](rollouts.csv) · [逐案例得失与描述性区间](paired.csv) · [实际执行的命令变化](action_effect.csv) · [clean 学习与验证](../learning.md)']
    (out/'findings.md').write_text('\n'.join(text)+'\n');print('\n'.join(text))
if __name__=='__main__':report(sys.argv[1:])
