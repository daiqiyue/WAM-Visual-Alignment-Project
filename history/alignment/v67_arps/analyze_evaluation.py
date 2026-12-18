"""Only actual complete420 outcomes: per-case pairs, full costs, raw tables and figures."""
import csv,json,os,subprocess,statistics
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/researcher_v67_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v34 import safe_storage
from .common import BASE,ASSETS,ARMS,now,sha,write
from .evaluate import load_plan,validate_result

def main():
    identity=load_plan();jobs=json.loads((BASE/'evaluation_jobs.json').read_text());assert len(jobs)==21
    ids={str(j) for j in jobs.values()}
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(sorted(ids)),'-o','JobIDRaw,State,ExitCode,ElapsedRaw'],text=True)
    states={p[0]:dict(state=p[1],exit=p[2],seconds=int(p[3])) for s in raw.splitlines() if (p:=s.split('|'))[0] in ids}
    assert set(states)==ids and all(s['state']=='COMPLETED' and s['exit']=='0:0' for s in states.values())
    cases={c['case_id']:c for c in identity['cases']};rows=[];starts={};evidence={};latencies={a:[] for a in ARMS};peaks={a:[] for a in ARMS}
    for arm in ARMS:
        model=dict(arm=arm,**identity['models'][arm])
        for shard in range(7):
            path=BASE/'evaluation'/arm/f'shard{shard}/status.json';status=json.loads(path.read_text())
            assert status['status']=='completed' and status['completed_trials']==20
            assert str(status['job_id'])==str(jobs[f'{arm}_shard{shard}'])
            evidence[str(path)]=sha(path)
            latencies[arm]+=status.get('chunk_latency_seconds',[]);peaks[arm].append(status['peak_torch_allocated_bytes'])
            for rec in status['results']:
                case=cases[rec['case_id']];metadata=Path(rec['metadata']);result=json.loads(metadata.read_text())
                validate_result(metadata.parent,result,case,model,identity)
                assert result['v67_completed'] and result['checkpoint_sha256']==model['sha256']
                guard=json.loads((metadata.parent/'canonical_start_guard.json').read_text())['actual']
                if case['case_id'] in starts:assert starts[case['case_id']]==guard
                starts[case['case_id']]=guard
                video=metadata.parent/'simulator_rollout.mp4';assert video.exists() and video.stat().st_size>0
                rows.append(dict(arm=arm,case_id=case['case_id'],task_index=case['task_index'],category=case['category'],
                    success=int(result['success']),steps=result['steps'],checkpoint_sha256=model['sha256'],metadata=str(metadata),video=str(video),
                    source='new v67 exposeddevelopment; not v3final/fullPlus'))
                evidence[str(metadata)]=sha(metadata)
    keyed={(r['arm'],r['case_id']):r for r in rows};assert len(rows)==len(keyed)==420 and len(starts)==140
    groups=['Clean','Light Conditions','Background Textures','Sensor Noise','OOD'];rates=[];pairs=[];bytask=[]
    for category in groups:
        selected=[c for c in cases.values() if c['category']!='Clean'] if category=='OOD' else [c for c in cases.values() if c['category']==category]
        for arm in ARMS:
            successes=sum(keyed[arm,c['case_id']]['success'] for c in selected)
            rates.append(dict(arm=arm,category=category,successes=successes,trials=len(selected),percent=100*successes/len(selected)))
            for task in range(10):
                taskcases=[c for c in selected if c['task_index']==task]
                bytask.append(dict(arm=arm,category=category,task=task,successes=sum(keyed[arm,c['case_id']]['success'] for c in taskcases),trials=len(taskcases)))
        for cand,ref in [('current','none'),('future','none'),('future','current')]:
            wins=[c['case_id'] for c in selected if keyed[cand,c['case_id']]['success']>keyed[ref,c['case_id']]['success']]
            losses=[c['case_id'] for c in selected if keyed[cand,c['case_id']]['success']<keyed[ref,c['case_id']]['success']]
            pairs.append(dict(candidate=cand,reference=ref,category=category,wins=wins,losses=losses,net=len(wins)-len(losses),trials=len(selected)))
    safe_storage.BASE=BASE;safe_storage.storage_check(10_000_000);output=ASSETS/'results';output.mkdir(exist_ok=False);(BASE/'results').symlink_to(output,target_is_directory=True)
    for name,data in [('rollouts',rows),('success_rates',rates),('by_task',bytask)]:
        with (output/(name+'.csv')).open('w') as stream:w=csv.DictWriter(stream,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write(output/'paired_cases.json',pairs)
    alljobs=json.loads((BASE/'jobs.json').read_text());allids={str(j) for j in alljobs.values()}
    alloc=subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(sorted(allids)),'-o','JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    cost={}
    for line in alloc.splitlines():
        p=line.split('|')
        if p[0] in allids and 'gres/gpu' in p[4]:cost[p[0]]=dict(state=p[1],seconds=int(p[3]),resources=p[4])
    write(output/'summary.json',dict(status='completed',utc=now(),new_valid_rollouts=420,rates=rates,pairs=pairs,
        evidence_sha256=evidence,endpoint_and_case_plan_sha256=identity['identity_sha256'],eval_accounting=states,
        main_qualification_and_stats_GPU=cost,evaluation_GPU_hours=sum(s['seconds'] for s in states.values())/3600,
        other_GPU_hours=sum(s['seconds'] for s in cost.values())/3600,
        median_chunk_seconds={a:statistics.median(latencies[a]) for a in ARMS},peak_torch_allocated_bytes={a:max(peaks[a]) for a in ARMS},
        online_teacher_cost=0,innovation_weight=0,paired_initial_physics_RGB_and_RNG=True,trajectories_not_identical_after_actions=True,
        scope=identity['scope'],no_general_significance_claim=True))
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
    for ax,category in zip(axes,['Clean','OOD']):
        values=[next(r for r in rates if r['arm']==a and r['category']==category) for a in ARMS]
        ax.bar(range(3),[r['percent'] for r in values],color=['#64748b','#93c5fd','#2563eb'])
        for i,row in enumerate(values):ax.text(i,row['percent']+2,f"{row['successes']}/{row['trials']}",ha='center')
        ax.set(xticks=range(3),xticklabels=['No alignment','Current','Future + change'],ylim=(0,110),ylabel='Success (%)',title=category);ax.spines[['top','right']].set_visible(False)
    for ext in ['png','pdf']:fig.savefig(output/f'success_rates.{ext}',dpi=160)
    plt.close(fig)
    lines=['# 三组同结构ARPS-Cosmos开发结果','','| Model | Clean | Light | Background | Sensor | OOD |','|---|---|---|---|---|---|']
    for arm in ARMS:
        values=[next(r for r in rates if r['arm']==arm and r['category']==g) for g in groups]
        lines.append('| '+arm+' | '+' | '.join(f"{r['percent']:.1f}% ({r['successes']}/{r['trials']})" for r in values)+' |')
    lines+=['','一个训练seed、已暴露的Long/10对应开发子集，不是完整或未见LIBERO-Plus。动作创新量加权为0；旧结果不改。先看future相对current/none的全部配对得失，不从loss下降推断控制收益。','', '[全部逐案例/录像](results/rollouts.csv) · [配对](results/paired_cases.json) · [实际成本/延迟/来源](results/summary.json)']
    (BASE/'evaluation_findings.md').write_text('\n'.join(lines)+'\n')
    write(BASE/'evaluation_completion.json',dict(status='completed',utc=now(),new_valid_rollouts=420,summary=str(output/'summary.json'),summary_sha256=sha(output/'summary.json')))
    print('Verified all420 fixed development trials, with all paired wins and losses',flush=True)
if __name__=='__main__':main()
