"""Report audited final clean validation and all training allocations before closed-loop selection."""
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import json
import subprocess

from .compare import ARMS, LABELS, STUDY, HERE, table, read, sha, teacher_direction, plt
from .endpoint_pair import checked_json


def main():
    out=HERE/('final_CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    reports,windows,points,costs={},{},[],[]
    identities=None
    for arm in ARMS:
        ptr=read(STUDY/f'{arm}_TRAINING_VERIFIED.json')
        audit=checked_json(ptr)
        assert audit['arm']==arm and audit['full20000_schedule_exact'] and audit['final_full_AdamW_RNG_digest_verified']
        assert audit['unique_clean_windows']==20000 and audit['train_episodes']==308 and audit['validation_episodes_used_for_training']==0
        seen=[]
        refs={}
        for v in audit['validation']:
            value=checked_json(v)
            refs[v['path']]=v['sha256']
            step=int(Path(v['path']).stem.split('_')[-1])-10000
            seen.append(step)
            rows=value['windows']
            ids=[(r['episode'],r['index'],r['key']) for r in rows]
            if identities is None:
                identities=ids
            assert ids==identities and len(set(ids))==142 and len(set(i[0] for i in ids))==71
            assert set(Counter(i[0] for i in ids).values())=={2}
            assert mean(r['mae'] for r in rows)==value['action_mae'] and mean(r['action_fm'] for r in rows)==value['action_fm']
            windows[arm,step]=rows
            points.append(dict(arm=arm,updates=step,MAE=value['action_mae'],FM=value['action_fm'],
                               external_teacher=value['teacher_mean_MSE'][0],wrist_teacher=value['teacher_mean_MSE'][1],
                               external_task=value['task_mean_MSE'][0],wrist_task=value['task_mean_MSE'][1]))
        assert seen==[0,16,1000,2000,5000,10000,15000,20000]
        reports[arm]=dict(audit=ptr,sources=refs)
        job=audit['GPU_job']
        raw=subprocess.check_output(['sacct','-D','-X','-j',job,'-n','-P','--format=JobIDRaw,Restarts,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
        (out/f'{arm}_allocations.psv').write_text(raw)
        allocs=[r.strip().split('|') for r in raw.splitlines() if r.strip()]
        segments=[checked_json(ref) for ref in audit['result']['segments']]
        assert len(segments)==len(allocs)==11
        by_attempt={int(r[1]):r for r in allocs}
        assert len(by_attempt)==11
        for rec in segments:
            i=rec['attempt']
            jid,_,state,rc,seconds,resources=by_attempt[i][:6]
            assert jid==job and 'gres/gpu:h100=1' in resources.split(',') and rc=='0:0'
            assert state==('COMPLETED' if i==10 else 'REQUEUED')
            assert rec['end_update_offset']-rec['begin_update_offset']==len(rec['retained_update_seconds'])
        costs.append(dict(arm=arm,GPU_job=job,allocations=len(allocs),retained_after_qualification=sum(a['retained_main_updates'] for a in segments),
                          H100_hours=sum(int(a[4]) for a in allocs)/3600,
                          retained_update_hours=sum(sum(a['retained_update_seconds']) for a in segments)/3600,
                          teacher_clips=sum(a['teacher_cost_after_segment']['actual_encoded_clips'] for a in segments),
                          teacher_encoding_seconds=sum(a['teacher_cost_after_segment']['encoding_seconds'] for a in segments),
                          peak_Torch_allocated_GiB=max(a['peak_Torch_allocated_bytes'] for a in segments)/2**30))
    assert all(c['retained_after_qualification']==19984 for c in costs)
    contrasts=[]
    for left,right in [('mean_none','mean_task'),('mean_none','mean_teacher'),('mean_task','mean_teacher')]:
        pairs=defaultdict(list)
        for a,b in zip(windows[left,20000],windows[right,20000]):
            pairs[a['episode']].append(b['mae']-a['mae'])
        diffs=[mean(d) for d in pairs.values()]
        contrasts.append(dict(control=left,candidate=right,MAE_change=mean(diffs),episodes_lower=sum(v<0 for v in diffs),
                              episodes_equal=sum(v==0 for v in diffs),episodes_higher=sum(v>0 for v in diffs)))
    episodes,direction=teacher_direction(reports,(15000,20000))
    for name,data in [('validation',points),('paired_action',contrasts),('direction',direction),('episode_direction',episodes),('training_cost',costs)]:
        table(out/f'{name}.csv',data)
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    for ax,k,label in zip(axes.flat,('MAE','FM','external_teacher','wrist_teacher'),
                           ('Action MAE','Flow-matching loss','External teacher MSE','Wrist teacher MSE')):
        for arm,name in zip(ARMS,LABELS):
            rows=[r for r in points if r['arm']==arm]
            ax.plot([r['updates'] for r in rows],[r[k] for r in rows],marker='o',ms=3,label=name)
        ax.set(xlabel='New optimizer updates',ylabel=label)
        ax.grid(alpha=.2)
        ax.ticklabel_format(axis='y',useOffset=False)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Clean LIBERO-10 validation · 142 fixed windows in 71 episodes')
    fig.savefig(out/'validation.png',dpi=170)
    plt.close(fig)
    (out/'completed.json').write_text(json.dumps(dict(audited_sources=reports,validation_only=True,policy_updates_by_analysis=0,
        csv_sha256={p.name:sha(p) for p in out.glob('*.csv')}),indent=2))
    print([r for r in points if r['updates']==20000],costs,flush=True)


if __name__=='__main__':
    main()
