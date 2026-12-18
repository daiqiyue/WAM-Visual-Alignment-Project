"""CPU-only report of complete, already measured baseline-prefix records."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(offset):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plan=read(BASE/'training_plans/mean_none.json')
    pointer=read(BASE/'QUALIFICATION_VERIFIED.json');assert sha(pointer['path'])==pointer['sha256']
    q=read(pointer['path'])['results']['mean_none']
    folder=BASE/'training/mean_none/GPU_7296283_attempt_0'
    trace=folder/'updates.jsonl';data=trace.read_bytes();end=data.rfind(b'\n')+1
    rows=[readline for readline in (json.loads(line) for line in data[:end].splitlines()) if readline['step']<=10000+offset]
    assert sha(q['updates_path'])==q['updates_sha256']
    prefix=[json.loads(line) for line in Path(q['updates_path']).read_text().splitlines()]
    rows=prefix+rows;assert len(rows)==offset
    for row,spec in zip(rows,plan['schedule'][:offset],strict=True):
        assert row['step']==spec['index']+1 and row['key']==spec['reference']['key']
        assert row['mode']=='none' and row['mean_weight']==0 and row['reference_weight']==1
        assert all(np.isfinite(row[k]) for k in ('action','reference_loss','gradient_norm'))
        if row['video'] is not None:assert np.isfinite(row['video'])
    points=[];sources={q['updates_path']:q['updates_sha256']}
    for step in (10000,10016,10000+offset):
        path=folder/f'validation_{step}.json';value=read(path)
        assert len(value['windows'])==142 and value['episodes']==71
        assert [r['index'] for r in value['windows']]==plan['validation_indices']
        points.append(dict(new_updates=step-10000,action_fm=value['action_fm'],normalized_action_MAE=value['action_mae'],
            teacher_mean_MSE_external=value['teacher_mean_MSE'][0],teacher_mean_MSE_wrist=value['teacher_mean_MSE'][1],
            task_mean_MSE_external=value['task_mean_MSE'][0],task_mean_MSE_wrist=value['task_mean_MSE'][1],source=str(path)))
        sources[str(path)]=sha(path)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=BASE/'progress_readback'/f'baseline{offset}_{stamp}';out.mkdir()
    capture=out/'captured_running_trace_prefix.jsonl';capture.write_bytes(data[:end]);sources[str(capture)]=sha(capture)
    with (out/'validation_raw.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    columns=sorted(set().union(*(r.keys() for r in rows)))
    with (out/'training_raw.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for axis,key,title in zip(axes.flat,('action_fm','normalized_action_MAE','teacher_mean_MSE_external','teacher_mean_MSE_wrist'),
        ('Validation action flow loss','Validation normalized arm MAE','External teacher-mean MSE','Wrist teacher-mean MSE')):
        axis.plot([p['new_updates'] for p in points],[p[key] for p in points],'-o',markersize=4)
        axis.set_xlabel('New optimizer updates');axis.set_title(title);axis.grid(alpha=.2)
    fig.suptitle('No-mean-loss baseline | 142 windows / 71 validation episodes',fontsize=11)
    fig.tight_layout();fig.savefig(out/'validation_losses.png',dpi=180);fig.savefig(out/'validation_losses.svg');plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for axis,key,title in zip(axes,('action','video','reference_loss'),('Action flow loss','Valid-future video flow loss','Fixed-reference loss')):
        selected=[r for r in rows if r[key] is not None]
        axis.plot([r['step']-10000 for r in selected],[r[key] for r in selected],'.',markersize=2,alpha=.4)
        axis.set_ylabel(title);axis.grid(alpha=.2)
    axes[-1].set_xlabel('New optimizer updates');fig.suptitle('Raw training points; different windows, no smoothing',fontsize=11)
    fig.tight_layout();fig.savefig(out/'training_losses_raw.png',dpi=180);plt.close(fig)
    first,last=points[0],points[-1]
    changes={k:100*(last[k]/first[k]-1) for k in ('action_fm','normalized_action_MAE','teacher_mean_MSE_external','teacher_mean_MSE_wrist')}
    specs=plan['schedule'][:offset]
    result=dict(status='completed_CPU_readback_of_running_baseline_prefix',new_updates=offset,validation=points,
        relative_changes_percent=changes,actual_train_episodes=len({s['window']['episode_index'] for s in specs}),
        actual_unique_train_windows=len({r['key'] for r in rows}),actual_video_updates=sum(r['video'] is not None for r in rows),
        sources=sources,latest_saved_checkpoint_new_offset=16,new_rollouts=0,
        running_trace_original=str(trace),source_scope='Current baseline prefix only; no matched method comparison. Not full training or OOD gain. Initial16 timing unavailable.')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'findings.md').write_text(f'# 基线新增{offset}更新：真实前缀曲线\n\n'+
        f"实际{offset}个不同窗口/{result['actual_train_episodes']}训练episodes；{result['actual_video_updates']}次完整future-valid视频更新。全部源更新与冻结顺序相符。0/16/{offset}三个固定验证点均为142窗口/71独立验证episodes，无插值点或伪造缺失指标。\n\n"+
        f"相对初始点：动作FM {changes['action_fm']:+.3f}%，六维归一化动作MAE {changes['normalized_action_MAE']:+.3f}%，外部/腕部教师均值MSE {changes['teacher_mean_MSE_external']:+.3f}%/{changes['teacher_mean_MSE_wrist']:+.3f}%。\n\n"+
        '这里是无新增均值目标的对照。教师读出变化不是该组学习辅助目标的证据，训练散点变化也不证明收敛。其余两组没有同预算结果，不能比较alignment收益。当前未到2000保存边界，完整恢复点仍为新增16；新增闭环成绩尚未运行。保留固定20k终点和原评测清单。\n')
    pointer=dict(summary=str(out/'summary.json'),sha256=sha(out/'summary.json'),report=str(out/'findings.md'),
        validation_plot=str(out/'validation_losses.png'),raw_training_plot=str(out/'training_losses_raw.png'))
    (BASE/'progress_readback/LEARNING_LATEST.json').write_text(json.dumps(pointer,indent=2)+'\n')
    print(json.dumps(pointer),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('offset',type=int,choices=(1000,));main(parser.parse_args().offset)
