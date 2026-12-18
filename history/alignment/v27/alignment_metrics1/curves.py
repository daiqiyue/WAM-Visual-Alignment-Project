import argparse
import hashlib
import json
import os
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .common import HERE,BASE,ROOT,read,sha,gate


def csv(path,rows):
    import csv as module
    with path.open('x') as f:
        w=module.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,required=True);a=p.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['SLURM_JOB_ID']
    plan,training,parent=gate();assert a.step in plan['allowed_endpoints']
    paths={'old_aug':ROOT/'alignment/v21/outputs'/parent['labels']['full']/'native_official_aug/seed0',
        'old_memory':ROOT/'alignment/v21/outputs'/parent['labels']['full']/'native_official_memory/seed0',
        'full_aug':BASE/'outputs'/training['labels']['full']/'native_official_aug/seed0',
        'full_memory':BASE/'outputs'/training['labels']['full']/'native_official_memory/seed0'}
    labels=['LoRA Aug','LoRA Memory','Full action Aug','Full action Memory']
    steps=[0]+[s for s in training['validation_steps']['full'] if s<=a.step]
    target=HERE/'evidence'/f'milestone{a.step:05d}';target.mkdir(exist_ok=False)
    values={};hashes={};rows=[];reference=None
    for setting,path in paths.items():
        for step in steps:
            src=path/f'validation_{step:05d}.json';v=read(src);assert v['windows']==20 and v['episodes']==10
            assert v['mean_alignment_loss']==v['mean_official_optical_memory_error']
            samples=[(r['sample'],r['task_index']) for r in v['samples']]
            if reference is None:reference=samples
            assert reference==samples
            values[setting,step]=v;hashes[str(src)]=sha(src)
            rows.append(dict(setting=setting,step=step,**{field:v[field] for field in plan['fields']}))
    csv(target/'all_recorded_validation_metrics.csv',rows)
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for col,(domain,title) in enumerate([('photometric','Photometric diagnostic'),('background','Background diagnostic'),('official_optical','Official optical diagnostic')]):
        for row,metric in enumerate(['memory_error','readout_error']):
            ax=axes[row,col];field='mean_'+domain+'_'+metric
            for setting,label in zip(paths,labels):ax.plot(steps,[values[setting,s][field] for s in steps],'o-',markersize=3,label=label)
            ax.set(title=title if row==0 else '',xlabel='Retained optimizer updates',
                ylabel='Relative Memory MSE' if row==0 else 'Relative attention-readout MSE')
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Fixed20 validation windows; moving own-clean targets. Neither space is a semantic-accuracy or control metric.')
    for ext in ('png','pdf'):fig.savefig(target/('alignment_and_readout.'+ext),dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4),constrained_layout=True)
    train=[]
    for setting in ('full_aug','full_memory'):
        src=paths[setting]/'updates.jsonl';text=''.join(src.read_text().splitlines(keepends=True)[:a.step])
        r=[json.loads(s) for s in text.splitlines()];assert [x['step'] for x in r]==list(range(1,a.step+1))
        hashes[str(src)]=dict(scope='retained prefix only',rows=a.step,sha256=hashlib.sha256(text.encode()).hexdigest())
        label='Full action Aug (diagnostic, weight0)' if setting=='full_aug' else 'Full action Memory (training weight0.1)'
        ax.plot([x['step'] for x in r],[x['alignment_loss'] for x in r],lw=.45,alpha=.65,label=label)
        train.extend(dict(setting=setting,step=x['step'],Memory_MSE=x['alignment_loss'],alignment_weight=x['alignment_weight'],branch=x['augmentation']['branch']) for x in r)
    ax.set(xlabel='Retained optimizer updates',ylabel='Unweighted relative Memory MSE',title='Every raw training record; mixed background/optical views, distinct from fixed validation')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    for ext in ('png','pdf'):fig.savefig(target/('training_Memory_raw.'+ext),dpi=180)
    plt.close(fig);csv(target/'all_training_Memory_points.csv',train)
    contrasts=[]
    for metric in plan['fields']:
        x=values['full_aug',a.step][metric];y=values['full_memory',a.step][metric]
        contrasts.append(dict(metric=metric,full_aug=x,full_memory=y,relative_percent=100*(y/x-1) if x else None))
    result=dict(state='completed_CPU_existing_alignment_readout_curves_AI_view_pending',CPU_job=os.environ['SLURM_JOB_ID'],
        checked_UTC=datetime.now(timezone.utc).isoformat(),step=a.step,plan_sha256=plan['identity_sha256'],
        source_hashes=hashes,measured_validation_steps=steps,full_range_contrasts=contrasts,
        unavailable=plan['unavailable'],new_measurements=0,new_GPU_jobs=0,new_training_updates=0,new_rollouts=0,
        AI_views=0,human_reviews=0,goal_achieved=False,
        limitations='All20 fixed windows/10 episodes. Moving own-clean targets differ across policies; lower discrepancies do not prove fixed-teacher fit, information content, future prediction or control utility. Attention updates are captured before residual/FF using matched noisy training actions/times, not inference. Memory/readout spaces differ; do not compare their absolute MSEs. All raw points retained; no checkpoint selection.')
    with (target/'manifest.json').open('x') as f:json.dump(result,f,indent=2)
    lines=['# 已记录的Memory与动作读出曲线','',result['limitations'],'',
        '验证mean_alignment_loss仅是official-optical Memory相对MSE，不是整个训练混合增强的平均。权重0增强对照也计算此诊断量；只有Memory组乘0.1优化。teacher是每个策略自身当前clean特征且stop-gradient，并非外部固定DINO教师。',
        '动作读出取原生cross-block0/2/4/6/8/10/12/14的attention输出dropout后、residual与FF之前，切末尾8动作token，排除state token；clean/aug的noisy GT action/time完全匹配。它是原native模块的描述性诊断，不是额外训练loss或最终动作误差。',
        '当前/未来、外部/腕部、逐层拆分与cosine、repeat-current参照未记录，均标unavailable；没有插值或补测。',
        '',json.dumps(contrasts,indent=2),
        '', '目标误差降低与实际OOD任务成功率必须分别报告。原始训练MSE、全部测量点和来源哈希同目录保留。图像生成不算AI或人类审阅。']
    with (target/'learning_progress.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print({k:v for k,v in result.items() if k!='source_hashes'},flush=True)


if __name__=='__main__':main()
