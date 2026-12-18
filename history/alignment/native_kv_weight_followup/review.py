"""Actual endpoint curves and fixed-development comparisons, CPU only."""

from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
import os
from pathlib import Path

from .common import BASE, PREVIOUS, done, read, sha, write

GROUPS = ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD')
LABELS = ('Clean', 'Lighting', 'Background', 'Sensor', 'OOD total')


def table(path, rows, fields):
    with Path(path).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def admitted_endpoint():
    from .segments import checked
    p = checked()
    verified = read(BASE/'training_verified.json')
    serialized = read(BASE/'final_state_verified.json')
    done(verified['audit_job'])
    done(serialized['cpu_job'])
    assert verified['completed'] and verified['plan'] == p['identity_sha256']
    assert serialized['checkpoint'] == verified['result']['checkpoint']
    assert serialized['full_state_sha256_exact'] and serialized['optimizer_moments_finite_fp32']
    return p, verified


def costs():
    from native_kv_alignment_followup.cost_accounting import allocations
    import subprocess
    jobs = read(BASE/'submission.json')['jobs']
    output = []
    for role, key, prefix in (('two-arm qualification', 'qualification', 'gpu'),
                              ('two-allocation main', 'training', 'segment-gpu')):
        job = jobs[key]
        done(job)
        path = BASE/(prefix+'-'+job+'.log')
        rows = allocations(path)
        raw = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job,
                    '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw,Restarts'], text=True).strip()
        fields = raw.split('|')
        assert len(rows) == int(fields[4])+1
        assert all(r['job'] == job and r['gpus'] == 1 for r in rows)
        assert rows[-1]['actual_allocated_wall_seconds'] == int(fields[3])
        output.append(dict(role=role, job=job, sacct=raw, allocations=rows, log_sha256=sha(path)))
    total = sum(r['gpu_seconds'] for entry in output for r in entry['allocations'])
    return dict(jobs=output, completed_training_related_gpu_seconds=total,
                completed_training_related_gpu_hours=total/3600,
                includes='All actual allocations and discarded qualification/boundary probes',
                excludes='Reused controls, earlier experiments, subsequent closed-loop evaluation')


def curves():
    p, verified = admitted_endpoint()
    out = BASE/'learning_review'/('CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir(parents=True)
    qualified = read(BASE/'qualification_verified.json')['results']['joint_current_key_value']
    result = verified['result']
    rows = [__import__('json').loads(line) for path in (qualified['updates_path'], result['updates_path'])
            for line in Path(path).read_text().splitlines()]
    assert len(rows) == 5000
    assert all(r['weight'] == .01 and r['key'] == s['reference']['key'] and r['step'] == s['index']+1
               for r,s in zip(rows,p['schedule']))
    directories = [Path(entry['path']).parent for entry in result['segments']]
    values, per_window = [], []
    for step in (10000,10016,11000,12500,15000):
        paths = [directory/f'validation_{step}.json' for directory in directories
                 if (directory/f'validation_{step}.json').exists()]
        assert len(paths) == 1
        val = read(paths[0])
        assert len(val['windows']) == 142 and val['episodes'] == 71 and val['auxiliary_windows'] == 20
        values.append(dict(step=step, source=str(paths[0]), source_sha256=sha(paths[0]),
                           **{k:v for k,v in val.items() if k != 'windows'}))
        per_window.extend(dict(step=step, **r) for r in val['windows'])
    table(out/'training_points.csv', rows, ['step','key','action','video','auxiliary','weight','gradient_norm'])
    table(out/'validation_points.csv', values,
          ['step','action_fm','action_mae','first_four','auxiliary','episodes','auxiliary_windows','source','source_sha256'])
    table(out/'validation_by_window.csv', per_window,
          ['step','index','key','episode','action_fm','mae','first_four','auxiliary'])
    old_pointer = read(PREVIOUS/'learning_review/LATEST.json')
    old = read(Path(old_pointer['path'])/'summary.json')
    assert sha(Path(old_pointer['path'])/'summary.json') == old_pointer['summary_sha256']
    assert old['logged_full_5000_update_sequence_complete'] and old['missing_validation_steps'] == []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 3, figsize=(11,3.3))
    for ax,key,label in zip(axes,('action','video','auxiliary'),('Action FM','Video FM','Raw alignment KL')):
        selected = [r for r in rows if r[key] is not None]
        x = np.array([r['step'] for r in selected])
        y = np.array([r[key] for r in selected])
        ax.scatter(x,y,s=3,alpha=.15,color='#3879bb',rasterized=True)
        if len(y) >= 50:
            ax.plot(x[49:],np.convolve(y,np.ones(50)/50,mode='valid'),color='#3879bb')
        ax.set(xlabel='Total optimizer step',ylabel=label)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Weight 0.01 · raw points and 50-observation average')
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(out/('training_losses.'+ext),dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(11,3.3))
    with (Path(old_pointer['path'])/'validation_points.csv').open() as stream:
        old_rows = list(csv.DictReader(stream))
    for ax,key,label in zip(axes,('action_fm','action_mae','auxiliary'),('Action FM','Action MAE','Raw alignment KL')):
        for name,color,text in (('joint_current_kv','#999999','Weight 0.001'),('new','#3879bb','Weight 0.01')):
            selected = values if name == 'new' else [r for r in old_rows if r['arm'] == name]
            ax.plot([int(r['step']) for r in selected],[float(r[key]) for r in selected],'.-',label=text,color=color)
        control = old['matched_native15k_validation'][key]
        ax.scatter([15000],[control],marker='x',c='black',label='No added K/V loss')
        ax.set(xlabel='Total optimizer step',ylabel=label)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(out/('validation_metrics.'+ext),dpi=180)
    plt.close(fig)
    report = dict(cpu_job=os.environ['SLURM_JOB_ID'], status='completed',
                  plan=p['identity_sha256'], logged_full_5000_update_sequence_complete=True,
                  actual_validation_steps=[r['step'] for r in values], validation=values,
                  prior_learning_summary=old_pointer, prior_learning_summary_sha256=old_pointer['summary_sha256'],
                  matched_native15k_validation=old['matched_native15k_validation'],
                  costs=costs(), new_optimizer_updates=0, new_rollouts=0)
    write(out/'summary.json', report)
    lines = ['# 固定权重0.01：实际完整学习记录', '',
             '全部5000次新增更新已保存审核。验证动作142窗口/71episodes；辅助KL仅20窗口/10episodes。固定15k终点，没有按开发成绩选checkpoint。', '',
             '| Step | Action FM | Action MAE | Raw alignment KL |','|---:|---:|---:|---:|']
    lines += [f"| {r['step']} | {r['action_fm']:.9f} | {r['action_mae']:.9f} | {r['auxiliary']:.9f} |" for r in values]
    lines += ['', '原始点全部保留；训练图滚动均值仅辅助展示。数值拟合和离线改善均不能替代闭环结果。此处不凭五个点自动宣布收敛，也不启动更多步数。', '',
              '[训练曲线](training_losses.png) · [验证对照](validation_metrics.png) · [原始记录与实际GPU成本](summary.json)。','']
    (out/'learning_progress.md').write_text('\n'.join(lines))
    write(BASE/'learning_review/LATEST.json',dict(path=str(out),cpu_job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(out/'summary.json')))


def results():
    p, verified = admitted_endpoint()
    from .development import ARM
    from native_kv_alignment_followup.results_review import verify_counts
    from v94_parallel_predictive_evaluation.result_audit.audit import paired
    from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
    r = read(BASE/'development/summary.json')
    ep = read(BASE/'development/plan.json')
    assert r['plan'] == ep['identity_sha256'] and ep['point']['receipt'] == verified['result']['checkpoint']
    assert r['new_scored_rollouts'] == r['baseline_rollouts_reused'] == 140
    assert len(r['rows']) == len({(x['arm'],x['case_id']) for x in r['rows']}) == 280
    for path, value in r['proof_sources'].items():
        assert sha(path) == value, path
    prior = read(PREVIOUS/'development/summary.json')
    verify_counts(prior)
    old = [x for x in prior['rows'] if x['arm'] == 'joint_current_kv']
    new = [x for x in r['rows'] if x['arm'] == ARM]
    assert len(new) == len(old) == 140
    assert [x['case_id'] for x in new] == [x['case_id'] for x in old] == ep['cases']
    assert all(x['protocol_sha256'] == ep['protocol'] and x['checkpoint_sha256'] == ep['point']['receipt']['sha256'] for x in new)
    comparisons = {}
    for group in GROUPS:
        select = lambda row: row['suite'] == 'plus' if group == 'OOD' else row['category'] == group
        selected = [x for x in old+new if select(x)]
        n = 20 if group == 'Clean' else 120 if group == 'OOD' else 40
        assert len(selected) == n*2
        m = paired(selected,'joint_current_kv',ARM)
        assert m['cases'] == n
        comparisons[group] = dict(**m,
            successes={name:sum(x['success'] for x in selected if x['arm'] == name) for name in ('joint_current_kv',ARM)},
            task_cluster_95pp=cluster_interval(selected,'joint_current_kv',ARM))
    out = BASE/'results_review'/('CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir(parents=True)
    table(out/'paired_low_and_high_weight.csv',old+new,
          ['case_id','arm','suite','category','task_index','success','steps','checkpoint_sha256','protocol_sha256','source'])
    write(out/'summary.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],metrics=r['metrics'],
          versus_parent=r['versus_parent'],versus_weight_0001=comparisons,
          prior_summary_sha256=sha(PREVIOUS/'development/summary.json'),new_summary_sha256=sha(BASE/'development/summary.json'),
          newly_executed_candidate_rollouts=140,reused_control_rollouts_per_policy=140,
          scope='One seed, exposed development subset, not full LIBERO-Plus or unseen final'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,ax=plt.subplots(figsize=(9,3.8))
    x=np.arange(len(GROUPS))
    for offset,name,color,text in ((-.28,'contact_native_15k','#999999','No added K/V loss'),
            (0,'joint_current_kv','#a9c9e6','Weight 0.001'),(.28,ARM,'#3879bb','Weight 0.01')):
        metrics = prior['metrics'] if name == 'joint_current_kv' else r['metrics']
        numbers = [100*metrics[g]['successes'][name]/metrics[g]['cases'] for g in GROUPS]
        bars=ax.bar(x+offset,numbers,width=.27,color=color,label=text)
        ax.bar_label(bars,labels=[f'{n:.1f}' for n in numbers],fontsize=8,padding=2)
    ax.set(xticks=x,xticklabels=LABELS,ylim=(0,112),ylabel='Success rate (%)')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=8)
    fig.tight_layout()
    for ext in ('png','svg'):
        fig.savefig(out/('success_rates.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    lines=['# 单因素权重检查：完整开发评测','',
           '固定15k终点，一个训练seed；只用clean LIBERO-10后训练。140条候选为新增，原0.001和无新增对齐的控制结果复用，不能重复计为新seed。旧Plus开发集已暴露，不是未见正式测试。','',
           '| 场景 | 无新增KV | 权重0.001 | 权重0.01 |','|---|---:|---:|---:|']
    for group,label in zip(GROUPS,LABELS):
        n=r['metrics'][group]['cases']
        counts=[r['metrics'][group]['successes']['contact_native_15k'],
                prior['metrics'][group]['successes']['joint_current_kv'],r['metrics'][group]['successes'][ARM]]
        lines.append('| '+label+' | '+' | '.join(f'{100*v/n:.1f}% ({v}/{n})' for v in counts)+' |')
    for group in ('Clean','OOD'):
        m=comparisons[group]
        lines += ['',f"相对0.001，{group}新增成功{len(m['wins'])}例、失去成功{len(m['losses'])}例，净差{m['net_percentage_points']:+.2f}pp。",
                  '新增成功：'+(', '.join(m['wins']) or '无')+'。','失去成功：'+(', '.join(m['losses']) or '无')+'。']
    lines += ['', '只改变辅助损失固定权重0.001→0.01，保留同一10k初始化和完整AdamW、5000次同序样本/噪声、教师、层、原生784-token和动作DiT。未来RGB仅用于原有视频训练loss；执行不使用教师。原发布C0见过libero_all。', '',
              '训练目标的拟合不能当作控制收益。本轮只检验这个权重因素，不追溯成全部既有方法的单一loss因果解释，也不从本子集声称普遍显著性。', '',
              '[成功率图](success_rates.png) · [逐例配对](paired_low_and_high_weight.csv) · [完整指标与来源哈希](summary.json)。','']
    (out/'findings.md').write_text('\n'.join(lines))
    write(BASE/'results_review/LATEST.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],status='completed',
          path=str(out),summary_sha256=sha(out/'summary.json')))


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('curves','results','state'))
    stage=parser.parse_args().stage
    if stage == 'state':
        from .final_state_audit import main as inspect
        inspect()
    else:
        {'curves':curves,'results':results}[stage]()


if __name__=='__main__':
    main()
