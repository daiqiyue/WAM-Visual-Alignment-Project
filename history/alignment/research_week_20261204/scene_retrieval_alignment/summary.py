"""Join the pinned training, held-out demonstration and direct control records."""
import csv
import json
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return sha256(p.read_bytes()).hexdigest()
def main():
    jobs=read(HERE/'jobs.json');fit=HERE/('GPU_'+str(jobs['fit']))
    clean=HERE/('CPU_'+str(jobs['clean_validation']))
    measurement=HERE/('measure_'+str(jobs['post_evaluation_measurement']))
    fdata=read(fit/'verified.json');p=fit/'rank_parameters.json';assert sha(p)==fdata['assets'][str(p)]
    cs=read(clean/'verified.json');assert sha(clean/'cases.csv')==cs['cases_sha256']
    ds=read(HERE/'results/verified.json');assert sha(HERE/'results/cases.csv')==ds['rows']
    ms=read(measurement/'verified.json');assert sha(measurement/'cases.csv')==ms['cases']
    params=read(p);arms=('base','rank','shuffled');names=['原视觉检索','正确排序监督','错配排序监督']
    report=['# 视觉检索能否让机器人做完整项任务？','',
            '机器人在开局用两台相机的 DINOv2 特征估计任务物体的位置，从同一任务的 clean 训练示范中选一条，执行时以视觉位置和当前手部位置修正轨迹。本次只训练选择示范的两个系数。所有组共享同一份动作控制器、路径修正和动作采样协议。','',
            '训练只用 308 条 clean 示范，用四折交叉拟合获得训练查询的图像预测。正确监督鼓励图像选出的示范顺序接近真实初始物体布局定义的顺序。错配对照在任务内循环移动监督布局。独立的 70 个 clean 示范开局和直接评测的 40 个开发开局均未参与拟合。','',
            '| 选择器 | clean 示范开局成功 | 与真实布局选择一致 | 相对原选择器换示范 | 成功增加 / 失去 |',
            '|---|---:|---:|---:|---:|']
    for a,label in zip(arms,names):
        s=cs['arms'][a]
        report.append(f"| {label} | {s['success']}/70 | {s['teacher_agreement']}/70 | {s['changed']}/70 | {len(s['wins'])} / {len(s['losses'])} |")
    report+=['','独立 clean 示范重放在选中轨迹的终点停止。下面的直接环境评测允许原生 v184 在轨迹结束后接管，直到成功或 520 步。每个任务在不同视觉条件下复用编号 7 的开局。','',
             '| 开发场景 | 原生 v184 | 原视觉检索 | 正确排序监督 | 错配排序监督 |','|---|---:|---:|---:|---:|']
    for cat,s in ds['scores'].items():
        report.append('| '+' | '.join([cat]+[f"{s[a]}/{s['n']}" for a in ('native',*arms)])+' |')
    q=ds['pairs']['OOD']
    for a in ('base','native','shuffled'):
        report.append(f"\n30 个 OOD 开局上，正确排序相对 {a} 新增成功 {len(q[a]['won'])} 例，失去 {len(q[a]['lost'])} 例。")
    report+=['','| 场景 | 可变目标数 | 视觉位置误差（cm） | 训练均值误差（cm） | 排序改变示范 | 排序与原选择器动作完全一致 |','|---|---:|---:|---:|---:|---:|']
    for cat,s in ms['summary'].items():
        v=s['selection']['rank']
        report.append(f"| {cat} | {s['variable_landmarks']} | {s['error_cm']:.2f} | {s['prior_error_cm']:.2f} | {v['changed']}/{s['cases']} | {v['identical_actions']}/{s['cases']} |")
    d=ds['scores'];go=(d['Clean']['rank']>=9 and d['OOD']['rank']>=21 and all(d['OOD']['rank']>d['OOD'][a] for a in ('base','native','shuffled')))
    report+=['','本次为单次拟合、10 个任务的已暴露开发子集。模拟器真值仅用于训练示范的监督，以及冻结策略完成评测后的归因。开发案例不进入训练。','',
        ('达到预设扩展条件，可使用事先锁定的额外开发案例。' if go else '未达到预设扩展条件。保留逐例结果，本配置停止扩大开发评测。'),'',
        '[训练参数](GPU_'+str(jobs['fit'])+'/rank_parameters.json) · [clean 逐例结果](CPU_'+str(jobs['clean_validation'])+'/cases.csv) · [开发逐例结果](results/cases.csv) · [事后定位核验](measure_'+str(jobs['post_evaluation_measurement'])+'/verified.json)']
    from .paired_appearance import appearance
    appearance_stats=appearance(HERE)
    report.extend(['','## 同物理开局的图像扰动','',
        '| 相对同任务 clean 开局 | 换示范 | 可变目标估计位置的平均移动（cm） | clean 成功转失败 | clean 失败转成功 |',
        '|---|---:|---:|---:|---:|'])
    for cat,v in appearance_stats.items():
        report.append(f"| {cat} | {v['donor_changed']}/{v['matched_starts']} | {v['mean_shift_cm']:.2f} | {v['lost_success']} | {v['gained_success']} |")
    report.extend(['','同任务四个场景的初始物理状态逐字节一致。位置和示范编号变化只描述受扰图像输入后的差别，单独一项无法解释后续控制结果。','',
                   '[按任务和扰动配对](results/appearance_pairs.csv)'])
    hold=HERE/('heldout_'+str(jobs['clean_rank_diagnostic']))
    hd=read(hold/'heldout_rank.json');assert hd['rows']==sha(hold/'heldout_rank.csv')
    hs=hd['summary']
    alt_dir=HERE.parent/'scene_transfer_target/CPU_7559447'
    if (alt_dir/'verified.json').exists():
        alt=read(alt_dir/'verified.json')
        report.extend(['','## 为什么排序损失和成功率会分开','',
            f"在 70 个独立 clean 示范开局，正确监督将对几何教师的验证交叉熵从 {hs['base']['mean_cross_entropy']:.4f} 降到 {hs['rank']['mean_cross_entropy']:.4f}；排名第一的示范与教师一致的次数仍为 {hs['rank']['agrees']}/70。损失反映了所有候选的概率变化，实际执行只用排第一的候选。",'',
            f"另一项只读 clean 检查复用 {alt['unique_donor_trials']} 条不同的示范转移重放。在有成功和失败两种示范的 {alt['informative_episodes']} 个开局（{alt['informative_tasks']} 个任务，{alt['informative_pairs']} 对）上，按开局等权，专家手部轨迹相似度选对成功示范的比例是 {alt['action_concordance']:.1%}，初始布局距离为 {alt['geometry_concordance']:.1%}。此轨迹指标没有达到事先规定的监督准入条件。",'',
            '[独立 clean 排序指标](heldout_'+str(jobs['clean_rank_diagnostic'])+'/heldout_rank.json) · [轨迹监督诊断](../scene_transfer_target/CPU_7559447/verified.json)'])
    phases=read(HERE/'phases_7559660/verified.json')
    assert phases['replayed']==20 and phases['cases']==sha(HERE/'phases_7559660/cases.csv')
    report.extend(['','## clean 失败发生在哪里',''])
    for v in phases['failed']:
        report.append(f"- {v['case']} 在第 {v['first_grasp']} 步确认抓到 {v['first_object']}。示范在 {v['matched_horizon']} 步结束。接管后到 {v['steps']} 步仍未满足的任务条件为 {v['missing_at_end']}。")
    report.extend(['','动作核对表明正确排序和原视觉检索在这两条 clean 轨迹的全部动作一致。原生 v184 两例均成功。以前的冻结夹具读出在开发录像上已有较多误报。下一项只在 clean 示范上检查放置：对照松爪前后的双相机图像，能否从物体相对盘子的位置变化判断放置是否真正完成。要在独立开局验证误报，再考虑接入纠正动作。','',
        '[20 条 clean 动作重放](phases_7559660/cases.csv) · [按任务重采样的描述性差异区间](results/paired_task_uncertainty.json)'])
    (HERE/'findings.md').write_text('\n'.join(report)+'\n')
    (HERE/'round.json').write_text(json.dumps(dict(expand=go,params=params,scores=d,clean=cs['arms'],report=sha(HERE/'findings.md')),indent=2))
if __name__=='__main__':main()
