"""Join physical validation and direct results, distinguishing local geometry from control."""
import csv,json
from pathlib import Path
from hashlib import sha256
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return sha256(p.read_bytes()).hexdigest()

def summarize():
    j=read(HERE/'jobs.json');clean=HERE/f"CPU_{j['clean']}";phys=HERE/f"measure_{j['direct_measurement']}";dev=HERE/'results'
    c=read(clean/'verified.json');d=read(dev/'verified.json');m=read(phys/'verified.json')
    assert sha(dev/'cases.csv')==d['cases'] and sha(clean/'paired_releases.csv')==c['pairs_sha256']
    rows=[v for t in range(10) for v in read(phys/f'task_{t}/records.json')]
    assert len(rows)==80
    b=read(HERE/f"bank_{j['bank']}"/'verified.json')
    text=['# 松爪前的落点修正','',
        f"使用 308 条 clean 训练示范中的 {b['donors']} 条作为带松爪标注的来源，共 {b['events']} 个已成功放置的事件。每次开局使用相同的 DINOv2 视觉位置和同一条参考示范。接近示范松爪时刻时，可部署版本只修正水平方向的手部动作。真实相对位置版本只在 clean 物理诊断中运行。",'',
        '| 独立 clean 示范开局 | 做完整项任务 | 实际改变动作 | 匹配松爪时的水平误差 | 松爪后 16 步已放好 |','|---|---:|---:|---:|---:|']
    names={'base':'原视觉轨迹控制器','anchor':'视觉目标位置修正','oracle':'真实相对位置修正（仅诊断）'}
    for a,n in names.items():
        s=c['scores'][a]
        text.append(f"| {n} | {s['whole']}/70 | {s['changed_actions']}/70 | {s['matched_mean_xy_error_cm']:.2f} cm（{c['matched_releases']} 次） | {s['placed_at16_paired']}/{c['matched_at16']} |")
    text+=['','每次误差按物体相对目标的水平位置与 clean 来源示范在对应松爪时刻的差距计算。物体接触几何、朝向和任务的其他步骤也会影响最终结果。各组若在某事件前已终止，该事件从配对局部指标中排除；所有开局均计入任务成功率。','',
        '| 直接开发评测 | 原生 v184 | 原视觉轨迹控制器 | 加松爪前修正 | 改变整条动作的案例 |','|---|---:|---:|---:|---:|']
    for cat,s in d['scores'].items():
        text.append('| '+' | '.join([cat]+[f"{s[a]}/{s['n']}" for a in ('native','base','anchor','different')])+' |')
    for cat in ('Clean','OOD'):
        s=d['scores'][cat]
        text.append(f"\n{cat} 对同结构控制器，新增成功 {len(s['gains'])} 例，失去 {len(s['losses'])} 例。新增为 {', '.join(s['gains']) or '无'}。失去为 {', '.join(s['losses']) or '无'}。")
    text.extend(['','直接开发案例每个任务一个物理初态，分 clean、光照、背景纹理和传感器噪声。每个条件最多 520 步，示范轨迹结束后可由原生策略接管。复用既有同开局控制组，40 个修正策略案例全部重新执行。','',
        '| 开发几何重放 | 配对松爪 | 原误差 | 修正误差 | 原已放置 / 16 步可测 | 修正已放置 / 16 步可测 |','|---|---:|---:|---:|---:|---:|'])
    for cat in ('Clean','OOD'):
        s=m['categories'][cat];u=s['base'];v=s['anchor']
        text.append(f"| {cat} | {s['matched_release']} | {u['error_cm']:.2f} cm | {v['error_cm']:.2f} cm | {u['placed16']}/{s['matched_plus16']} | {v['placed16']}/{s['matched_plus16']} |")
    text+=['','首次直接开局中两例历史 clean 失败的复核如下。','']
    for cid in ('clean_t04_i07','clean_t09_i07'):
        for r in rows:
            if r['case']==cid:
                text.append(f"- {cid}，{names[r['arm']]}，最终成功 {r['success']}，末端未满足 {r['remaining']}。")
    text+=['','仅当三项已锁定的直接成绩条件均通过时才扩大案例。本轮扩展判定为 '+str(d['expand'])+'。真实相对位置对诊断门槛的判定为 '+str(c['moving_object_fit_eligible'])+'。','',
        '[完整 clean 配对](CPU_'+str(j['clean'])+'/verified.json) · [直接逐例结果](results/cases.csv) · [开发落点重放](measure_'+str(j['direct_measurement'])+'/verified.json) · [实验协议](protocol.md)']
    contact=HERE/f"contact_{j['baseline_contact']}"
    probe=read(contact/'verified.json');assert probe['valid_starts']==70 and probe['events']==55
    text+=['','## 放置失败前，手和物体在哪里','',
        '原控制器在 55 个实际到达的松爪点中，有 42 个可在 16 步后读取目标状态。其余 13 个在该观察时刻前已终止。以下按事件分组，手部和物体误差均取第一次松爪前修正本应执行的时刻。','',
        '| 16 步后 | 事件 | 修正开始时物体相对位置误差中位数 | 同时刻手部跟踪误差中位数 | 前 24 步无连续三步双指接触 |','|---|---:|---:|---:|---:|']
    for a,label in [('placed','放置完成'),('unplaced','尚未完成')]:
        row=probe['outcomes'][a]
        text.append(f"| {label} | {row['n']} | {row['median_entry_object_error_cm']:.2f} cm | {row['median_entry_hand_error_cm']:.2f} cm | {row['no_sustained_bilateral']}/{row['n']} |")
    text+=['','物体相对位置误差在失败组较大，而手部跟踪误差没有相同趋势。十次未放好中，六次在前 24 步出现过持续双指接触。手部偏差或缺少接触都不能单独解释全部失败。按预设判定，本轮保留原全场景视觉控制器，不扩大这版末段修正，也不训练新的动态物体估计器。','',
           '[逐松爪点接触与误差](contact_'+str(j['baseline_contact'])+'/events.csv) · [各次实际动作核对](results/paired_commands.csv)']
    alloc=list(csv.DictReader((HERE/'allocation.psv').open(),delimiter='|'))
    gpu=sum(int(row['ElapsedRaw']) for row in alloc if 'gres/gpu:h100=1' in row['AllocTRES'])
    archive=read(HERE/'shared_receipt.json')
    assert archive['after']<400_000_000_000 and all(Path(k).is_symlink() and sha(Path(k))==h for k,h in archive['files'].items())
    text+=['',f"本轮分配 {gpu/3600:.3f} H100 小时，含背景分片初次在首帧校验时停止的 119 秒。该次没有执行策略动作，换回此前逐例通过的节点后，原锁定 10 个背景开局全部完成。团队共享目录归档后实占 {archive['after']:,} 字节。",'','[失败与恢复记录](recovery.md) · [Slurm 用量](allocation.psv) · [数值归档](shared_receipt.json)']
    (HERE/'findings.md').write_text('\n'.join(text)+'\n')
    print(c['scores'],d['scores'],m['categories']['OOD'])
if __name__=='__main__':summarize()
