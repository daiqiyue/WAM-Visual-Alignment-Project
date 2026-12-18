from joint import *
import paper_full as m
from pathlib import Path
def talk(z):
    if float(z['lo'])>0:return '在这批开发案例中有正向信号'
    if float(z['hi'])<0:return '在这批开发案例中对照更好'
    return '这批开发案例不足以确认有净收益'
def main():
    check()
    for a in ['all_checks','revised_layout','response','systems','transmission','local_check','overview','explorer','v184_verified','v184_plot','sequence_check','within_check']:confirm(a+'.json')
    m.setup()
    e=m.E;n=m.N;q=m.Q;w=m.T;s=m.S
    t=load0('all_checks.json')
    assert t['executions']==288
    rows=data('all_trials.csv')
    b=e['edited','B-L'];bn=e['edited','B-N']
    main=m.R['all','B']
    def tr(v,title):
        row=n[v]
        def fmt(k):return f"{int(row[k])}/{int(row['n'])}（{100*int(row[k])/int(row['n']):.1f}%）"
        return '| '+' | '.join([title]+[fmt(k)for k in 'NALCB'])+' |'
    def compare(k):
        d=e['edited','B-'+k]
        return f"| B − {k} | {d['wins']} | {d['losses']} | {m.ci(d)} | {m.ci(e['extra','B-'+k])} |"
    def names(a,win):
        v=[p['case'] for p in data('discordant.csv')if p['view']!='Clean'and p['contrast']=='B-'+a and int(p['delta'])==win]
        return '、'.join('`'+x+'`'for x in v)or'无'
    stages=w['B-raw','wrist','all']
    direct=w['B-raw','direct','all']
    prop=w['B-raw','command','all']
    common=w['B-L','wrist','all']
    support=q['approach','B','all']
    entries=[r for r in data('within_block.csv')if r['arm']=='guided']
    peak=np.mean([float(r['peak'])for r in entries])
    join={(r['view'],r['contrast'],r['policy']):r for r in data('systems.csv')}
    frames=data('response.csv')
    no_guide=[x['case']for x in data('all_pairs.csv')if x['first_k']=='']
    z=data('sequence.csv')[0];zz=m.R['edited','B'];nn=m.R['edited','N']
    confirm('actor_readback.json')
    first={x['comparison']:x for x in data('actor_readback.csv')if x['view']=='edited'}
    for k,r0 in first.items():
        other=k[-1];s0=e['edited',k]
        assert r0['B']==n['edited']['B']and r0['control']==n['edited'][other]
        assert r0['wins']==s0['wins']and r0['losses']==s0['losses']
    changed=48-int(first['B-N']['identical'])
    decision='把相同位置修正移到最后一次更新，单独验证它对完整任务的作用。'
    r=f"""# 物体位置监督能否改变 Cosmos 的实际控制？

**结论**　通过视频策略倒数第二次去噪来修正动作，绝大部分修正会被最后一次更新抵消。旧开发集的 48 个扰动案例中，物体组完成 {n['edited']['B']} 次，投影对照完成 {n['edited']['L']} 次，原策略完成 {n['edited']['N']} 次。物体组对投影对照少成功两例，对原策略一胜一负，未观察到净收益。

[英文论文草稿](object_supervision.pdf) · [交互式逐例对比](cases.html) · [完整结果](all_pairs.csv) · [方案](protocol.md) · [复算步骤](verification.md) · [数值包](evidence.zip) · [计算用量](compute.json)

![相同起点的对照和动作干预](overview.png)

## 为什么需要测两种控制器

拿杯子时，人的手可以从不同角度靠近。只学人的手腕位置，也会学到示范者选择抓法的差异。我们用同一批图像和同样大小的预测器改学物体或目的地相对平均位置的移动，再加回训练中手腕与目标通常相差的距离。真实物体坐标只参与构造训练标签。执行时读两张初始相机图、任务编号、已知相机标定和自身姿态。B 的预测会偏离 A 的方向。把 B 投影到 A 的方向上得到 L，就能单独检查这部分横向信息。

[上轮阶段控制器](../phase_policy_20261215/README.md)用 186 条 clean 示范，按抓放阶段建立每个任务的平均运动。其运动目标从头到尾都跟着预测位置走。在六个任务的自建单项扰动中，B 完成 2,150/2,304，L 完成 1,995/2,304，差 6.73 个百分点。另 384 个新起点的自建复合扰动中，两份不重叠训练集的平均方向收益为 8.72 点，95% 区间 [5.99, 11.33]。减去 clean 收益后为 3.26 点 [0.26, 6.25]，删去不同任务后结论会变。这些结果来自自建场景。它们既不能代替正式 LIBERO-Plus 成绩，也没有证明视频策略提高了同样多。

这次用冻结的 v184 10k，保留原动作头的八路 784-token 输入，其中有未来噪声位置。发布初始化见过 libero_all，项目训练仅用 clean LIBERO-10。图像位置预测仍然来自 186 条训练示范。每八步用视频策略的暂定动作估计手腕将到哪里。上一条命令保持张爪且距离训练平均抓取点不足 100 毫米时，在第三次动作更新里加入平面修正。最后一次更新不改。原策略负责高度、旋转和夹爪，它们仍可能因最后一次联合去噪而变化。只有两个抓取点参与引导，放置点没有参与。没有新训练，也没有调整修正倍率。

## 真实闭环

N 是已存档的原始 v184。A 从示范手腕预测。L 只保留 B 沿 A 方向的分量。C 沿 A 所在直线走，保持 B 的目标位移长度，符号取更接近 B 的一侧。B 采用完整物体预测。L 和 C 都需要两个预测，适合做机理对照。C 约束的是目标长度，实际手腕路程仍可不同。

| 画面 | N 原策略 | A 手腕 | L 投影 | C 等长 | B 物体 |
|---|---:|---:|---:|---:|---:|
{tr('clean','Clean')}
{tr('light','灯光')}
{tr('texture','背景纹理')}
{tr('edited','扰动合计')}

| 48 个扰动输入 | B 单独赢 | B 单独输 | 净差和 95% 区间，百分点 | 净差扣除 clean 后 |
|---|---:|---:|---:|---:|
{compare('L')}
{compare('C')}
{compare('A')}
{compare('N')}

与原策略相比，物体组在 48 个扰动输入中有 {changed} 条完整指令序列发生变化。[第一次改动的记录](first_change.csv)按案例列出了首次分歧步和动作差异。主比较 B − L。B 成功而 L 失败的案例为 {names('L',1)}。反向为 {names('L',-1)}。B 成功而原策略失败的案例为 {names('N',1)}。反向为 {names('N',-1)}。[所有翻转](discordant.csv)均可复核。

这 72 个输入只覆盖已暴露开发集中的六项双搬运任务。每项四个物理起点，每个起点各有 clean、灯光和背景纹理版本。没有传感器扰动。按任务对起点做两万次配对重采样，保留同一起点的全部外观和策略。区间只适用于这六项任务和固定模型。没有翻转时，经验重采样区间可能为零，不能据此证明等效。32-token 策略、早期 v3 final 和保留的 306 条案例均未用来扩充样本。

在完全相同的 48 个扰动输入上，阶段控制器的 B − L 为 {m.ci(join['edited','B-L','phase'])} 个百分点，本次视频策略为 {m.ci(b)}。二者差值按同一物理起点配对为 {m.ci(join['edited','B-L','difference'])}。这是补充分析。两个系统在反馈、视觉输入、放置引导和动作时长等方面都有不同。无法把系统差值归给最后一次去噪。

## 修正消失在哪里

![对相同观测发出四个方向的固定修正](response.png)

**先看动作指令。** 固定 42 条 clean 验证示范，每条取初始时刻和第一次闭爪前八步，向 ±X、±Y 各请求 5 毫米。保持同一状态、视觉条件、噪声与执行精度。进入第四次更新时平均仍有 5.001 毫米，最后一步减去的速度变化折算约 5.002 毫米。两个数是向量长度的平均值，不能相减来算余量。最终动作的等效变化仅 0.066 毫米，为请求长度的 1.33%。同样的改变放在最后一步则保留 5.001 毫米。共检查 10,752 个干预后平面坐标，零裁剪。这些是用训练得到的响应模型换算出的数值。

全部八条平面命令合起来，变化的均方根为请求的 {100*float(z['xy_ratio']):.2f}% [3.42%, 3.68%]。初始帧与接近抓取帧的平均有符号增益分别约 +0.47% 与 −0.47%。二者方向相反，但分开计算的响应幅度也都很小。完整推导与限制见[最后一步的公式](mechanism.md)。没有用这个有限差分来估计完整网络的雅可比矩阵。

**再看物理手腕。** {common['available']}/72 个输入能在相同历史的首次引导处做局部对照。没有触发引导的 {len(no_guide)} 个输入都来自背景纹理组，均纳入完整评分。首次干预的 B − L 请求差平均 {m.f(common,'requested_mm',3)} 毫米，实际手腕差为 {m.f(common,'realized_mm',3)} 毫米。零请求计零。

另外选取 B 在首次闭爪前引导最强的完整八步，在 {stages['available']}/72 个有此动作段的输入上，平均请求 {m.f(stages,'requested_mm',3)} 毫米，最终指令等效变化 {m.f(prop,'realized_mm',3)} 毫米。与同状态不加引导相比，实际手腕在八步中最大偏移平均 {peak:.3f} 毫米，终点偏移平均 {m.f(stages,'realized_mm',3)} 毫米。直接把同一修正加到原动作上，终点偏移平均 {m.f(direct,'realized_mm',3)} 毫米。沿请求方向的投影系数分别为 {m.gain(stages)} 和 {m.gain(direct)}。这里用实际轨迹回看选段。这个局部对照直接改动解码后的命令，和在第四步调整速度的离线对照分别计算。它只执行了局部八步，尚无对应的完整任务成功率。

**最后看控制。** B 在 {main['blocks']} 次重规划中有 {main['guided']} 次触发，{main['entered']} 次改变了最后一步的输入。与相同状态原动作比较，执行的夹爪决定改变 {main['grip_flips']} 次。48 个扰动案例中，按首次闭爪后八步内双指接触和 32 步内任一相关物体升高超过 25 毫米计，B 分别为 {zz['touch']}、{zz['lift']}，N 为 {nn['touch']}、{nn['lift']}。这两项只描述早期事件，无法判定每次失败的原因。

## 原生 784-token 配对续训，单独复核

[授权记录](../../native_kv_alignment_followup/authorization.json)对应的两臂从同一个 v184 10k 和 AdamW 出发。16 步冷恢复、下一步更新和实际动作检查均通过。无新增对齐组通过 17 步前缀核验后复用了原 15k 终点。V-JEPA 2 用 0.001 权重监督当前视角的键值关系。两组 5,000 次更新的窗口标识完全相同，覆盖 308 条 clean 示范、4,880 个不同窗口。旧对照每四步记录一个零权重的接触读数，梯度关闭。它不参与训练。此处仅复核现有记录。

![同序损失与开发成功率](v184.png)

原生对照与对齐组分别为 clean 20/20、20/20，灯光 34/40、35/40，纹理 12/40、11/40，传感器 20/40、19/40。合计 OOD 66/120、65/120，四胜五负，净差 −0.83 个百分点。使用十项任务的另一份开发清单，不与六任务的位置引导混算。[逐步训练记录](v184_updates.csv) · [案例](v184_pairs.csv) · [原实验结论](../../native_kv_alignment_followup/current_result.md)。

## 证据范围与下一项决定

本轮 H100 分配共 9,414 秒（约 2.62 GPU 小时），含失败尝试 679 秒和固定幅度测试 182 秒。旧训练与此前的阶段控制器开销不在其中。本次 288 条新执行均独立重放，核对了 {t['steps']:,} 个动作、{t['blocks']:,} 次重规划、终态和任务谓词。另有 72 条存档原策略记录。基础设施失败没有计作策略失败。使用个人目录保存结果，没有写入共享卷，没有修改旧实验。以上论文仍是研究草稿。旧开发集和模拟实验无法保证录用或奖项。

**只建议检验一个改动。** {decision}保持同样的门控、模型和输入顺序，预先固定 B − L 与 B − N，先在旧开发集验证。无漂移的示范上，引导曾把等效误差从 6.82 增至 7.34 毫米，所以必须考察净得失，不能因局部位移变大就扩大测试。此次没有执行这一新策略，也没有消耗保留集。
"""
    put('findings.md',r)
    print('PASS Chinese findings',len(r))
if __name__=='__main__':main()
