"""Build a local, plain-language Chinese report from verified project results."""
import csv
import datetime
import hashlib
import html
import json
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
parts = []


def p(text): parts.append('<p>' + html.escape(text) + '</p>')
def section(n, title): parts.append(f'<h2 id="s{n}">{n}．{html.escape(title)}</h2>')
def sub(title): parts.append('<h3>' + html.escape(title) + '</h3>')
def bullets(items): parts.append('<ul>' + ''.join('<li>' + html.escape(x) + '</li>' for x in items) + '</ul>')
def table(headers, rows):
    parts.append('<div class="table"><table><thead><tr>' + ''.join('<th>' + html.escape(str(x)) + '</th>' for x in headers) + '</tr></thead><tbody>')
    for row in rows: parts.append('<tr>' + ''.join('<td>' + html.escape(str(x)) + '</td>' for x in row) + '</tr>')
    parts.append('</tbody></table></div>')
def link(label, path):
    return '<a href="' + html.escape(str(ROOT / path), quote=True) + '">' + html.escape(label) + '</a>'
def source(label, path): parts.append('<p class="source">证据：' + link(label, path) + '</p>')


def main():
    raw = list(csv.DictReader((ROOT / 'formal_by_seed_v3.csv').open()))
    verified = json.loads((BASE / 'verified_numbers.json').read_text())
    assert len(raw) == 22 and verified['formal_trials'] == 3278
    date = datetime.datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M %Z')
    parts.append('<h1>Cosmos 视觉对齐实验：方法、对照、设置与结果</h1>')
    p('核对日期：' + date + '。本报告描述实际代码和已经完成的结果；未运行项目明确标注，不新增训练、不重跑正式评测。')
    p('先说结论：我们已经证明几种视觉监督能够被模型学到，也能影响动作；但尚未证明它们能稳定、大幅地把视觉扰动下的任务成功率提高到接近正常场景。三 seed 正式实验中，AGRA 有有限正向信号；S-VAM 和 Robust-WAM 没有显示超过各自结构匹配对照的明确额外收益。后续自己的探索也出现过小幅开发集改善，但还不是普遍鲁棒性结论。')
    p('这里不是只有一个“baseline”，也不是把 S-VAM、Robust-WAM、AGRA 依次叠加。不同实验问题需要不同对照：有的控制是否冻结视频模型，有的控制额外模块，有的控制数据增强。先把这些关系分清，数字才有意义。')

    section(1, '我们究竟希望机器人学会什么')
    p('任务本身没有变：例如把杯子放进微波炉、把物体放入篮子、把摩卡壶放上炉子。我们希望灯光、桌面纹理或画面质量变化后，机器人仍能完成同一个任务。目标是保留正常场景能力，同时缩小视觉扰动造成的成功率下降。')
    table(['词语', '人话解释'], [
        ['视频基座 Cosmos', '看当前画面，形成关于场景与可能未来的内部表示。'],
        ['representation / hidden feature', '模型内部描述“看到了什么、可能会发生什么”的一组数字；不是一张可直接看的图片。'],
        ['action expert / action head', '读取包含任务信息的视频表示和机器人状态，输出机械臂与夹爪动作。'],
        ['alignment / 对齐', '训练时额外要求模型内部表示接近某个参考，希望它少受无关视觉变化影响。'],
        ['teacher / 教师', '提供参考表示的模型或分支。教师不是人工标注，也不是绝对正确的真值。'],
        ['clean', '正常场景下的控制成功率。'],
        ['OOD', '本项目中主要指同一组任务的视觉扰动场景；不是所有未知任务的泛化能力。'],
        ['rollout', '让机器人从初始化状态连续执行到成功或达到上限的一整次尝试。']])
    p('一次 rollout 不是一帧图、一次动作，也不是训练中的一个窗口。评测录像是机器人在仿真里真实执行动作的记录；S-VAM 离线生成的未来视频是另一类数据，不能把两者混为一谈。')

    section(2, '所有方法共用的基本系统')
    p('视频基座固定为 Cosmos-Predict2.5-2B，起点优先使用已经适配 LIBERO 的 DiT4DiT 发布 checkpoint，我们把这个公共起点叫 C0。C0 发布前见过 libero_all；我们自己的后训练只使用 LIBERO-10。因此，后训练划分虽然独立，不能声称这些轨迹对发布模型的预训练也是完全未见。')
    parts.append('<div class="flow">当前外部相机 + 腕部相机 + 指令<br>↓<br>Cosmos：当前条件 + 从噪声开始的未来位置<br>↓<br>内部视频表示<br>↓<br>动作专家 + 机器人状态<br>↓<br>接下来 8 个动作 → 执行 → 重新观察</div>')
    p('一个容易误解的地方：动作输入只有当前真实观察，但内部本来就包含未来 latent/token。未来位置从噪声开始，不是偷偷把真实未来图像喂给策略。“current-only”指真实视觉输入只有当前，并不表示没有未来位置。反过来，存在未来 token 也不自动证明模型已经学会了有用的未来动态。')
    p('原始动作路径主要读取 Cosmos 的 H17；代码编号从 0 开始，所以 H17 是第 18 个 block 之后的输出。它同时包含当前和未来位置，而不是只截取当前部分。每次重规划采用一次视频特征前向、再进行原生动作去噪采样；不需要每次先完整生成一段 20 步视频。')
    p('早期正式实验保留发布动作 DiT 的主体，只训练 rank-8 LoRA 和相应新增模块。LoRA 可以理解为在大模型旁边训练一小组修正量，原来的大部分权重不动。各方法都有自己的动作适配参数；不是把不同视频模型接到同一个未经适配的固定动作头上。')
    p('也不是每保存一个视频 checkpoint 就必须重新从零训练动作头。联合训练中的 checkpoint 已包含当时的视频适配与动作适配；只有换了一套已经不匹配的表示系统，才需要重新建立相应动作适配的公平比较。')
    source('实际未来 token 与动作接口', 'alignment/v3/runtime.py')

    section(3, '哪些叫 baseline，哪些是论文改编，哪些是我们的探索')
    p('Baseline 是实验中的角色，不是“外部代码”的同义词。一个由我们写出的无对齐对照，也可以是 baseline。S-VAM、Robust-WAM 和 AGRA 是已有研究思想，我们这里运行的是 Cosmos/DiT4DiT 改编版，不能宣称完整复现原论文，也不能把论文思想称为我们原创。')
    table(['设置', '归属与作用', '主要回答的问题'], [
        ['原始 DiT4DiT / C0', '发布模型，最基础参考', '完全不做我们的后训练，原来能做到什么？'],
        ['继续训练 baseline', '我们建立的无视觉对齐对照', '多做同样预算的动作/视频训练，本身会怎样？'],
        ['冻结视频 baseline', '我们建立的冻结范围对照', '只适配动作、冻结视频，是否已经足够？'],
        ['S-VAM 同结构无蒸馏对照', '与 S-VAM 成对的 baseline', '收益来自学会生成教师目标，还是仅来自多了一套结构？'],
        ['Robust-WAM query 对照', '与 Robust-WAM 成对的 baseline', '收益来自未来教师监督，还是仅来自加了 queries？'],
        ['S-VAM / Robust-WAM / AGRA', '论文思想的 Cosmos 改编', '这些视觉表示监督在当前基座上是否带来额外控制收益？'],
        ['多层读取 + DINOv2 / Theia', '后续由我们组织的架构/教师探索', '动作直接读多个视频层、换对齐教师是否更有效？'],
        ['同增强无对齐', '后续新方法的关键 baseline', '只给同样的数据增强，能带来多少效果？'],
        ['memory 一致性', '我们在本项目中的探索配方', '干净图和扰动图的动作输入表示能否保持接近？'],
        ['动作视觉读出一致性', '我们进一步设计的探索配方', '直接约束动作模块实际读出的视觉更新，是否更有用？'],
        ['梯度校准版 v13', '同一配方的单因素后续消融', '不同对齐空间的梯度强度差异是否影响结果？目前未训练。']])

    section(4, '三种论文方法在当前项目里具体怎么做')
    sub('4.1 S-VAM：把完整视频生成学到的视觉目标，压缩成轻量预测分支')
    p('直观想法是：完整生成未来视频比较贵，能否只做一次视频前向，就得到接近“看过完整生成视频”的语义和几何表示，供动作模块使用？')
    bullets([
        '先从当前观察和固定初始噪声出发，取得第一步隐藏特征；随后沿同一噪声、同一采样配置继续，生成完整未来视频。',
        '用冻结 DINOv2 提取生成视频的语义目标，用 Depth Anything 3 提取几何目标。这里是模型生成的未来，不是真实示范未来。',
        '训练两个轻量 decoupler：把一步隐藏特征和当前观察参考特征，映射成预测的当前/未来语义与几何表示。',
        '训练动作策略时，冻结视频模型与已经训练好的 decoupler；训练融合模块和动作 LoRA，让动作模块读取原视频特征及预测表示。'])
    p('实际蒸馏是 8,000 次优化器更新，两分支同时更新；batch=1、无梯度累积、学习率 1e-4。训练目标为 300 段生成片段，来自 271 条训练 episode；验证目标为 30 段，来自 10 条独立验证 episode。每个正式动作模型随后训练 5,000 步。重复使用这些目标不是增加了新的独立示范。')
    p('S-VAM 的直接对照保留同样的 decoder、融合和动作适配结构，也冻结相同部分，但 decoder 没经过蒸馏。这能检验“学到教师目标”本身是否带来额外收益。它还要与冻结视频 baseline 对照，因为冻结范围不同本身就可能影响成绩。')
    p('推理时不再生成完整教师视频，但当前观察的 DINOv2/DA3 参考仍在线运行，不能把 S-VAM 说成完全没有教师成本。我们的 Cosmos token、轻量解码器和融合结构与原论文不完全一致，因此结论只针对这个改编。')
    sub('4.2 Robust-WAM：在动作流里放入专门询问未来的 queries')
    p('可以把 query 理解成一个可学习的“提问位置”：未来某一时刻、某个相机里，场景应当是什么样？本项目放入 8 个 query，对应 4 个未来时刻 × 2 个相机。它们进入动作 DiT，与动作 token 交换信息，也读取视频表示。')
    p('训练时，用冻结 DINOv3 从真实未来帧提取整张图的 CLS 特征，要求 query 经过小预测头后接近这些特征。真实未来只用于计算 loss，不成为 query 输入。query 的时间位置按对应动作时刻编码，原动作的位置编号保持不变。')
    p('动作训练 5,000 步，学习动作/视频 LoRA、queries 和辅助预测头；推理保留 queries，移除只用于监督的 DINOv3 与预测头。直接 baseline 也有同样的 queries，它们仍能通过动作 loss 学习，只是不加未来表示监督。')
    p('因此，“Robust-WAM 比普通模型好”还不能说明教师监督有用；更关键的是，它是否比同 query、无对齐的控制好。')
    sub('4.3 AGRA：把动作所依赖的视频内部表示拉近视觉教师')
    p('AGRA 的改编更直接：取视频前向的中间表示，加一个小 projector，把每个空间小区域的表示对齐到冻结 DINOv2 的 patch 特征。动作 loss、视频 loss 和对齐 loss 一起训练；视频 LoRA 必须被对齐梯度更新，而不是只训练一个最后丢弃的 projector。')
    p('早期 v3 的具体做法是对齐 H8，但动作直接读取 H17。H8 在同一视频前向中会继续传到 H17，所以不是完全没有连接；不过，对齐层没有直接作为多层输入送入动作专家。这是与原 AGRA 多层读取思路的重要差异，不能把这个实验当成原论文完整复现。后来的多层读取分支正是为检验这一结构选择而建立。')
    p('时间监督也做了简化：当前 latent 对齐当前 RGB，压缩的未来 latent 组对齐第一张未来 RGB（序列 offset +2）。它没有分别对齐 +2、+4、+6、+8 的所有真实未来帧。这个设定确实限制了能约束的动态细节，但现有结果不能证明这就是收益有限的原因。')
    p('AGRA 的主要对照是相同视频/动作 LoRA 与训练预算的继续训练 baseline；冻结视频 baseline 则帮助判断冻结策略本身是否已经解释了大部分差异。推理时不运行 DINOv2 或 projector。')
    source('三方法实现差异与训练阶段', 'alignment/v5/method_fidelity.md')

    section(5, '训练和测试到底怎样设置')
    sub('5.1 数据、窗口和更新数')
    p('固定 LIBERO-10 数据包含 308 条合格训练 episode、71 条验证 episode，按整条示范划分，不能把同一条示范的邻近帧拆到训练和验证两边。一个训练窗口包含当前观察、之后的数据帧和接下来 8 个动作。训练会轮换任务及轨迹阶段，不再只训练 60 个固定窗口。')
    table(['阶段', '训练与验证覆盖'], [
        ['v3 正式动作训练', '每设置、每 seed 5,000 次动作更新；308 条训练 episode、4,861 个不同窗口。'],
        ['v3 离线动作验证', '71 条验证 episode 各两个固定位置，共 142 个窗口。'],
        ['S-VAM 独立蒸馏', '300 个训练目标、30 个验证目标，8,000 次更新；与动作训练的 5,000 步是两件事。'],
        ['后续多数 2,000 步开发训练', '308 条训练 episode、1,987 个不同窗口。'],
        ['后续快速离线验证', '从验证划分预先固定 10 条 episode、20 个窗口；不是整个 71 条验证集。'],
        ['v12 匹配 1,000 步', '两模型同 308 条训练 episode、999 个不同窗口。']])
    p('早期正式实验全部使用 H100，通常保留 C0 的大部分 BF16 权重，仅训练 rank-8 的动作/视频 LoRA 及方法模块，AdamW 学习率 1e-5。辅助对齐默认系数 0.1；S-VAM 自己的蒸馏阶段是另一套训练。是否冻结视频、是否有额外模块和在线教师需要分别报告，不能当成完全相同系统的单一 loss 比较。')
    sub('5.2 Clean 与 LIBERO-Plus OOD')
    p('OOD 确实来自 LIBERO-Plus，但只选与 LIBERO-10/Long 对应的视觉扰动任务，并非完整 LIBERO-Plus。主要分为光照、背景纹理、传感器画面扰动三类。任务目标仍相同，不能把成绩扩大成新任务或所有扰动的泛化。')
    table(['类别', '实际含义与例子'], [
        ['Light Conditions', '灯光条件变化。'],
        ['Background Textures', '例如把桌面材质换成另一种纹理；常见变体名含 table_编号。'],
        ['Sensor Noise', '包括模糊、雾等画面退化；不是只有高斯白噪声。官方这一类作用于外部相机，腕部可能不变。']])
    p('正式协议每个任务、每类通常选 3 个不同扰动变体，每个变体对每个训练模型跑一次；其中一个光照单元只有 2 个符合要求的未暴露变体，因此是 29 光照 + 30 背景 + 30 传感器 = 89 个 OOD 案例，而不是 90。')
    p('3 个训练 seed 是独立训练出来的 3 个策略，不是同一策略随意重复 3 次。每个正式策略评测 50 个新 clean 初始化（每任务 5 个）、10 个旧 init0 clean 配对参考、89 个 OOD，共 149 条。7 个设置 × 3 seed = 21 个训练模型，加 1 个 C0 参考，合计 22 × 149 = 3,278 条有效 rollout。')
    p('正式主表的 clean 使用那 50 个新初始化；10 个旧 init0 clean 另用于与 OOD 做起点配对。两种 clean 不混用。C0 只测试过一份真实参考，不能把分子分母乘三当成三份新实验。')
    sub('5.3 怎么尽量保证比较公平')
    bullets([
        '各方法从相同 C0 独立开始，主要动作架构、数据划分、可比训练预算和测试清单事先固定；不是串接训练。延长训练时，只恢复各自对应的 checkpoint。',
        '同一个案例在不同方法间使用相同起始物理状态、初始观察和预先规定的 RNG；每 trial 重置 counter、缓存和 RNG。',
        '只保证起点和随机规则配对。方法执行不同动作后，后续状态自然会分歧，不能说整条轨迹一直处于同一个状态。',
        '检查真实梯度、时间/视角/空间对应、未来信息不能进入策略输入、动作归一化、checkpoint 参数/优化器/RNG 恢复和重复推理。',
        '真实 520 步失败保留；基础设施中断单独记录，不为改善成绩重跑失败案例。',
        'v3 final 当时是预先锁定正式清单，现在已经看过，后续不能拿它当未见数据选参数。后续开发结果也不混入 v3 正式表。'])
    source('正式实验配置', 'formal_config_v3.json')
    source('正式评测清单与选择规则', 'final_protocol_v3.json')

    section(6, '第一套主要结果：三 seed 正式对照')
    p('下面是证据最完整的一组。训练设置均为 5,000 次动作更新。表内训练方法汇总三个 seed；相同 OOD 案例会被三个训练策略分别评测，所以 267 次不是 267 种独立扰动。C0 仍是实际单份参考。')
    names = [('C0_reference', '发布 C0', '原始参考'), ('continued_baseline', '继续训练 baseline', '无对齐对照'),
             ('frozen_video_baseline', '冻结视频 baseline', '冻结范围对照'),
             ('svam_structure_control', 'S-VAM 同结构无蒸馏', '结构对照'), ('svam_cosmos', 'S-VAM Cosmos', '论文改编'),
             ('robustwam_query_control', 'Robust 同 query 无对齐', '结构对照'), ('robustwam_cosmos', 'Robust-WAM Cosmos', '论文改编'),
             ('agra_cosmos', 'AGRA Cosmos', '论文改编')]
    def score(name, key):
        r = verified['formal'][name][key]
        return f'{100*r["successes"]/r["trials"]:.1f}% ({r["successes"]}/{r["trials"]})'
    table(['模型', '角色', 'Clean：新初始化', 'OOD micro'],
          [[label, role, score(name, 'clean_new'), score(name, 'plus')] for name, label, role in names])
    p('Micro 就是所有成功次数除以总尝试次数。Macro 则先分别算每个任务×扰动类别单元的成功率，再给这些单元相同权重。因为一个单元只有两个案例，两种平均略有不同，不能把 macro 硬写成一个整数分数。这里主表给 micro 原始成功数；正式配对统计主要使用 macro。')
    p('S-VAM 对同结构控制：macro 只增加 1.85 个百分点，条件区间 −1.48 到 +5.19；对冻结视频 baseline 还略低。它没有显示明确额外鲁棒收益。Robust-WAM 对 query 控制：macro 下降 2.22 个百分点，区间 −6.67 到 +2.59；未来教师监督没有比仅保留 queries 更好。')
    p('AGRA 对继续训练 baseline：macro 增加 4.07 个百分点，条件区间 +1.11 到 +7.41，三个 seed 方向均为正，是有限正向信号。但对冻结视频 baseline 只增加 1.85 个百分点，区间 −0.37 到 +4.07；加上任务数和多组比较的限制，不能说已经证明普遍、稳定的显著提升。')
    p('为什么反复强调冻结 baseline？因为“不加对齐、只冻结视频”本身已经达到 52.1% OOD，接近 AGRA 的 53.9%，也高于 S-VAM 的 51.3%。如果只拿最弱或冻结范围不同的 baseline 比较，就会夸大对齐的贡献。')
    table(['模型', '光照', '背景纹理', '传感器'],
          [[label, score(name, 'light'), score(name, 'background'), score(name, 'noise')]
           for name, label, _ in names if name in ['C0_reference', 'continued_baseline', 'frozen_video_baseline', 'svam_cosmos', 'robustwam_cosmos', 'agra_cosmos']])
    p('最清楚的共同弱点是背景纹理：各方法大约只有 13%–20%，远低于正常场景。AGRA 的改善主要没有解决这个共同瓶颈。这里的结论是“背景变化下普遍脆弱”，不是已经定位为所有物体都看不见、所有 attention 都走捷径或某一个模块一定坏了。')
    source('正式原始各 seed 成功数', 'formal_by_seed_v3.csv')
    source('正式预定配对比较', 'formal_paired_differences_v3.csv')

    section(7, '机制诊断：学会表示，为什么不等于会控制')
    sub('7.1 S-VAM 学会了生成教师目标，但未来分支的额外控制帮助没有证实')
    p('seed0 在 8,000 步时，验证未来语义 MSE 为 0.24148，重复当前教师参考是 0.34576；几何是 0.43979，对照 0.70103。说明 decoupler 不是完全没学到东西。并且 6,000→8,000 步的三个 seed，语义 MSE 仍下降约 5%–9%，几何约 5%–7%，不能说已经充分收敛或进入平台期。')
    p('但“表示预测得更像教师”不自动变成更好的动作。我们用已训练的同一个策略，仅替换 decoder 的未来输出，检查任务完成是否受益。固定旧开发集、seed0，各模型 20 个案例、3 个条件，共 120 条新 rollout，没有新训练。')
    table(['模型', '范围', '原样 native', '未来替换成预测当前', '未来顺序反转'], [
        ['S-VAM', 'Clean', '10/10', '10/10', '10/10'], ['S-VAM', 'OOD', '5/10', '6/10', '7/10'],
        ['同结构控制', 'Clean', '10/10', '10/10', '10/10'], ['同结构控制', 'OOD', '6/10', '5/10', '6/10']])
    p('这次小测试没观察到 native 未来分支的净成功数优势，但不能据此宣称未来表示完全无用：原视频的未来 token 仍保留；预测当前也可能已经混合未来信息；反转还有注意力置换与幅度匹配的解释限制。正确说法是“这个已学会的生成未来分支，在当前融合/动作适配下，额外闭环收益尚未证实”。')
    p('融合残差确实进入了动作输入，大量元素在实际精度下发生改变。它相对原视频很小，部分变化在 BF16 下不可表示，但这不足以认定数值精度就是根因。我们没有通过随意放大残差或改推理精度来制造收益。')
    sub('7.2 Robust-WAM 的未来辅助读出较弱，但不能叫所有 query 坍缩')
    p('诊断中，未来预测头的 cosine 约 0.69，而简单重复当前教师特征约 0.91；预测的跨相机差异和时间变化也没有很好对应教师目标。进一步固定相同动作噪声时刻比较训练式输入与实际采样输入，没有支持“主要是训练/执行输入分布不同”这一解释。')
    p('不过，原始 query 自己存在明显时间变化，不能仅凭最终预测头表现差，就说所有 query 全部变成了同一个向量。问题究竟来自目标优化、query 编码、预测头容量，还是几者共同作用，目前没有完成因果定位。')
    sub('7.3 AGRA 有有限控制改善，但不能把它归因于未来监督')
    p('AGRA 的对齐梯度确实能到视频 LoRA，不是只训练一个被丢掉的 projector。当前表示在部分扰动下略稳定，也有实际动作/成功案例改变。但未来教师读出没有显示比重复当前更好的证据，而且没有干净地拆分当前和未来监督的因果贡献。因此不能说“AGRA 通过学会未来动态带来鲁棒性提升”。')
    source('v4 同状态诊断与解释边界', 'alignment/v4/v4_analysis_report.md')
    source('v5 S-VAM 训练充分性及闭环消融', 'alignment/v5/v5_findings.md')

    section(8, '后续探索：多层动作读取和 Theia')
    sub('8.1 先按要求试了从零训练动作头，基础控制没有建立起来')
    p('v6 把原动作 DiT、输入/输出编码器、位置编码和桥接模块重新随机初始化，整个 head/bridge 约 1.67 亿参数；动作专家的八个视觉读取层依次读取 Cosmos 多个层，而不再总读同一个 H17。视频侧仍使用 C0 和 LoRA。')
    p('同结构无对齐、DINOv2 和 Theia 三臂先各训练 500 步；每臂四个 clean、四个 OOD，共 24 次，全部真实失败。于是只延长无对齐 baseline 到总 5,000 步，后续四个固定 clean 仍是 0/4。动作验证 loss 从 1.17469 降到 0.13405，说明有学习进展，但还没有建立可用闭环控制。')
    p('这是四任务的小诊断，不是整个 LIBERO-10 成功率为零；也不能说 Theia/S-VAM 都训练了 5,000 步。该随机头分支中 Theia/DINO 只到 500 步，新 S-VAM 兼容分支只有 64 步 smoke。当前不应该在这个控制地板上比较谁的视觉教师更好。')
    sub('8.2 保留 C0 动作能力，再增加多层残差读出')
    p('v7 改用保留 C0 动作初始化的方案。每个视觉读取器读到的是“H17 + 小适配器(某个其他视频层)”。小适配器输出从零开始，因此初始化时和 C0 的动作行为精确一致，再逐步学会利用其他层。选择的 8 个层是 0、4、8、12、15、19、23、27。H8 因而有直接读入动作专家的路径。')
    p('这比早期 v3 更直接检验多层输入，但仍是我们自己的残差式 Cosmos 改编，不是原 AGRA 动作架构的完整复制。各配置重新从共同 C0 独立开始，动作/视频 LoRA、小适配器联合训练。')
    p('Theia 在这里替换的是对齐教师，不是 Cosmos 视频模型，也不是把真实未来特征直接喂入策略。取 Theia encoder 的 patch 表示作为训练目标，保持教师冻结；推理不运行 Theia。DINOv2 与 Theia 的实际预处理不同，也需要如实披露。')
    table(['同一多层动作结构，均 2,000 步', 'Clean', 'OOD', '光照 / 背景 / 传感器'], [
        ['无对齐 baseline', '100% (10/10)', '50% (15/30)', '8/10 / 4/10 / 3/10'],
        ['DINOv2 对齐 H8', '90% (9/10)', '53.3% (16/30)', '8/10 / 4/10 / 4/10'],
        ['Theia 对齐 H8', '90% (9/10)', '53.3% (16/30)', '8/10 / 4/10 / 4/10'],
        ['Theia 对齐 H17（v10）', '100% (10/10)', '53.3% (16/30)', '8/10 / 4/10 / 4/10']])
    p('DINOv2 和 Theia-H8 都只比 baseline 多成功同一个传感器案例，同时少成功一个 clean。把 Theia 从 H8 移到 H17 恢复了这个 clean，但 30 条 OOD 成败标签完全没变。它说明“对齐层更靠近原生动作 memory”没有在这批案例上带来额外 OOD 增益；不是证明旧 H8 完全没接到动作。')
    source('多层读取与 Theia 原始结果', 'alignment/v7/completed_findings.md')
    source('H8→H17 层位实验', 'alignment/v10/completed_findings.md')

    section(9, '我们的另一条路线：让同一状态的干净/扰动表示更一致')
    sub('9.1 为什么必须先有同增强无对齐 baseline')
    p('拿同一条训练观察，生成一个亮度、对比度、颜色通道和噪声变化的版本，动作标签保持不变。两个模型都学正常版本和增强版本的动作，动作 loss 各占一半，保留原视频目标。这样才能问：除了看到更多增强图片，额外的一致性约束是否还有用？')
    p('所以这里的 augmentation-only baseline 已经用了数据增强。不能把“增强 + 对齐”只拿去和完全没增强的 C0 比，再把所有进步算给 alignment。')
    sub('9.2 Memory 一致性：自己的干净分支当参照，不新增视觉教师')
    p('干净图和扰动图使用相同未来初始噪声、相同动作噪声/时间。我们要求送入动作专家的 8 份 memory 接近：增强分支向干净分支的表示学习，干净目标在这项 loss 中 stop-gradient。它不是永久冻结的教师，模型训练后干净目标也会变。')
    p('这项 loss 的实际梯度会更新视频/桥接表示，但没有直接穿过动作注意力去约束动作参数；动作参数仍由动作任务 loss 更新。推理没有这两个分支的对比计算，也没有外部视觉教师。')
    table(['相同原增强，均 2,000 步', 'Clean', 'OOD', '光照 / 背景 / 传感器'], [
        ['仅增强，无额外对齐', '90% (9/10)', '56.7% (17/30)', '8/10 / 5/10 / 4/10'],
        ['增强 + memory 一致性', '90% (9/10)', '63.3% (19/30)', '9/10 / 6/10 / 4/10'],
        ['增强 + clean Theia 监督 H17（v11）', '90% (9/10)', '60% (18/30)', '9/10 / 5/10 / 4/10']])
    p('Memory 一致性有 3 个 OOD 收益、1 个退化，净多成功 2/30，是有限开发信号。63.3% 是这组 2,000 步已暴露开发实验中的较好点，不是全部方法统一协议下的正式冠军；也不能与三 seed 正式 AGRA 的 53.9% 直接排名。')
    sub('9.3 延长训练没有把这个信号扩大')
    table(['同一配方', '步数', '仅增强：Clean / OOD', 'Memory 一致性：Clean / OOD'], [
        ['原增强', '2,000', '9/10 / 17/30', '9/10 / 19/30'],
        ['原增强继续训练', '总 4,000', '10/10 / 15/30', '10/10 / 16/30']])
    p('两组继续训练后 clean 恢复，但 OOD 都退化。Memory loss 和训练风格增强下的离线动作 loss 仍有改善，却没有带来 OOD 控制改善。这是“loss 降了不等于控制更稳”的直接例子。最初 5,000 步的续训计划按实测成本改成了 4,000；不能写成已经完成 5,000。')
    sub('9.4 扩大传感器增强覆盖也没解决问题')
    p('v9 只改增强配方，加入外部相机的模糊、雾等自定义近似，仍提供相同新增强下的无一致性对照。两臂各 2,000 步，clean 都是 9/10，OOD 分别为 15/30 和 16/30，比旧配方的 17/30、19/30 都低。不能因为算子名字更接近 LIBERO-Plus，就默认泛化更好。')
    p('该开发集的传感器 10 例实际是 Gaussian blur 1、zoom 3、fog 5、glass 1，没有 motion blur。各小子组非常少，不能当完整类别评测。训练算子也不是官方算子的逐位复现。')
    sub('9.5 Clean Theia 教师监督增强表示：目标学到了，但没超过自一致性')
    p('v11 保持同样增强和动作训练，让增强图前向中的 H17 接近冻结 Theia 从干净真实当前/第一未来帧提取的 patch 目标。真实未来仍只进入 loss，不进入动作输入。')
    p('它的对齐验证 1−cos 从 0.9932 降到 0.5411，但 OOD 18/30 只比无对齐多一个光照成功，而这个案例原自一致性已经成功。背景和传感器逐例标签与无对齐相同；动作验证 loss 也没有匹配优势。因此目前没有依据认为 Theia 给这套增强配方带来了可信额外控制收益。')
    source('原增强与 memory 一致性', 'alignment/v8/completed_findings.md')
    source('4,000 步继续训练结果', 'alignment/v8/continuation/completed_findings.md')
    source('新增强覆盖实验', 'alignment/v9/completed_findings.md')
    source('增强 Theia 监督实验', 'alignment/v11/control_completed_findings.md')

    section(10, '最新完成：对齐动作专家实际读出的视觉更新')
    p('v12 不再只约束送给动作专家的 memory，而是观察动作专家每次视觉 cross-attention 之后实际形成的更新量。它更接近“机器人在选动作时到底从画面里读到了什么”。取原动作 DiT 8 次视觉读取的输出，只选 8 个动作 token，保留原状态 token、位置编码、原生 dropout 与动作结构。')
    p('仍由增强分支对齐同状态干净分支的 stop-gradient 目标，没有外部教师、新动作头或在线辅助模块。但这次对齐梯度会直接进入动作注意力 LoRA，也会进入视频/桥接路径。因此，改动不只是层的位置，还改变了梯度走向和实际强度。')
    p('原计划训练 2,000 步，因实测吞吐与预算，在事先固定的 1,000 步 checkpoint 保存后停止。匹配对照也取旧 memory 模型的真实 1,000 步权重，不拿旧 2,000 步冒充同预算。案例取预先准备的 30 例 fallback：每任务 1 clean + 2 类 OOD；不是看成功率挑案例。')
    table(['均为 1,000 步、seed0', 'Clean', 'OOD', '光照', '背景', '传感器'], [
        ['Memory 一致性', '80% (8/10)', '50% (10/20)', '71.4% (5/7)', '50% (3/6)', '28.6% (2/7)'],
        ['动作视觉读出一致性', '100% (10/10)', '55% (11/20)', '71.4% (5/7)', '66.7% (4/6)', '28.6% (2/7)']])
    p('新方法恢复两个 clean 成功。OOD 在背景纹理中新增成功 plus_case007、025，但退化 plus_case013；净增加 1/20，即 5 个百分点。光照和传感器逐例标签都没变。任务配对重采样的描述性区间为 −10 到 +20 个百分点，仍不足以证明稳定的大幅收益；新模型自身 clean 100% 与 OOD 55% 仍差 45 个百分点。')
    p('60 条结果和 30 组起点配对全部有效。GPU 作业最终标成 TIMEOUT，但两个模型均已提交完整 30/30，之后 CPU 逐条校验通过；保留这个终态，不把它写成作业正常完成，也不因此重跑真实失败。')
    p('还发现相同 loss 系数 0.1 不代表相同优化强度：首个训练样本上，新读出对齐的 H17 加权辅助/半动作梯度比约 1.267，原 memory 是 0.001994，相差约 636 倍。这只是首样本、特定位置的诊断，不是所有训练步的平均，也没有证明它就是结果差异的原因。')
    p('v13 准备只把系数校准为 0.0001573427，其他条件保持。代码、CPU 参考重演和错误检测已通过；新 GPU smoke、1,000 步训练和 30 条评测都未运行，不能给它填写 loss 或成功率。新增 GPU 预算确认仍待答复。')
    source('最新完整配对结果', 'alignment/v12/budget1000/completed_findings.md')
    source('校准版当前 CPU 证据及未运行状态', 'alignment/v13/orchestration/CPU_findings.md')

    section(11, '这些结果目前支持什么，不支持什么')
    table(['可以说', '还不能说'], [
        ['生成教师目标和真实视觉教师目标都可以被拟合。', '只要 alignment loss 降低，控制就会更稳。'],
        ['相关表示确实进入动作路径，或通过共享视频层影响它。', '动作变化本身证明鲁棒性提高。'],
        ['AGRA 在固定三 seed 正式子集上有有限正向信号。', 'AGRA 已稳定超过所有合理 baseline，或收益一定来自未来监督。'],
        ['S-VAM 的 8k 蒸馏还没有充分平台期证据。', '只要补到更长训练，就一定获得 OOD 控制收益。'],
        ['背景纹理是正式实验里非常明显的共同弱项。', '已经证明所有背景失败都由某一个注意力捷径或感知故障引起。'],
        ['Memory/readout 一致性出现过小幅单 seed 开发改善。', '这就是全 benchmark、多 seed、未见扰动上的显著提升。']])
    p('如果用一句适合课程报告的话概括：在 LIBERO-10 的 Cosmos/DiT4DiT 参数高效后训练中，视觉对齐可以改善辅助表示拟合，但这种进展尚未稳定转化成显著的 OOD 控制收益；合理的结构、冻结与增强对照十分重要，背景变化仍是主要瓶颈。')
    p('当前下一步只保留一个明确问题：先校准新读出对齐的优化强度，再在相同 1,000 步、相同 30 个开发案例上比较。不会同时换教师、动作头、学习率和损失，也不会重新使用已暴露的 v3 final 选择参数。即使这一小消融改善，也仍需后续独立证据，才能达到“可信 OOD 接近 clean”的原目标。')
    p('资源上，v10/v11/v12 这个累计轮次实际 17,944 GPU 秒，约 4.9844 小时；按 batch 会计保守为 17,950 秒。这个数字不是整个项目总成本。checkpoint、数据、教师缓存与录像保存在已授权的 team 共享存储；代码、日志和报告留个人目录。当前没有因为本报告启动任何 GPU 工作。')

    section(12, '查证和复用入口')
    p('报告中的数字来自保存的逐例表、训练配置与完整结果，不是把历史状态文件里某一次 running 快照当作当前进度。报告不新增人类审阅或语义失败标签；已有录像诊断主要为 agent-assisted，不能写成真人评审。')
    for label, path in [
        ('正式逐例结果', 'formal_by_case_v3.csv'), ('正式按 seed 结果', 'formal_by_seed_v3.csv'),
        ('正式完整完成记录', 'formal_results_v3.json'), ('当前方法映射', 'METHOD_MAPPING.md'),
        ('S-VAM 闭环干预逐例结果', 'alignment/v5/svam_closedloop_ablation.csv'),
        ('多层读取开发录像', 'alignment/v7/control_gallery.html'),
        ('最新两模型逐案例与录像路径', 'alignment/v12/budget1000/closedloop_by_case.csv'),
        ('最新配对不确定性和示例', 'alignment/v12/budget1000/post_analysis_retry/paired_findings.md')]:
        source(label, path)
    css = '''body{font-family:-apple-system,BlinkMacSystemFont,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;line-height:1.85;color:#202b37;background:#f4f6f8;margin:0}main{max-width:1060px;margin:28px auto;padding:44px 52px;background:white;border-radius:12px}h1{font-size:30px;line-height:1.4}h2{font-size:23px;margin-top:46px;border-bottom:2px solid #e7eef3;padding-bottom:10px}h3{font-size:18px;margin-top:28px}p,li{font-size:16px}th,td{text-align:left;border-bottom:1px solid #e1e7ed;padding:10px 12px;font-size:14px;vertical-align:top}th{background:#eaf1f6;white-space:nowrap}.table{overflow-x:auto;margin:20px 0}table{border-collapse:collapse;width:100%}a{color:#12658a;overflow-wrap:anywhere}.source{font-size:13px;color:#5e6c78}.flow{background:#eef6f7;text-align:center;padding:22px;margin:22px 0;border-radius:9px;font-weight:600}.nav{background:#f0f4f8;padding:18px 25px;border-radius:8px}.nav a{display:block;padding:2px 0}li{margin-bottom:8px}@media(max-width:700px){main{margin:0;padding:22px 18px}h1{font-size:25px}}@media print{body{background:white}main{padding:0;margin:0;max-width:none}.nav{display:none}h2{break-after:avoid}tr{break-inside:avoid}a{color:inherit}}'''
    title = 'Cosmos 视觉对齐实验说明报告'
    nav = '<div class="nav"><b>阅读目录</b>' + ''.join(f'<a href="#s{i}">{i}．{t}</a>' for i, t in [
        (1,'目标和基本概念'),(2,'公共系统'),(3,'方法和 baseline 分类'),(4,'三种论文方法'),(5,'训练评测设置'),
        (6,'三 seed 正式结果'),(7,'机制诊断'),(8,'多层动作头和 Theia'),(9,'增强与一致性探索'),(10,'最新结果和未运行项'),(11,'结论边界'),(12,'证据入口')]) + '</div>'
    page = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + title + '</title><style>' + css + '</style></head><body><main>'
    page += parts[0] + nav + ''.join(parts[1:]) + '</main></body></html>'
    output = BASE / 'experiment_report_zh.html'
    output.write_text(page)
    evidence = ['formal_by_seed_v3.csv','formal_results_v3.json','formal_config_v3.json','formal_paired_differences_v3.csv',
                'dataset_split_v3.json','alignment/v5/method_fidelity.md','alignment/v5/v5_findings.md',
                'alignment/v7/completed_findings.md','alignment/v8/continuation/completed_findings.md',
                'alignment/v9/completed_findings.md','alignment/v10/completed_findings.md','alignment/v11/control_completed_findings.md',
                'alignment/v12/budget1000/completed_findings.md','alignment/v13/orchestration/CPU_findings.md']
    (BASE / 'report_sources.json').write_text(json.dumps(dict(report_date_local=date,
        report_sha256=hashlib.sha256(page.encode()).hexdigest(),
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in evidence},
        GPU_jobs_started=0, old_results_modified=False, status='report_created_from_completed_and_explicitly_unrun_evidence'),indent=2)+'\n')
    print(json.dumps(dict(report=str(output), bytes=output.stat().st_size, sections=12),ensure_ascii=False))


if __name__ == '__main__': main()
