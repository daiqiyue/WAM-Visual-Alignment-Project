from tools0 import *
import yaml
def main():
    check();guard()
    root=old.W
    p=get0('receipt.json')
    assert p['archive']==code('timing.zip')and p['manifest']==code('SHA256SUMS')and p['study']==code('paper.pdf')
    assert (p['histories'],p['distances'],p['exchanges'],p['replays'])==(198,6050,480,160)
    for s in (F/'SHA256SUMS').read_text().splitlines():
        x,n=s.split('  ',1)
        assert x==(key(n)if n=='response.zip'else code(n))
    assert not get0('valid.json')['eligible'] and not get0('native.json')['eligible']
    values={r['stat']:[float(r[v])for v in ['mean','lo','hi']]for r in csv0('effects.csv')if r['group']=='All'and r['denominator']=='closes'}
    name='object_location_approach_warning_20261215'
    title='2026-12-15 · 提前一组动作与物体位置预警'
    entry={name:dict(status='completed',checkpoint=CK,policy_updates=0,added_live_rollouts=0,deployment='not run',reason='both advance warning coverage gates failed',development_only=True,clean_fit=186,clean_validation=42,distinct_starts=[24,12],archive_cases=[72,84],frozen_motor=code('frozen.json'),frozen_path=code('route_lock.json'),exact_demo=17,exact_native_clean=9,replay_count=p['replays'],physical_effects_mm={k:values[k]for k in ['B_shift','A_gain','B_gain','interaction']},gpu_hours=p['gpu_seconds']/3600,results=str(F/'README.md'),paper=str(F/'paper.pdf'),archive=str(F/'timing.zip'),sha256=p['archive'])}
    summary=f"""
## {title}

已完成。186 条 clean 示范拟合的预警器在验证中提前一组预报闭合 17/42，时钟为 16/42，原生 clean 为 9/24。两项覆盖门槛均未通过，没有更新视频策略，也没有新增闭环任务。160 段物理回放中，69 个有原生闭合的场景计入主分析。相同物体修正提前八步使手腕相对原生多移动 1.168 毫米，向参考点多靠近 0.323 毫米。相对腕部监督的额外改善只有 0.024 [−0.122, 0.174] 毫米。两个已暴露开发档案中，只换 clean 物体预测分别改变 2/48 和 0/48 个光照与纹理报警，换轨迹则改变 11/48 和 4/48 个。停止将预警器直接用于策略。未触及预留集。

[简报]({F}/README.md) · [研究稿第 19–21 页]({F}/paper.pdf) · [复核]({F}/GUIDE.md)
"""
    method=f"""
## {title}

原生 v184 使用原动作头。报警只使用已执行动作和当前提议的八个全开动作。命中要求首次闭合在下一组。报警后由同一个腕部预测选择抓取槽。A 和 B 分别向腕部目标、物体加平均抓取偏移目标提出等长修正，配对现在与晚八步。保持后续原生命令，测量闭合前的 XY 变化。真实位置只参与评分。独立的轨迹报警器比较只配准起点、平均终点、腕部、物体和镜像预测，训练内部交叉拟合阈值。交叉替换利用同起点两种外观的已存路径和首帧估计，属于事后诊断。报警与任务成功分别统计。

[时间规则]({F}/protocol.md) · [物理对照]({F}/local_protocol.md) · [路径规则]({F}/route_protocol.md) · [异起点复查]({F}/archive_protocol.md) · [交叉替换]({F}/exchange_protocol.md)
"""
    a,b,c=[root/k for k in ['RUN_PLAN.yaml','STATUS.md','METHOD_MAPPING.md']]
    d=yaml.safe_load(a.read_text());z='\n'+yaml.safe_dump(entry,allow_unicode=True,sort_keys=False)
    if name not in d:assert yaml.safe_load(a.read_text()+z)=={**d,**entry}
    else:assert d[name]==entry[name]
    for path,marker,extra in [(a,name,z),(b,title,summary),(c,title,method)]:
        if marker not in path.read_text():
            with path.open('ab')as f:f.write(extra.encode())
    assert yaml.safe_load(a.read_text())[name]==entry[name]and summary in b.read_text()and method in c.read_text()
    print('PASS registered',name)
if __name__=='__main__':main()