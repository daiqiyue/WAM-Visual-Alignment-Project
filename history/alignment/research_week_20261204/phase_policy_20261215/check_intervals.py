from pathlib import Path
from collections import Counter
import csv,os,io
from functools import lru_cache
P=Path(__file__).resolve().parent
def rows(name):
    with (P/name).open()as f:return list(csv.DictReader(f))
@lru_cache(None)
def exact(hist):
    # Sum of n uniform draws from the empirical list, with integer multiplicities.
    n=sum(c for x,c in hist)
    minimum=hist[0][0]
    offset=minimum*n
    increments=[(x-minimum,c)for x,c in hist]
    pmf=[1]
    for j in range(n):
        temp=[0]*(len(pmf)+increments[-1][0])
        for h,c in increments:
            for i,f in enumerate(pmf):temp[i+h]+=f*c
        pmf=temp
    m=n**n
    assert sum(pmf)==m
    assert sum((offset+j)*f for j,f in enumerate(pmf))==m*sum(x*c for x,c in hist)
    targets=[1,39]
    q=[];s=0
    for i,k in enumerate(pmf):
        s+=k
        while targets and 40*s>=targets[0]*m:
            q.append(offset+i)
            targets.pop(0)
    return q[0],q[1],sum(f for j,f in enumerate(pmf)if j+offset<=0)/m
def calc(v,d):
    lo,hi,p=exact(tuple(sorted(Counter(v).items())))
    return [sum(v)*100/d,lo*100/d,hi*100/d,p]
def go():
    table=rows('combo_paired.csv')
    effects={(r['group'],r['contrast']):r for r in rows('combo_contrasts.csv')if r['fit']=='halves'}
    blocks={(r['group'],r['contrast'],int(r['block'])):float(r['pp'])for r in rows('combo_blocks.csv')if r['fit']=='halves'}
    tasks=sorted(set(int(r['t'])for r in table))
    assert len(tasks)==6
    x={(int(r['block']),int(r['t']),r['fit'],r['view']):r for r in table if r['fit']in'uv'}
    assert len(x)==64*6*2*2
    lines=[]
    for arm in 'LCA':
        for g in ('joint','clean','extra'):
            def delta(i,t,f,h):
                r=x[i,t,f,h];return int(r['B'])-int(r[arm])
            def one(i,t):
                def score(view):return sum(delta(i,t,f,view)for f in 'uv')
                return score('joint')-score('clean')if g=='extra'else score(g)
            full=[sum(one(i,t)for t in tasks)for i in range(64)]
            k=(g,'B-'+arm);r=effects[k]
            assert all(abs(z*100/12-blocks[(*k,i)])<1e-8 for i,z in enumerate(full))
            for level,indices in [('none',[-1]),('task',tasks),('block',range(64))]:
                for j in indices:
                    v=[z-(one(i,j)if level=='task'else 0)for i,z in enumerate(full)if level!='block'or i!=j]
                    d=len(v)*(10 if level=='task'else 12)
                    mean,lo,hi,p=calc(v,d)
                    if level=='none':assert abs(float(r['pp'])-mean)<1e-8
                    lines.append(dict(contrast=k[1],scope=g,omit=level,index=j,n=len(v),pp=mean,lo=lo,hi=hi,nonpositive_bootstrap_mass=p))
    return lines
def write(name,s):
    p=P/name
    if p.exists():assert p.read_text()==s
    else:
        with p.open('x')as f:f.write(s)
if __name__=='__main__':
    lines=go();b=io.StringIO()
    w=csv.DictWriter(b,lines[0].keys(),lineterminator='\n');w.writeheader();w.writerows(lines)
    write('sensitivity.csv',b.getvalue())
    out=['# 联合扰动结果对测试构成有多敏感？','','这是查看结果后的补充诊断。预先规定的 20,000 次配对抽样和两项判断保留原样。下表使用同一批观测，对 64 个整组有放回抽样的分布直接求分位数。它消除了模拟抽样的随机波动，不能消除有限场景、任务和训练划分的局限。','','每个外观组保留 6 个任务、两份拟合和同一物理起点的 clean 与联合扰动。先在组内求成功次数的整数差，再用整数卷积计算 64 次有放回抽取的和。95% 区间取累积概率首次达到 1/40 与 39/40 的分位点。删去一个任务时每组还剩 5 个任务。删去一个外观组时，从余下 63 组抽取 63 次。','','所有差值单位均为百分点。最后两列统计去掉一项后区间下限仍严格大于零的次数。这些复查彼此相关。','','| 比较 | 点估计 | 直接计算的区间 | 去掉一个任务 | 去掉一个外观组 |','|---|---:|---:|---:|---:|']
    for x in lines:
        if x['omit']!='none':continue
        def subset(s):return [r for r in lines if r['scope']==x['scope'] and r['contrast']==x['contrast'] and r['omit']==s]
        def num(s):
            d=subset(s)
            return str(sum(r['lo']>0 for r in d))+'/'+str(len(d))
        title={'joint':'联合扰动','clean':'clean','extra':'联合扰动减 clean'}[x['scope']]
        out.append(f"| {x['contrast']} · {title} | {x['pp']:+.2f} | [{x['lo']:+.2f}, {x['hi']:+.2f}] | {num('task')} | {num('block')} |")
    out+=['','[所有删项与分位数](sensitivity.csv) · [独立算法](check_intervals.py) · [预定统计表](combo_contrasts.csv)','','CSV 中的 nonpositive_bootstrap_mass 为经验抽样分布中不大于零的概率质量。它不能用作零假设检验的 p 值。']
    write('sensitivity.md','\n'.join(out)+'\n')
    print('PASS',len(lines),*out[-13:-4],sep='\n')