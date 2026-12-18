"""Local, CPU-only numerical reproduction, with Python 3.10+ and NumPy. No pickle or network."""
import sys,hashlib,csv,io,json
from pathlib import Path
from collections import Counter
import numpy as np
import axes,estimates,probe_stats,fork_stats,rebuild
F=Path(__file__).resolve().parent
def value(n):return json.loads((F/n).read_bytes())
def rows(n):return list(csv.DictReader(io.StringIO((F/n).read_text())))
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def sha(k):return hashlib.sha256((F/k).read_bytes()).hexdigest()
def compare(new,actual,name):
    assert len(new)==len(actual),(name,len(new),len(actual))
    for i,(r,s)in enumerate(zip(new,actual)):
        assert r.keys()==s.keys(),(name,r.keys(),s.keys())
        for k,x in r.items():
            if x is None:x=''
            if str(x)==s[k]:continue
            assert np.isclose(float(x),float(s[k]),rtol=2.e-9,atol=2.e-10),(name,i,k,x,s[k])
def checkrows(new,name):compare(new,rows(name),name)
def events(seq,m,c):
    ix=np.flatnonzero(seq[:,6]>0)
    if not len(ix):return [-1,0,0]
    n=int(ix[0]);p=m[c+'_positions']
    return [n,int(np.any(m[c+'_bits'][n+1:n+9]==3)),int(np.any(p[n+1:n+33,:,2]-p[0,:,2]>.025))]
def audit(short=False):
    assert __debug__,'Enable assertions'
    if (F/'SHA256SUMS').is_file():
        for line in (F/'SHA256SUMS').read_text().splitlines():
            d,n=line.split('  ',1)
            assert Path(n).name==n and sha(n)==d,n
    with np.load(F/'probe_tensors.npz',allow_pickle=False)as z:
        frames=value('probe_inputs.json')['frames']
        detail,summ,stats=probe_stats.compute(z,frames)
    assert len(set(x['e']for x in frames))==42
    checkrows(detail,'response_detail.csv')
    checkrows(summ,'response.csv')
    for k,v in stats.items():np.testing.assert_allclose(v,value('response.json')['checks'][k],atol=1e-10)
    print('Matched finite responses, 42 paired episodes')
    plan=value('frozen.json')
    config=value('calibration.json')
    orig={x['case']:x for x in rows('original.csv')}
    assert len(orig)==72
    group='pilot'if short else 'all'
    pairs=rows(group+'_pairs.csv');trials=rows(group+'_trials.csv');blocks=rows(group+'_blocks.csv')
    p={r['case']:r for r in pairs};tr={(r['case'],r['arm']):r for r in trials}
    assert 5*len(p)==len(tr)==len(trials)==(5 if short else 360)
    seen=set();bl=[];steps=0
    summary={};calhash=sha('frozen.json')
    with np.load(F/'reference.npz',allow_pickle=False)as ref:
        for c,r in p.items():
            assert r['N']==orig[c]['success']==tr[c,'N']['success']
            assert r['state']==orig[c]['state']
            y=ref[c+'_commands']
            assert digest(y)==orig[c]['actions']and len(y)==int(orig[c]['steps'])
            assert events(y,ref,c)==[int(tr[c,'N'][k]) for k in ('first_close','touch','lift')]
        for tag in ['pilot']+([]if short else list(map(str,range(12)))):
            cases=plan['pilot'] if tag=='pilot'else plan['groups'][int(tag)]
            stage=value(f'done_{tag}.json');assert stage['plan']==calhash
            assert list(stage['files'].values())==[sha(f'actions_{tag}.bin')]
            t={(r['case'],r['arm']):r for r in rows(f'physics_{tag}.csv')}
            with np.load(F/f'physics_{tag}.npz',allow_pickle=False)as m:
                for v,x in axes.streams(tag):
                    c,a=v['case'],v['arm']
                    assert c in cases and a in 'ALCB'and (c,a)not in seen
                    assert v['initial']==p[c]['state'] and v['lock']==calhash
                    seen.add((c,a));e=tr[c,a];z=t[c,a]
                    assert len(x)==int(e['steps'])==v['steps']==int(z['steps'])
                    assert digest(x)==z['cmd']==v['executed']
                    assert z['terminal']==v['terminal']
                    assert str(int(v['success']))==e['success']==p[c][a]==z['success']==str(int('0'not in z['goals']))
                    assert z['goals']==e['goals']and e['reason']==v['reason']
                    b,k=rebuild.verify_trial(config,v,x,ref[c+'_commands'])
                    assert str(k if k is not None else '')==p[c]['first_k']==e['first_edit']
                    pp=c+'_'+a
                    np.testing.assert_array_equal(m[pp+'_wrist'],v['wrist'])
                    assert events(x,m,pp)==[int(e[key])for key in ('first_close','touch','lift')]
                    bl+=b;steps+=len(x)
    assert len(seen)==4*len(p)
    order=lambda r:(r['case'],r['arm'],int(r['k']))
    compare(sorted(bl,key=order),sorted(blocks,key=order),'commands')
    out=dict(cases=len(p),executions=len(seen),steps=steps,blocks=len(bl))
    assert all(value(group+'_checks.json')[k]==v for k,v in out.items())
    print('Matched actions and simulator receipts',out)
    if short:return out
    for n,r in zip(('counts','effects','discordant'),estimates.compute(pairs)):checkrows(r,n+'.csv')
    for n,r in zip(('process','separation'),estimates.report(pairs,trials,blocks)):checkrows(r,n+'.csv')
    loc=rows('local.csv')
    checkrows(fork_stats.describe(loc),'local_summary.csv')
    v=axes.make()
    checkrows(v,'axes.csv');checkrows(axes.summarize(v),'transmission.csv')
    print('Matched paired counts, uncertainty, process tables and physical transmission')
    return out
if __name__=='__main__':print('PASS',audit(sys.argv[1:]==['pilot']))
