"""Numerical replay of the phase-policy tables, in memory. Python 3 + NumPy."""
import hashlib,csv,io,json,sys,zipfile
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
def sha(b):return hashlib.sha256(b).hexdigest()
def close(x,y):np.testing.assert_allclose(np.asarray(x,float),np.asarray(y,float),rtol=0.,atol=2e-8)
def examine(read):
    def csvin(n):return list(csv.DictReader(io.StringIO(read(n+'.csv').decode())))
    def load(n):return json.loads(read(n+'.json'))
    seen=set();units=[];effect_count=0;counts=0;rolls=0;commands=0
    for suite in ('custom','plus','combo'):
        audit=load(suite+'_audit')
        records=csvin(suite+'_paired');traces=csvin(suite+'_tapes')
        per={r['case']:r for r in records}
        assert len(per)==len(records)=={'custom':3072,'combo':2304,'plus':156}[suite]
        assert len(traces)==4*len(per)==audit['executions']
        assert {(r['case'],r['arm'])for r in traces}=={(k,a)for k in per for a in 'ALCB'}
        for z in traces:
            r=per[z['case']];k=z['arm'];goals=r[k+'_goals']
            assert len(goals)==2+(r['t']=='6')and int(r[k])==int('0'not in goals)
            assert int(z['n'])==int(r[k+'_steps'])>0
        assert sum(int(x['n'])for x in traces)==audit['steps']
        rolls+=len(traces);commands+=audit['steps']
        for batch in (['1','2']if suite=='plus'else ['full','half1','half2','halves']if suite=='combo'else ['0']):
            factor={'half1':'u','half2':'v','halves':'uv','full':'f'}.get(batch)
            group=[r for r in records if (r['fit']in factor if factor else r['panel']==batch)]
            for r in group:
                if suite=='plus':
                    r['view']={'Clean':'clean','Light Conditions':'light','Background Textures':'texture','Sensor Noise':'sensor'}[r['view']]
                r['cluster']=(int(r['t']),r['initial'])if suite=='plus'else int(r['block'])
            anchors=Counter(r['initial']for r in group)
            u=sorted({r['cluster']for r in group})
            if batch!='halves':
                assert not set(anchors)&seen or batch in ('half1','half2')
                if batch not in ('half1','half2'):seen.update(anchors)
            if suite=='plus':
                assert len(anchors)==len(u)==(24 if batch=='1'else 12)
                m=len(u)//6
                ix=np.random.default_rng(15122653).integers(m,size=(20000,6,m))+m*np.arange(6)[None,:,None]
                ix=ix.reshape(20000,-1)
            else:
                assert len(anchors)==(768 if suite=='custom'else 384)
                assert len(u)==64
                ix=np.random.default_rng(15122654 if factor else 15122652).integers(64,size=(20000,64))
            which='fit'if factor else 'panel';kind='group'if factor else 'scope'
            rows=[r for r in csvin(suite+'_counts')if r[which]==batch]
            manifest={}
            for line in rows:
                mask=line[kind];task=line['task']
                choices={'edited':['texture','light']+(['sensor']if suite=='custom'else []),'all_edits':['texture','light','sensor']}.get(mask,[mask])
                subset=[r for r in group if r['view']in choices and task in ('all',r['t'])]
                assert int(line['n'])==len(subset)
                for a in list('ALCB')+(['A0','L0','B0']if suite=='custom'else []):
                    assert sum(int(r[a])for r in subset)==int(line[a])
                if task=='all':manifest[mask]=subset
                counts+=1
            for e in csvin(suite+'_contrasts'):
                if e[which]!=batch:continue
                label=e['contrast'if factor else 'pair'];scope=e[kind]
                def effect(r):
                    if label.startswith('change_'):
                        a,b=label[-2:];return int(r[a])-int(r[b])-int(r[a+'0'])+int(r[b+'0'])
                    a,b=label.split('-');return int(r[a])-int(r[b])
                def units_of(mask):
                    d=defaultdict(list)
                    for r in manifest[mask]:d[r['cluster']].append(effect(r))
                    assert set(d)==set(u)and len(set(map(len,d.values())))==1
                    return np.array([sum(d[k])/len(d[k])for k in u])
                values=units_of('joint'if factor else 'edited')-units_of('clean')if scope=='extra'else units_of(scope)
                if e['wins']!='':
                    scores=[effect(r)for r in manifest[scope]]
                    assert scores.count(1)==int(e['wins'])and scores.count(-1)==int(e['losses'])
                target=np.r_[values.mean(),np.quantile(values[ix].mean(1),[.025,.975])]*100
                close(target,[e[z]for z in ['pp','lo','hi']])
                effect_count+=1
    assert rolls==22128 and len(seen)==1188
    validation=csvin('validation_geometry')
    assert len(validation)==504 and len(set(x['e']for x in validation))==42
    for m in csvin('geometry_summary'):
        q=[r for r in validation if r['fit']==m['fit']and r['role']==m['role']]
        for a in ['A','L','C','B','line']:close(m[a],np.mean([float(r[m['target']+'_'+a])for r in q])**.5)
        close(float(m['energy'])+float(m['cross']),m['A_minus_B'])
    return dict(executions=rolls,steps=commands,starts=len(seen),effects=effect_count,rows=counts)
def verify(path):
    with zipfile.ZipFile(path)as z:
        ledger=z.read('SHA256SUMS')
        rows=ledger.decode().splitlines()
        assert len(z.namelist())==len(rows)+1
        for line in rows:
            digest,name=line.split('  ',1)
            assert sha(z.read(name))==digest,name
        return dict(manifest=sha(ledger),members=len(rows),**examine(z.read))
if __name__=='__main__':
    print(verify(sys.argv[1])if len(sys.argv)>1 else examine(lambda k:Path(__file__).with_name(k).read_bytes()))