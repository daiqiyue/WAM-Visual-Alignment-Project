"""Data firewall between prior experiments and the new training job."""
from support import *
from collections import Counter
Z=D.parent/'personal_archives_20261214'
C=Z/'combined_errors.zip'
F=Z/'weight_features.zip'
A=Path('/path/to/reports/cosmos_contact_deadline_recovery_20261214/decision_authority/weight_test')
W=D.parents[3]
def build():
    cpu()
    assert sha(C)=='67dd85a65e594b1e23634439770c0498be7ecb87f8343a46e4e8b084f37e9681'
    assert sha(A/'feature_map.json')=='740fed38077b3150a6c07a8571f112190712da6be30a18ff879996b1d8baf16d'
    assert sha(A/'labels.json.gz')=='bd4e2292ba4829e6407267cba7516eec891937f03886bd290b14f75e912c0793'
    feature_map=read(A/'feature_map.json')
    with zipfile.ZipFile(F) as z:
        found=feature_map['grids']
        assert len(z.namelist())==len(found)==768 and set(z.namelist())==set(found)
        assert all(hashlib.sha256(z.read(k)).hexdigest()==val for k,val in found.items())
    out={}
    with zipfile.ZipFile(C)as z:
        root='combined_errors/'
        def data(q):
            b=z.read(root+q)
            return json.loads(gzip.decompress(b)if q.endswith('.gz')else b)
        for row in z.read(root+'SHA256SUMS').decode().splitlines():
            h,k=row.split('  ',1)
            assert hashlib.sha256(z.read(root+k)).hexdigest()==h
        for dest,src in [('bank.json.gz','portable/donors.json.gz'),('heads.json.gz','portable/sources.json.gz'),('former.py','decide.py'),('main.json','model.json')]:
            store(dest,z.read(root+src))
        h=data('portable/sources.json.gz');bank=data('portable/donors.json.gz')['bank']
        spec=data('inputs.json.gz');assert h['sites']==spec['sites']
        ids={r['episode_index']:r for r in read(W/'dataset_split_v3.json')['episodes']}
        ready={};roster={};seen=set()
        with zipfile.ZipFile(io.BytesIO(z.read(root+'portable/images.zip')))as u:
            dig=data('portable/hashes.json')
            for mode in ('train','validation'):
                imgs=io.BytesIO()
                with zipfile.ZipFile(imgs,'w')as g:
                    for e in sorted(set(r['e']for r in spec['entries'].values()if r['split']==mode)):
                        k=f'e{e}.npz';b=u.read(k);assert hashlib.sha256(b).hexdigest()==dig[k]
                        grid,pose,image=unfold(b)
                        assert image not in seen and ids[e]['split']==mode and (str(e)in bank)==(mode=='train')
                        assert grid.shape==(2,14,14,32)
                        seen.add(image);roster[e]=dict(t=ids[e]['task_index'],split=mode,image=image)
                        info=zipfile.ZipInfo(k);g.writestr(info,b)
                store(mode+'_grid.zip',imgs.getvalue())
        assert len(roster)==len(seen)==228
        for k,a in spec['entries'].items():
            t,e,f=map(int,k.split(':'));assert a['t']==t and a['image']==roster[e]['image'] and t==roster[e]['t']
            fold=h['folds'][str(t)][f];m=h['models'][f'{t}:{f}']
            assert e not in fold['location'] and set(fold['motion'])==set(m['library'])
            assert set(fold['location']).isdisjoint(fold['motion']) and set(fold['location']+fold['motion'])=={int(i)for i in bank if roster[int(i)]['t']==t}
            if a['split']=='train':assert e in fold['motion'] and a['truth']==bank[str(e)]['points']
        for n in ['pilot']+[f'group{i:02d}'for i in range(89)]:
            block=data(n+'.json.gz')
            for r in block['data']:
                assert r['id']not in ready
                ready[r['id']]=r['pose']
        assert len(ready)==540
        for mode,n in [('train',372),('validation',168)]:
            look=list(csv.DictReader(io.StringIO(gzip.decompress(z.read(root+('training'if mode=='train'else mode)+'.csv.gz')).decode())))
            raw={(int(x['id']),int(x['k'])):x for x in look}
            assert len(raw)==len(look)==(6572 if mode=='train'else 5768)
            view=[];labels={};touched=set()
            for r in spec['jobs']:
                if r['split']!=mode:continue
                t,e,f,b,j=[r[k]for k in ('t','e','f','donor','id')]
                assert b in h['folds'][str(t)][f]['motion'] and e!=b
                a=spec['entries'][r['key']];L=1<<len(spec['sites'][str(t)])
                hits=[]
                for i in range(L):
                    q=raw[j,i+L-1]
                    bits=json.loads(q['goals'])
                    assert len(bits)==2+int(t==6) and int(q['hit'])==int(all(bits))
                    assert q['initial']==r['initial'][0] and int(q['donor'])==b
                    hits.append(int(q['hit']))
                labels[j]=dict(truth=a['truth'],y=hits)
                view.append(dict(id=j,t=t,e=e,f=f,donor=b,pose=ready[j],image=a['image'],orig=a['original'],equal=a['equal']))
                assert (e,b)not in touched;touched.add((e,b))
            assert len(view)==n and set(Counter(u['e']for u in view).values())=={2 if mode=='train'else 4}
            save(mode+'_obs.json.gz',view)
            save(mode+'_labels.json.gz',labels)
            print('PASS isolated',mode,n,'queries',len(set(u['e']for u in view)))
        save('roster.json',roster)
        # Build support exclusively using choices, before opening the comparison label tables.
        routes=data('routes.json.gz')['plans'];orig=data('portable/v1.json.gz')
        assert len(routes)==len(orig)==768
        masks=[];features=[]
        for x,v in zip(routes,orig):
            assert x['seed']==v['seed']and x['initial']==v['initial']and x['pose']==v['pose']
            t=x['t'];s=x['seed']
            for j,p in enumerate(x['variants']):
                a,_,q,_=v['routes'][4*j:4*j+4]
                assert a['arm']=='original'and q['arm']=='equal' and a['donor']==q['donor']==p['donor']
                group=sorted(set(p['mask'].values()))
                edges=[[i,k]for i in group for k in group if i<k and (i^k).bit_count()==1]
                masks.append([group,edges])
                features.append(dict(id=len(features),t=t,e=s,initial=x['initial'][0],view=V[j%4],f=j//4,pose=x['pose'],orig=a['xyz'],equal=q['xyz'],donor=a['donor']))
        save('exposure.json.gz',masks);save('dev_obs.json.gz',features)
        assert len(masks)==6144
        print('PASS selection saved',sha('exposure.json.gz'))
        runs=list(csv.DictReader(io.StringIO(gzip.decompress(z.read(root+'trials.csv.gz')).decode())))
        check={(int(r['seed']),V.index(r['view'])+int(r['fold'])*4,int(r['mask'])):r for r in runs}
        assert len(check)==len(runs)
        dev=[]
        for (g,edges),x in zip(masks,features):
            a={}
            for i in g:
                y=check.pop((x['e'],x['id']%8,i))
                assert x['initial']==y['initial'] and int(y['donor'])==x['donor']
                assert int(y['hit'])==int(all(json.loads(y['goals'])))
                a[i]=int(y['hit'])
            dev.append(a)
        assert not check
        save('dev_outcomes.json.gz',dev)
    store('dev_geo.json.gz',(A/'labels.json.gz').read_bytes())
    save('dev_checks.json',feature_map['grids'])
    assert len(set(r['images'][0] for r in read('dev_geo.json.gz'))-seen)==768
    print('PASS table consistency, raw predicates, no repeated images')
    names=['protocol.md','stage.py','support.py','roster.json','main.json','bank.json.gz','heads.json.gz','former.py','train_labels.json.gz','train_obs.json.gz','train_grid.zip']
    pin('train_inputs.json',names)
    pin('eval_inputs.json',['validation_labels.json.gz','validation_obs.json.gz','validation_grid.zip','dev_obs.json.gz','dev_outcomes.json.gz','exposure.json.gz','dev_geo.json.gz','dev_checks.json'])
    save('sources.json',{'combined_errors.zip':sha(C),'weight_features.zip':sha(F),'dataset_split_v3.json':sha(W/'dataset_split_v3.json')})
if __name__=='__main__':build()
