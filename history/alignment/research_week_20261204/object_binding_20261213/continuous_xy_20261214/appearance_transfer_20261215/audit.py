"""Independent block re-tabulation with integer matched counts and multinomial weights."""
from estimand import *
def run():
    cpu()
    roster=read('cases.json')
    assert [(r['t'],r['seed'])for r in roster['cases']]==[(t,1215040000+t*1000+j)for t in T for j in range(128)]
    assert len(roster['configs'])==32
    levels=['clean','light','texture','sensor']
    hits={};repeat=0;commands=0
    db={'continuous':0,'kernel':1,'exchanged':2}
    for path in ['accept.npz']+[f'batch{k:03d}.npz'for k in range(32)]+[f'swap/record{k:02d}.npz'for k in range(32)]:
        with np.load(D/path)as z:
            items=json.loads(z['json'].tobytes())['rows'];raw=z['commands']
        i=0
        for r in items:
            s=r['seed'];t=r['t'];j=r['index']
            if 'runs'in r:
                runs=list(zip(['continuous','kernel'],r['runs']))
                assert len(r['runs'])==2
                if 'replays'in r:assert r['runs']==r['replays'][::-1];repeat+=2
            else:
                runs=[('exchanged',r['run'])]
                if 'repeat'in r:assert r['repeat']==r['run'];repeat+=1
            for key,y in runs:
                uid=(s,j,key)
                assert uid not in hits and 1215040000+t*1000<=s<1215040128+t*1000
                assert int(all(y['goals']))==y['hit'] and len(y['goals'])==2+(t==6)
                n=y['steps']
                assert hashlib.sha256(raw[i:i+n].tobytes()).hexdigest()==y['cmd']
                hits[uid]=y;i+=n
        assert i==len(raw)
        commands+=i
    assert len(hits)==18432 and repeat==18
    seen=set()
    for r in rows('rollouts.csv.gz')+rows('swap/trials.csv.gz'):
        k=(int(r['seed']),4*int(r['fold'])+levels.index(r['view']),r['arm'])
        assert k not in seen;seen.add(k)
        y=hits[k]
        assert all(r[q]==y[q]for q in ['cmd','terminal','initial','field'])
        assert int(r['steps'])==y['steps'] and y['donor']==int(r['donor']) and r['goals']==''.join(map(str,y['goals']))
    assert set(hits)==seen
    x=np.zeros((6,128,2,4,3),np.int64)
    for t0,t in enumerate(T):
        for s in range(128):
            for j in range(8):
                g=[hits[1215040000+t*1000+s,j,a]for a in db]
                for f in ['donor','initial','cap']:assert len(set(r[f]for r in g))==1
                x[t0,s,j//4,j%4]=[int(all(r['goals']))for r in g]
    weights=np.zeros((20000,32))
    rng=np.random.Generator(np.random.PCG64(15122695))
    for k in range(len(weights)):
        weights[k]=np.bincount(rng.choice(32,32),minlength=32)
    errors=[]
    for i,(a,b)in enumerate([(0,1),(0,2),(2,1)]):
        check=rows('contrasts.csv') if not i else rows('swap/gaps.csv')[6*(i-1):6*i]
        assert len(check)==6
        for j,p in enumerate(check):
            v=slice(j,j+1)if j<4 else slice(1,None)
            y=x[:,:,:,v,a];z=x[:,:,:,v,b]
            d=(y-z).sum((2,3))
            if j==5:d-=3*(x[:,:,:,0,a]-x[:,:,:,0,b]).sum(2)
            else:
                assert int(p['n'])==y.size and int(p['continuous'])==y.sum() and int(p['kernel'])==z.sum()
                assert (y>z).sum()==int(p['wins']) and (y<z).sum()==int(p['losses'])
            bins=np.array([d[:,k:k+4].sum()for k in range(0,128,4)])
            bounds=np.quantile(weights@bins*100/y.size,[.025,.975])
            errors.extend(abs(np.array([int(d.sum())*100/y.size,*bounds])-np.array([p[q]for q in ('pp','lower','upper')],float)))
    assert max(errors)<1e-9
    acts=read('verification.json');swap=read('swap/audit.json')
    assert commands==acts['steps']+swap['steps']
    assert read('findings.json')['criterion']==all(float(p['lower'])>0 for p in rows('contrasts.csv')[4:])
    put('audit.json',dict(count=len(hits),controls=commands,repeats=repeat,checked_values=len(errors),max_discrepancy_pp=max(errors)))
    print('PASS independent integer bootstrap, full unmatched and paired margins',len(hits),commands,max(errors))
if __name__=='__main__':run()
