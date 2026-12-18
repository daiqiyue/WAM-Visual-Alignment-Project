"""Array-only verification of raw trajectory packets. Does not load the simulator."""
from geometry import *
def loadblock(n):
    with np.load(D/n,allow_pickle=False)as h:
        record=json.loads(h['json'].tobytes())
        cmd=h['commands'];pos=h['wrist']
    assert np.isfinite(cmd).all() and np.isfinite(pos).all()
    assert cmd.ndim==2 and cmd.shape[1]==7 and pos.ndim==2 and pos.shape[1]==8
    return record,cmd,pos
def commands(bank,reg,poses,n):
    # Vectorized reproduction of the individual command packets, including clipping.
    ks=np.arange(0,n,8)
    assert len(poses)==len(ks)
    desired=bank['pose'][ks]
    rot=(Rotation.from_rotvec(desired[:,3:6])*Rotation.from_rotvec(poses[:,3:6]).inv()).as_rotvec()
    d=np.column_stack(((desired[:,:3]+reg[ks]-poses[:,:3])/.05,rot/.5))
    corr=np.clip(.25*d,-.4,.4)
    replay=bank['cmd'][:n].copy()
    replay[:,:6]=np.clip(replay[:,:6]+np.repeat(corr,8,axis=0)[:n],-1,1)
    return replay
def rms(x):return np.sqrt((x*x).sum(axis=1).mean())
def packet_effect(a,b):
    (cmd,obs),(cmd0,obs0)=a,b
    n=min(len(cmd),len(cmd0));m=min(len(obs),len(obs0))
    e=cmd[:n]-cmd0[:n];disp=1000*np.linalg.norm(obs[:m,:3]-obs0[:m,:3],axis=1)
    assert disp[0]==0 and not np.any(e[:,6]) and n>=8
    when=lambda r:int(np.flatnonzero(r)[0])if np.any(r)else -1
    return dict(shared_steps=n,first_command_change=when(np.any(e!=0,axis=1)),first_arm_rms=rms(e[:8,:6]),shared_arm_rms=rms(e[:,:6]),
                shared_peak_mm=np.max(disp),diverged_10mm=int(np.max(disp)>=10),packet_10mm=when(disp>=10))
def decode(keys,require=True):
    cases,labels=plans();bank,_=sources()
    locations={q['seed']:q for q in cases}
    receipt=hashfile('ready.json')+':'+hashfile('execution_lock.json')
    seen=set();log=[];cmp=[];dig={};ncmd=npos=nrep=0;mx=0.
    for k in keys:
        path='accept.npz'if k==-1 else f'batch{k:03d}.npz'
        data,cmd,poses=loadblock(path);dig[path]=hashfile(path)
        assert data['stamp']==receipt
        assert len(data['rows'])==(6 if k==-1 else 186 if k==0 else 192)
        start=i=0
        for row in data['rows']:
            t=row['t'];s=row['seed'];q=locations[s];v=np.array(q['pose'])
            assert t==q['t'] and (s-1215040000-t*1000)//4==max(k,0) and (k!=-1 or s%1000==0)
            j=row['index'];assert 0<=j<8 and (s,j)not in seen
            seen.add((s,j));fold=j//4;view=V[j%4]
            if k==-1:
                assert row['runs']==row['replays'][::-1] and j==0
                nrep+=2
            else:assert 'replays'not in row
            routes=q['routes'][3*j+1:3*j+3]
            assert len(row['runs'])==len(routes)==2
            raw=[];results=[]
            for arm,r,x in zip(A[1:],row['runs'],routes):
                n=r['steps'];pack=(n+7)//8;donor=x['donor'];b=bank[donor]
                assert arm==x['arm']and donor==r['donor']==routes[0]['donor'] and x['appearance']==view and x['fold']==fold
                assert r['field']==x['field']and r['initial']==q['initial'][0]
                assert 0<n<=r['cap']==min(520,len(b['cmd']))and (r['hit']or r['done']or n==r['cap'])
                goals=r['goals'];assert len(goals)==2+int(t==6)and r['hit']==int(all(goals))
                seq=cmd[start:start+n];obs=poses[i:i+pack];i+=pack;start+=n
                assert digest(seq)==r['cmd']and np.array_equal(obs[0],v)
                reg=displacement(donor,v,np.array(x['xyz']))
                assert digest(reg)==r['field']
                new=commands(b,reg,obs,n)
                err=np.max(np.abs(seq-new))
                mx=max(mx,float(err))
                assert err<1e-8 and np.array_equal(seq[:,6],b['cmd'][:n,6])
                raw.append((seq,obs))
                cause='success'if r['hit']else ('environment_stop' if r['done']and n<r['cap']else 'limit')
                bits=''.join(map(str,goals))
                z=dict(task=t,seed=s,fold=fold,view=view,arm=arm,donor=donor,success=r['hit'],steps=n,cap=r['cap'],
                    stop=cause,goals=bits,goal1=goals[0],goal2=goals[1],stove=goals[2]if t==6 else '',
                    initial=r['initial'],cmd=r['cmd'],field=r['field'],terminal=r['terminal'],job=data['job'],source=path)
                log.append(z);results.append(z)
            for a,b in [(0,1)]:
                cmp.append(dict(task=t,seed=s,fold=fold,view=view,first=A[a+1],second=A[b+1],donor=routes[0]['donor'],
                       hit_first=results[a]['success'],hit_second=results[b]['success'],**packet_effect(raw[a],raw[b])))
        assert len(cmd)==start and len(poses)==i
        ncmd+=start;npos+=i
    if require:
        assert len(seen)==6144 and nrep==12 and len(log)==12288 and len(dig)==33
    return log,cmp,dict(files=dig,trials=len(log),replays=nrep,steps=ncmd,packets=npos,max_command_error=mx)
def run():
    cpu()
    log,comparison,info=decode([-1]+list(range(32)))
    table('rollouts.csv.gz',log);table('action_change.csv.gz',comparison)
    put('verification.json',info)
    print('PASS raw actions',info['trials'],info['replays'],info['steps'],info['packets'],info['max_command_error'])
if __name__=='__main__':run()
