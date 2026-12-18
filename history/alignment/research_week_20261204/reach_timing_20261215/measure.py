from tools0 import *
def describe(data):
    # Start-level resampling including all anchors, even those with no eligible appearance in a slice
    panel=csv0('native_episodes.csv')
    ans=[]
    for group in ['All','Edits',*CATS]:
        for subset in ['closes','alerts','exact']:
            armcols=['A_now','A_later','B_now','B_later']
            names=[f'{a}_{k}'for a in armcols for k in ['shift','gain','fit','residual']]
            extras=['A_shift','B_shift','A_gain','B_gain','same_now','same_later','interaction']
            keys=names+extras
            d=defaultdict(list)
            for r in panel:d[int(r['task']),r['initial']]=[]
            for a in data:
                if group not in ['All',a['group']]and not(group=='Edits'and a['group']!='Clean'):continue
                if subset=='alerts'and not a['alert']:continue
                if subset=='exact'and a['mark']!='exact':continue
                d[a['task'],a['initial']].append([a[k]for k in keys])
            mat=np.array([[np.r_[np.sum(d[t,i],axis=0)if d[t,i]else np.zeros(len(keys)),len(d[t,i])]for i in sorted(m for j,m in d if j==t)]for t in T])
            assert mat.shape[:2]==(6,4)
            w=mat.sum((0,1));count=int(w[-1])
            if not count:continue
            rng=np.random.default_rng(121516)
            index=rng.integers(4,size=(20000,6,4))
            b=mat[np.arange(6)[None,:,None],index].sum((1,2));b=b[b[:,-1]>0]
            bounds=np.quantile(b[:,:-1]/b[:,[-1]],[.025,.975],axis=0)
            for col,m,lo,hi in zip(keys,w[:-1]/count,*bounds):ans.append(dict(group=group,denominator=subset,n=count,stat=col,mean=m,lo=lo,hi=hi,resamples=len(b)))
    return ans
def run():
    check();lock=verify('motion.json');valid(read('panel.json'))
    roster={r['case']:r for r in lock['cases']};native=npget('verified_starts.npz')
    truth={r['case']:r for j in range(6)for r in read(f'side{j}.json')['rows']}
    raw={};seen=set();proof=[]
    for i in range(8):
        x=ar0(f'phys{i}.npz');m=json.loads(x.pop('meta').tobytes())
        assert m['lock']==code('motion.json')
        for z in m['items']:
            c=z['case'];a=z['arm']
            assert (c,a)not in seen;seen.add((c,a))
            r=roster[c];y=x[c+'_'+a];k=r['k']
            if a=='N':np.testing.assert_array_equal(y,native[c+'_wrist'][:len(y)])
            else:assert z['cmd']==r['arms'][a]['cmd']
            assert len(y)==r['stop']+1
            np.testing.assert_array_equal(y[:k+1],native[c+'_wrist'][:k+1])
            raw[c,a]=y[-1,:2]
            proof.append(dict(job=m['job'],**z))
    assert len(seen)==160
    data=[]
    for v in csv0('native_episodes.csv'):
        c=v['case'];t=int(v['task']);mark=v['learned_mark'];alert=c in roster
        if v['cl']=='':assert not alert;continue
        x=dict(case=c,task=t,group=v['group'],initial=v['initial'],mark=mark,alert=int(alert),k=v['learned'],cl=v['cl'],lead='',slot='',reference_mm='')
        if alert:
            r=roster[c];base=raw[c,'N']
            ref=(np.array(truth[c]['truth'])+np.array(truth[c]['offset']))[r['slot']]
            x.update(lead=r['cl']-r['k'],slot=r['slot'],reference_mm=1000*np.linalg.norm(base-ref))
        for a in ['A_now','A_later','B_now','B_later']:
            shift=gain=fit=residual=0.
            if alert:
                p=raw[c,a];delta=np.array(r['arms'][a]['model_delta'])
                shift=1000*np.linalg.norm(p-base);gain=x['reference_mm']-1000*np.linalg.norm(p-ref)
                fit=1000*np.linalg.norm(delta);residual=1000*np.linalg.norm(p-base-delta)
                assert abs(gain)<=shift+1.e-8
            x.update({a+'_shift':shift,a+'_gain':gain,a+'_fit':fit,a+'_residual':residual})
        for a in 'AB':
            for k in ['shift','gain']:x[a+'_'+k]=x[a+'_now_'+k]-x[a+'_later_'+k]
        for when in ['now','later']:x['same_'+when]=x['B_'+when+'_gain']-x['A_'+when+'_gain']
        x['interaction']=x['B_gain']-x['A_gain']
        data.append(x)
    assert len(data)==69
    results=describe(data)
    for r in results:
        if r['group']in ['All','Edits']and r['denominator']=='closes'and r['stat']in ['B_now_shift','B_later_shift','B_shift','A_gain','B_gain','same_now','interaction']:print(r['group'],r['stat'],*(round(float(r[k]),3)for k in ['mean','lo','hi']))
    table('terminal.csv',proof);table('movement.csv',data);table('effects.csv',results)
    files=take([F/n for n in ['terminal.csv','movement.csv','effects.csv','motion.json',*[f'phys{i}.npz'for i in range(8)]]]+[G/f'side{i}.json'for i in range(6)])
    put('motion_receipt.json',dict(job=job(),files=files,arms=len(proof),paired=len(data)))
    print('PASS movement')
if __name__=='__main__':run()