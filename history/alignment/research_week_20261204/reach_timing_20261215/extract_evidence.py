from tools0 import *
def prepare():
    check();guard();verify('exchange.json')
    tr=old.npget('actions.npz');d=ar0('clean.npz');lib=old.npget('weights.npz')
    a=npget('verified_starts.npz');b=ar0('cohort.npz')
    yy=read('named_sites.json')['cases'];yz=get0('sites.json')['cases']
    us={r['case_id']:tape(r)[2]for r in read('panel.json')['cases']}
    z={}
    for q,opt in get0('route_lock.json')['tasks'].items():
        z['mean'+q]=lib['t'+q+'_actual'][:,::2].mean(axis=0)
        for e in opt['ids']:
            k=f'e{e}_';cl=int(np.where(tr[k+'cmd'][:,6]>0)[0][0])
            z[k+'path']=tr[k+'pose'][:cl+1,:3]
            z[k+'pick']=tr[k+'pose'][tr[k+'ix'][::2],:2]
    for r in csv0('route_cases.csv')+csv0('second_cases.csv'):
        c=r['case']
        if c.isdecimal():
            p=d['e'+c+'_p'][::8,:3];y=d['e'+c+'_sites'];u=d['e'+c+'_u']
        elif c in us:
            p=a[c+'_wrist'][::8];y=np.array(yy[c]['sites']);u=us[c]
            if r['motor']!='':z[c+'_exact']=a[c+'_wrist'][:int(np.where(u[:,6]>0)[0][0])+1]
        else:
            p=b[c+'_p'][:,:3];y=np.array(yz[c]['sites']);u=b[c+'_u']
        assert c+'_u'not in z
        z[c+'_u']=u;z[c+'_y']=y;z[c+'_p']=p[:int(r['open_packets'])+1]
    v=io.BytesIO();np.savez_compressed(v,**z)
    put('evidence.npz',v.getvalue())
    print('PASS export',len(z),len(v.getvalue()))
if __name__=='__main__':prepare()