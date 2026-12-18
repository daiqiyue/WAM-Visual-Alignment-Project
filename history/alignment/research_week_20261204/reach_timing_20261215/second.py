from route import *
from detector import stream
def run():
    check();m=verify('route_lock.json');f=verify('frozen.json')
    y=verify('sites.json')['cases'];p=get0('cohort.json')
    assert p['files'][str(F/'cohort.npz')]==code('cohort.npz')
    x=ar0('cohort.npz');w=old.npget('weights.npz');tr=old.npget('actions.npz')
    step=[];rs=[]
    for r in p['cases']:
        c=r['case'];t=r['task'];cfg=m['tasks'][str(t)]
        lib,h=reference(cfg['ids'],tr,t)
        u=x[c+'_u'];obs=x[c+'_p'];assert digest(u)==r['cmd']
        path=np.zeros((r['last']+1,3));path[::8]=obs[:,:3]
        motor=stream(u,t,f)[0]['learned']
        a=trace(lib,model(t,w)['mean'],path,u,np.array(y[c]['sites']),h)
        row=dict(case=c,task=t,initial=r['initial'],group=r['group'],motor=motor,open_packets=len(a))
        assert len(a)==r['last']//8
        for j,k in enumerate(arms):
            where=next((i for i,z in a if z[j]>cfg['limits'][j]),None)
            row.update({k:where,k+'_max':top(a)[j],k+'_norm':top(a)[j]/cfg['limits'][j]})
        rs.append(row)
        for k,v in a:step.append(dict(case=c,step=k,**dict(zip(arms,v))))
    assert len(rs)==84
    table('second_cases.csv',rs);table('second_steps.csv',step)
    put('second_locked.json',dict(files=take([F/n for n in ['second_cases.csv','second_steps.csv','cohort.json','sites.json','second.py']]),job=job()))
    print('PASS frozen transfer',len(rs),len(step))
if __name__=='__main__':run()