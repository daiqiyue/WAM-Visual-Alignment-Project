from spatial import Optics
from value import *
def evaluate():
    cpu();check('lock.json');check('train_inputs.json');check('trained.json')
    op=Optics().restore();source=op.inputs('validation')
    model=read('coefficients.json');old_beta=read('main.json')['coefficients']
    preds=[predict(r,op,model,old_beta)for r in source]
    save('fixed_predictions.json.gz',preds)
    print('held-out predictions saved',sha('fixed_predictions.json.gz'),op.worst)
    check('eval_inputs.json')
    labels=read('validation_labels.json.gz')
    data=[];long=[]
    for r,rec in zip(source,preds):
        t,e,i=r['t'],r['e'],r['id']
        g,w,d,m=base(r,op);v=labels[str(i)];y=np.asarray(v['y']);a=coef(y,len(g))
        z,local_true=ceiling(r,op,v['truth'],True)
        p=dict(rec['p'],truth=calibrated(z,model['slope']['truth']))
        truth=np.array(v['truth'])[:,:2]*1000-m
        rw=rec['u'];var=a@a
        q=dict(id=i,t=t,e=e,f=r['f'],donor=r['donor'],equal=y[0],original=y[-1],best=y.max(),best_main=y[choose(a)],active=int(var>0),power=var)
        for name,u in [('mid',np.zeros_like(rw)),('new',rw),('orig',d/2),('equal',-d/2)]:
            err=truth-u
            q['mm2_'+name]=np.mean(local(g,err,err))
            q['wmm2_'+name]=np.sum((w@err)**2)/len(w)
        for k,b in p.items():
            md=choose(b);loss=(b-a)@(b-a);ref=p['main']
            q.update({k+'_mask':md,k+'_ok':y[md],k+'_loss':loss,k+'_zero':loss-var,k+'_main':loss-(ref-a)@(ref-a),k+'_eq':y[md]-y[0],k+'_vs_main':y[md]-y[choose(ref)],k+'_cross':a@b,k+'_ss':b@b,k+'_abseffect':np.sum(abs(a)*np.sign(a*b)),k+'_w':int(y[md]>y[0]),k+'_l':int(y[md]<y[0])})
        for s,ref in [('wrist',z),('xy',local_true)]:
            est=rec['z'][s]
            q[s+'_geometry_zero']=ref@ref
            q[s+'_geometry']=(est-ref)@(est-ref)-ref@ref
        for j in range(len(g)):
            long.append(dict(id=i,t=t,e=e,site=j,true_a=a[j],geometric_z=z[j],**{k:c[j]for k,c in p.items()}))
        q['mm2_change']=q['mm2_new']-q['mm2_mid']
        q['wmm2_change']=q['wmm2_new']-q['wmm2_mid']
        data.append(q)
    table('full.csv',data);table('sites.csv',long)
    res=report(reduce(data,list(data[0])[5:]));rr=res['results']
    gate=bool(rr['wrist_zero']['hi']<0 and rr['wrist_main']['mean']<0)
    res.update(pass_prediction=gate,launch=bool(gate and rr['wrist_eq']['lo']>0),projection_max_mm=op.worst)
    counts={k:sum(int(x[k])for x in data)for k in ['equal','original','best','best_main','active']+[k+suffix for k in ALL for suffix in ('_ok','_w','_l')]}
    res.update(counts=counts);save('full_summary.json',res)
    for key in ['wrist_loss','zero_loss','main_loss','wrist_zero','wrist_eq','truth_zero','wmm2_change']:
        print(key,*[round(rr[key][k],10)for k in ('mean','lo','hi')])
    print(counts)
    assert [counts[k]for k in ('equal','original','main_ok','best_main','best')]==[133,128,131,138,140]
    assert abs(rr['zero_loss']['mean']-.0170627)<1e-6 and abs(rr['main_loss']['mean']-.0173305)<1e-6
    print('PASS exact baseline reproduction. Gate',res['launch'])
if __name__=='__main__':evaluate()
