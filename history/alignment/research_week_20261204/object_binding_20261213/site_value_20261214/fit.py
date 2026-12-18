from spatial import Optics,learn
from value import *
def fit():
    cpu();check('lock.json');check('train_inputs.json')
    op=Optics().train();print('projection models',len(op.params))
    rs=op.inputs('train');ys=read('train_labels.json.gz')
    assert len(rs)==len(ys)==372
    print('coordinate replay mm',op.worst)
    def regress(data):
        return [learn(data,ys,op,b)for b in (True,False)]
    cv={t:regress([r for r in rs if r['t']!=t])for t in T}
    samples=[];check_old=[];jfit=[]
    for r,w in zip(rs,weights(rs)):
        v=ys[str(r['id'])]
        z,_=vectors(r,op,cv[r['t']])
        z['truth'],_=ceiling(r,op,v['truth'],True)
        a=coef(v['y'],len(z['truth']))
        samples.append((w,z,a))
        jfit.append(dict(id=r['id'],t=r['t'],e=r['e'],w=w,z=z,a=a))
        check_old.append((*old(r,op),v['y']))
    slope,stats=fit_slopes(samples)
    recovered=former.recover(check_old)[0]
    for x,y in zip(read('main.json')['coefficients'],recovered):
        assert np.max(abs(np.array(x)-y))<1e-8
    op.dump()
    save('training_scores.json.gz',jfit)
    out=dict(slope=slope,stats=stats,cv=cv,residual=regress(rs),worst=op.worst,models=len(op.params))
    save('coefficients.json',out)
    pin('trained.json',['coefficients.json','training_scores.json.gz','kernel.npz','lock.json'])
    print('PASS training',slope)
if __name__=='__main__':fit()
