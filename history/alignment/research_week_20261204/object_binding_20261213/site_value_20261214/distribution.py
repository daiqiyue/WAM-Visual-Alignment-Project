"""Exploratory whole-layout routing motivated by the development end contrast.
Use every frozen slope and the old ties without refitting or threshold tuning."""
from value import *
def whole():
    cpu();check('trained.json');check('eval_inputs.json')
    answer={}
    for name in ('validation','dev'):
        val=name=='validation'
        obs=read(name+'_obs.json.gz');calls=read('fixed_predictions.json.gz'if val else 'calls.json.gz')
        choices=[]
        for r,k in zip(obs,calls):
            ix={key:former.select(signs(len(p))@p,[0,(1<<len(p))-1])for key,p in ((key,np.array(v))for key,v in k['p'].items())}
            assert ix['main']==k['choices']['whole']
            choices.append(ix)
        save(name+'_endpoint_masks.json.gz',choices)
        labels=read('validation_labels.json.gz'if val else 'dev_outcomes.json.gz')
        per=[]
        for r,ix in zip(obs,choices):
            i=r['id']
            y=labels[str(i)]['y'] if val else labels[i]
            y={j:v for j,v in enumerate(y)}if val else {int(j):v for j,v in y.items()}
            eq=y[0];orig=y[max(y)]
            z=dict(t=r['t'],e=r['e'],id=i,view=r.get('view','demo'),fold=r['f'],equal=eq,original=orig,oracle=max(eq,orig))
            for k,j in ix.items():
                assert j in (0,max(y))
                z.update({k+'_choose':int(j>0),k+'_ok':y[j],k+'_eq':y[j]-eq,k+'_old':y[j]-y[ix['main']],k+'_up':int(y[j]>eq),k+'_down':int(y[j]<eq)})
            per.append(z)
        table(name+'_endpoints.csv.gz',per)
        for key,items in ([(name,per)]if val else [('panel',per),('edited',[x for x in per if x['view']!='clean'])]+[(v,[x for x in per if x['view']==v])for v in V]):
            res=report(reduce(items,list(items[0])[5:]))
            res.update(n=len(items),counts={k:sum(int(x[k])for x in items)for k in list(items[0])[5:]})
            answer[key]=res
            c=res['counts']
            print(key,*[c[k]for k in ['equal','original','main_ok','wrist_ok','wrist_up','wrist_down','oracle']],*[round(res['results']['wrist_eq'][s]*100,4)for s in ('mean','lo','hi')])
    save('endpoints.json',answer)
if __name__=='__main__':whole()
