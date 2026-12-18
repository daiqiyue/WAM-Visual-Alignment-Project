from geometry import *
def floors():
    cpu()
    cases,labs=plans()
    bank,meta=sources()
    rc=read('reference_coordinates.json.gz')
    assert read('reconstruction.json')['reference']==hashfile('reference_coordinates.json.gz')
    alt={(r['seed'],r['index']):np.array(r['original'])for r in rc}
    assert len(alt)==6144
    loc={(int(r['seed']),int(r['fold'])*4+V.index(r['view']),r['arm']):float(r['path_mm2'])for r in rows('localization.csv.gz')}
    out=[];total=0
    for q,l in zip(cases,labs):
        t=q['t'];s=q['seed'];truth=np.array(l['truth'])
        sites=meta[str(t)]['sites']
        masks=np.stack([np.array(x)for x in itertools.product([False,True],repeat=len(sites))])
        m=np.zeros((len(masks),len(truth),1),bool)
        for j,ids in enumerate(sites):m[:,ids,0]=masks[:,j:j+1]
        for i in range(8):
            east=q['routes'][3*i:3*i+3]
            eq=np.array(east[0]['xyz'])
            original=alt[s,i]
            w,_,cap=weights(east[0]['donor']);w=w[:cap:8,1:]
            candidates=np.where(m,original,eq)
            val=np.square(w@((candidates-truth)[:,:,:2]*1000)).sum(-1).mean(-1)
            total+=len(val)
            assert abs(val[0]-loc[s,i,'equal'])<1e-7
            row=dict(task=t,seed=s,fold=i//4,view=V[i%4],n_masks=len(masks),original_mm2=val[-1],minimum_mm2=val.min(),equal_mm2=val[0])
            for arm in ('continuous','kernel'):
                q2=loc[s,i,arm];d=val.min()-q2
                row[arm+'_advantage']=d
                row[arm+'_beats']=int(d>1.e-9)
            out.append(row)
    assert len(out)==6144 and total==57344
    table('geometry_floor.csv.gz',out)
    print('PASS exhaustive geometric comparisons',total)
def mechanism():
    cpu()
    cut={(x['seed'],x['fold'],x['view']):x for x in rows('geometry_floor.csv.gz')}
    loc={(x['seed'],x['fold'],x['view'],x['arm']):x for x in rows('localization.csv.gz')}
    data=rows('action_change.csv.gz');summary=[];strata=[];joined=[]
    for a,b in PAIRS:
        p1,p2=A[a],A[b]
        for x in data:
            if x['first']!=p1 or x['second']!=p2:continue
            idx=x['seed'],x['fold'],x['view']
            l=loc[idx+(p1,)];r=loc[idx+(p2,)]
            delta=float(l['path_mm2'])-float(r['path_mm2'])
            status=int(x['hit_first'])-int(x['hit_second'])
            joined.append(dict(**x,delta_mm2=delta,location_delta=float(l['xy_mm2'])-float(r['xy_mm2']),effect=status,lower_error=int(delta<0),
                     opposite=int(status*delta>0),beyond=int(cut[idx][p1+'_beats']),same_motion=int(l['changed_motion']=='0')))
        for v in V[:5]:
            select=[x for x in joined if x['first']==p1 and x['second']==p2 and (x['view']==v or (v=='edited'and x['view']!='clean'))]
            assert len(select)==(4608 if v=='edited'else 1536)
            f=lambda k:np.array([float(x[k])for x in select])
            hits=f('effect');d=f('delta_mm2');div=f('diverged_10mm')
            arr=np.array([f(k) for k in ['first_arm_rms','shared_arm_rms','shared_peak_mm']])
            assert np.all(arr>=0)and np.isfinite(arr).all()
            hard=(f('beyond')>0)
            summary.append(dict(part=v,first=p1,second=p2,n=len(d),flips=int((hits!=0).sum()),opposite=int(f('opposite').sum()),improved=int((d<0).sum()),beyond=int(hard.sum()),
                first_arm_median=np.median(arr[0]),shared_arm_median=np.median(arr[1]),common_peak_median_mm=np.median(arr[2]),ever_10mm=int(div.sum()),all_identical=int((f('first_command_change')<0).sum())))
            for label,keep in [('better_geometry',d<0),('not_better',d>=0),('beats_floor',hard),('within_floor',~hard),('same_donor',f('same_motion')==1),('new_donor',f('same_motion')==0)]:
                change=hits[keep]
                strata.append(dict(part=v,first=p1,second=p2,criterion=label,n=len(change),gain=int((change>0).sum()),lost=int((change<0).sum()),net=int(change.sum()),
                                   contribution_pp=100*change.sum()/len(d)))
    assert len(joined)==18432
    table('geometry_and_action.csv.gz',joined);table('conditional_counts.csv',strata);table('changes.csv',summary)
    print('PASS descriptive strata',len(joined))
if __name__=='__main__':floors();mechanism()
