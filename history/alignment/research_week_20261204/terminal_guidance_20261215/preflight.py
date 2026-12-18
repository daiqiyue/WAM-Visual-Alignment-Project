from joint import *
from anchors import streams
from rebuild import verify_trial
from grasp_field import params
def main():
    check()
    cfg=load0('calibration.json');roles=load0('roles.json');order=['pilot',*map(str,range(71))]
    cases=0;n=0;blocks=0;edt=0;eq=np.testing.assert_array_equal
    with np.load(F/'reference.npz',allow_pickle=False)as f:
        for tag in order:
            if not(F/f'done_{tag}.json').exists():continue
            confirm(f'done_{tag}.json');cases+=1
            for v,x in streams(tag):
                c=v['case'];t=v['task'];p=roles['cases'][c]
                assert p['task']==t
                mu,pts,w=params(cfg,t,v['geometry']['sites'])
                rows0,k=verify_trial(cfg,v,x,f[c+'_commands'])
                if k is not None:
                    z=v['packets'][k//8]['info']
                    eq(pts['ALCB'.index(v['arm']),z['slot']],z['point'])
                n+=1;blocks+=len(rows0);edt+=sum(r['active']for r in rows0)
    print('PASS preflight',n,'trajectories,',blocks,'blocks,',edt,'active blocks')
    assert n==4*cases
if __name__=='__main__':main()
