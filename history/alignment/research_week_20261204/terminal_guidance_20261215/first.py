from joint import *
from core import linesof
from rebuild import verify_trial
def main():
    check()
    v,x=next(linesof(F/'actions_pilot.bin'))
    q=next(d['final']for d in v['packets']if 'final'in d)
    print('dtypes',q['xdtype'],q['dtype'],q['result_dtype'],flush=True)
    prev=next(linesof(PRE/'actions_pilot.bin'))[0]
    k=next(i for i,d in enumerate(v['packets'])if 'final'in d)
    assert all(prev['packets'][k][p]==v['packets'][k][p]for p in ['p','seed','raw','proposal','requested','info'])
    b,i=verify_trial(load0('calibration.json'),v,x,db('reference.npz')[v['case']+'_commands'])
    print('PASS',len(b),i)
if __name__=='__main__':main()