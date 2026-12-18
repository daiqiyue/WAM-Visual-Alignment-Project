from study import *
from geometry import digest,displacement
import numpy as np
M=D/'projection'
def contract():
    return hashes([M/n for n in ['plan.md','freeze.py','driver.sbatch','worker.py','assess.py']]+[D/n for n in ['control.py','study.py','execution_lock.json','protocol.md','projected.json.gz','projection_lock.json','routes.json.gz','assay.py','mixture.js','reference_coordinates.json.gz','library.json']])
def main():
    cpu()
    assert contract()==read(M/'lock.json')
    v=read('projection_lock.json')
    assert v['sha']==sha(D/'projected.json.gz') and v['contract']=={n:sha(D/n) for n in v['contract']}
    pred={(z['seed'],z['index']):z for z in read('projected.json.gz')}
    assert len(pred)==6144
    new=[]
    for c in read('routes.json.gz'):
        tmp=[]
        for i in range(8):
            x=c['routes'][i*3];r=pred.pop((c['seed'],i))
            assert x['donor']==r['donor']and np.array_equal(np.array(r['xyz'])[:,2],np.array(x['xyz'])[:,2])
            assert digest(displacement(x['donor'],np.array(c['pose']),np.array(r['xyz'])))==r['field']
            tmp.append(dict(x,arm='projected',xyz=r['xyz'],field=r['field']))
        new.append(dict(c,routes=tmp))
    assert not pred
    save(M/'proposals.json.gz',new)
    save(M/'ready.json',dict(lock=sha(M/'lock.json'),proposals=sha(M/'proposals.json.gz'),n_decisions=6144))
    print('PASS 6144 pre-computed projections')
if __name__=='__main__':
    if sys.argv[1]=='pin':save(M/'lock.json',contract())
    else:main()
