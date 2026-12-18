"""CPU comparison of the deployment block construction with the clean simulation equations."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .direct import HERE,FIRST,load_bank,choose,block,W

def read(f):return json.loads(f.read_bytes())

def main():
    params_dir,=FIRST.glob('GPU_*/verified.json')
    params=read(params_dir.parent/'coefficients.json');pred=read(params_dir.parent/'validation_predictions.json')
    n=0
    for t in range(10):
        bank=load_bank(t)
        clean=read(W/'causal_approach/CPU_7551412'/f'task_{t}.json')
        for r in clean:
            if r['split']!='validation':continue
            first=np.asarray(r['observations'][0],dtype=np.float64)
            for a in ('prior','dino','dino_shuffled'):
                est=np.array(params[str(t)]['arithmetic_mean'] if a=='prior' else pred[str(r['episode'])][a])
                source=choose(bank,first,est)
                d=[]
                for b in bank:
                    diff=(first[:3]-est)-(b['pose'][0,:3]-b['point'])
                    rot=(Rotation.from_rotvec(first[3:6])*Rotation.from_rotvec(b['pose'][0,3:6]).inv()).magnitude()
                    d.append(diff@diff+(.10*rot)**2)
                assert source['e']==bank[np.argmin(d)]['e']
                for k in range(0,len(source['cmd']),8):
                    now=np.array(r['observations'][min(len(r['observations'])-1,k//8)])
                    true=[]
                    for j in range(k,min(k+8,len(source['cmd']))):
                        fraction=min(1,k/source['contact'])
                        # Match the original grouping of additions in the clean code.
                        shift=(1-fraction)*(first[:3]-source['pose'][0,:3])+fraction*(est-source['point'])
                        if source['use_receiver'] and k>source['contact']:
                            u=min(1,(k-source['contact'])/max(1,source['release']-source['contact']))
                            shift=(1-u)*(est-source['point'])+u*source['receiver_shift']
                        delta=source['pose'][k,:3]+shift-now[:3]
                        rot=(Rotation.from_rotvec(source['pose'][k,3:6])*Rotation.from_rotvec(now[3:6]).inv()).as_rotvec()
                        reg=np.clip(.25*np.r_[delta/.05,rot/.5],-.4,.4)
                        v=source['cmd'][j].copy();v[:6]=np.clip(v[:6]+reg,-1,1);true.append(v)
                    emitted=block(source,first,now,est,k)
                    emitted[:,6]=np.where(emitted[:,6]<.5,1,-1)
                    np.testing.assert_array_equal(emitted,np.array(true));n+=len(true)
    (HERE/'command_contract.json').write_text(json.dumps(dict(physical_commands_exact=n,clean_episodes=70,arms=3,score='implementation test only'),indent=2))
    print('physical commands exact',n)
if __name__=='__main__':main()
