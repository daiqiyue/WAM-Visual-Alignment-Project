import csv,json
from pathlib import Path
from hashlib import sha256
import numpy as np

HERE=Path(__file__).resolve().parent
def main():
    rr=[]
    for p in sorted(HERE.glob('direct_*/completed.json')):
        for r in json.loads(p.read_bytes())['rows']:
            cid=r['case'];gold,=(HERE.parent/'scene_retrieval_alignment').glob(f'direct_*/base/{cid}/verified.json')
            a=p.parent/'anchor'/cid/'actions.npy';b=gold.parent/'actions.npy'
            assert sha256(a.read_bytes()).hexdigest()==r['actions'] and sha256(b.read_bytes()).hexdigest()==r['base_actions']
            x,y=np.load(a),np.load(b)
            chunks=r['active_chunks']
            if chunks:
                k=chunks[0];np.testing.assert_array_equal(x[:k],y[:k])
                stop=min(k+8,len(x),len(y))
                assert stop>k and x.shape[1]==7
                np.testing.assert_array_equal(x[k:stop,2:],y[k:stop,2:])
                d=x[k:stop,:2]-y[k:stop,:2]
                err=float(np.sqrt(np.mean(d*d)));peak=float(np.max(np.abs(d)))
            else:
                np.testing.assert_array_equal(x,y);k=None;err=None;peak=None
            rr.append(dict(case=cid,category=r['category'],first_chunk=k,first_packet_xy_rms=err,first_packet_xy_peak=peak,
                active_chunks=len(chunks),prefix_exact=True,outcome_changed=r['success']!=r['base']))
    assert len(rr)==40
    out=HERE/'results/paired_commands.csv'
    with out.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rr[0]));writer.writeheader();writer.writerows(rr)
    for label in ('Clean','OOD'):
        vals=[v['first_packet_xy_rms'] for v in rr if (v['category']=='Clean')==(label=='Clean') and v['active_chunks']]
        print(label,len(vals),np.median(vals))
if __name__=='__main__':main()
