from pathlib import Path
import hashlib,json,sys
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
out=Path(sys.argv[1]).resolve();files={};training=[];validation=[]
for t in range(10):
    d=out/f'task_{t}';v=json.loads((d/'verified.json').read_bytes());training+=v['train_ids'];validation+=v['val_ids']
    for f,k in [('library.npz','bank'),('validation_labels.json','labels')]:
        assert sha(d/f)==v[k];files[str(d/f)]=v[k]
assert len(set(training))==len(training)==308 and len(set(validation))==len(validation)==70 and not set(training)&set(validation)
(out/'verified.json').write_text(json.dumps(dict(train=308,val=70,files=files),indent=2))
