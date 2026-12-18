"""CPU-only stronger references from already computed clean teacher features."""
from pathlib import Path
import hashlib
import json
import os
import torch
from torch.nn import functional as F
from v6.data import Windows
from v33.common import ROOT,now,sha,write

BASE=ROOT/'alignment/v44'
CACHE=ROOT/'alignment/v6/cache/theia/c91c89f743135cbc'


def main():
    torch.set_num_threads(1);assert not torch.cuda.is_initialized()
    identity=json.loads((CACHE/'identity.json').read_text())
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    assert identity_hash[:16]==CACHE.name and identity['revision']=='90eaf9cf0bf1c709d525862125e72ce12aed901c'
    assert identity['dataset_split']==json.loads((ROOT/'dataset_split_v3.json').read_text())['identity_sha256']
    protocol=json.loads((BASE/'outputs/delta_smallfit512_attempt1/warm_theia/seed0/protocol.json').read_text())
    floors=torch.tensor(json.loads((BASE/'calibration.json').read_text())['target_RMS_floor_per_camera'])
    sources={};cached={}
    def read_window(data,index):
        spec=data.spec(index);table,frames=data.episode(spec['episode_index']);features=[]
        for offset in [0,2]:
            cameras=[]
            for view,camera in enumerate(['image','wrist_image']):
                frame=min(spec['frame']+offset,len(frames[camera])-1)
                path=CACHE/f"{data.split}_e{spec['episode_index']}_f{frame}_v{view}.pt"
                assert path.exists(),'No GPU fallback or new teacher encoding allowed: '+str(path)
                if str(path) not in cached:
                    payload=torch.load(path,map_location='cpu',weights_only=False)
                    assert payload['teacher_identity']==identity_hash
                    assert payload['feature'].shape==(14,14,768)
                    assert payload['rgb_sha256']==hashlib.sha256(frames[camera][frame].tobytes()).hexdigest()
                    cached[str(path)]=payload['feature'].float();sources[str(path)]=sha(path)
                cameras.append(cached[str(path)])
            features.append(torch.stack(cameras))
        return dict(sample=f"episode{spec['episode_index']}:frame{spec['frame']}",current=features[0],future=features[1],
            valid=spec['frame']+2<len(table),episode=spec['episode_index'])
    train_data,validation_data=Windows('train'),Windows('validation')
    train=[read_window(train_data,i) for i in range(4)]
    validation=[read_window(validation_data,i) for i in protocol['validation_indices']]
    assert len(validation)==20 and not {r['episode'] for r in train}&{r['episode'] for r in validation}
    assert all(r['valid'] for r in train+validation)
    template=torch.stack([r['future']-r['current'] for r in train]).mean(0)
    camera_mean=template.mean(dim=(1,2),keepdim=True)
    results=[]
    for split,values in [('train_in_sample',train),('heldout_validation',validation)]:
        expected=json.loads((BASE/'outputs/delta_smallfit512_attempt1/warm_theia/seed0'/('train_probe_00512.json' if split=='train_in_sample' else 'validation_00512.json')).read_text())
        assert [r['sample'] for r in values]==[r['sample'] for r in expected['samples']]
        for name,prediction in [('zero_change',torch.zeros_like(template)),('train4_mean_patch_delta',template),('train4_mean_camera_vector',camera_mean.expand_as(template))]:
            measures=[]
            for row in values:
                target=row['future']-row['current'];denom=torch.maximum(target.square().mean(dim=(1,2,3)).sqrt(),floors)
                errors=((prediction-target)/denom[:,None,None,None]).square().mean(dim=(1,2,3))
                cosine=F.cosine_similarity(row['current']+prediction,row['future'],dim=-1).mean(dim=(1,2))
                measures.append(dict(sample=row['sample'],MSE=float(errors.mean()),external_MSE=float(errors[0]),wrist_MSE=float(errors[1]),
                    teacher_future_cosine_external=float(cosine[0]),teacher_future_cosine_wrist=float(cosine[1])))
            results.append(dict(split=split,reference=name,windows=len(values),episodes=len({r['episode'] for r in values}),
                mean_MSE=sum(r['MSE'] for r in measures)/len(measures),rows=measures))
    assert not torch.cuda.is_initialized()
    write(BASE/'constant_delta_baseline.json',dict(status='completed_CPU_cache_only',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        teacher_identity=identity_hash,template_fitted_train_windows=4,template_fitted_train_episodes=4,
        results=results,teacher_cache_sources=sources,source_script_sha256=sha(__file__),
        teacher_model_loaded=False,GPU_compute=False,new_teacher_encodings=0,new_training_updates=0,new_rollouts=0,
        interpretation='Mean-delta targets fitted only4cleantrainingwindows. Validation disjoint. Teacherfuturecosine is for teacher-based reference, not student readout. Original null qualification gate unchanged; this reference helps avoid claiming sample-specific future prediction from a generic drift fit.'))


if __name__=='__main__':main()
