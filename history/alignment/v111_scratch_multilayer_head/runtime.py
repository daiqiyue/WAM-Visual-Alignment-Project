"""Frozen-C0 readout baseline, separate from the active alignment experiment."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from v33.common import write
from v7.runtime import WarmRuntime
from .head import ScratchMultiLayerHead,LAYERS


class Runtime:
    def __init__(self,out,p):
        self.out=Path(out)
        self.encoder=WarmRuntime(self.out/'C0','warm_baseline',0,inference=True)
        self.encoder.model.eval().requires_grad_(False)
        self.encoder.e.transformer.eval().requires_grad_(False)
        assert self.encoder.teacher is None
        self.adapter=self.encoder.adapter
        previous=torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            with torch.device('cpu'):
                head=ScratchMultiLayerHead(p['width'],seed=p['head_seed'])
        finally:torch.set_default_dtype(previous)
        self.model=head.cuda()
        assert self.model.contract()==p['head_contract']
        assert all(q.requires_grad and q.dtype==torch.float32 for q in self.model.parameters())
        assert not {id(q) for q in self.model.parameters()}&{id(q) for q in self.encoder.model.parameters()}
        self.initialization=dict(version='v111_fresh_multilayer_readout_v1',
            C0=self.encoder.c0['identity_sha256'],C0_prior='Released C0 saw libero_all',
            head=self.model.contract(),head_seed=p['head_seed'],science_plan_sha256=p['identity_sha256'],
            encoder_frozen=True,alignment=False,online_teacher=False,pretrained_action_weights_used=False)
        write(self.out/'initialization.json',self.initialization)

    @torch.no_grad()
    def features(self,current,seed):
        self.encoder.model.eval()
        values,mapping=self.encoder.action_conditioning_pass(current,seed,layers=LAYERS)
        assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups']==[[0],[2,4,6,8]]
        assert all(tuple(values[k].shape)==(1,784,2048) for k in LAYERS)
        assert all(bool(torch.isfinite(values[k]).all()) for k in LAYERS)
        return {k:values[k].detach() for k in LAYERS}

    @torch.no_grad()
    def predict_action(self,current,seed):
        self.model.eval()
        values=self.features(current,seed)
        state=np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,1,-1)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed+1);torch.cuda.manual_seed_all(seed+1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                normalized=self.model.predict_action(values,torch.from_numpy(state).cuda().float())
        normalized=normalized[0,:,:7].float().cpu().numpy()
        normalized=np.clip(normalized,-1,1);normalized[:,6]=np.where(normalized[:,6]<.5,0,1)
        lo,hi=np.array(self.adapter.stats['min']),np.array(self.adapter.stats['max'])
        return np.where(self.adapter.stats.get('mask',np.ones_like(lo,dtype=bool)),.5*(normalized+1)*(hi-lo)+lo,normalized)


@torch.no_grad()
def cache_item(rt,data,index,seed):
    item=data.get(index)
    features=rt.features(item['current'],seed)
    return dict(features={k:v[0].cpu().contiguous() for k,v in features.items()},
        actions=torch.from_numpy(item['actions'].copy()).float(),
        mask=torch.from_numpy(item['action_mask'].copy()).float(),
        state=torch.from_numpy(item['state'].copy()).float(),
        sample=item['key'],index=index,episode_index=item['episode_index'],task_index=item['task_index'])


def cache_digest(cache):
    h=hashlib.sha256()
    for item in cache:
        h.update(item['sample'].encode())
        for k in LAYERS:h.update(item['features'][k].view(torch.uint8).numpy().tobytes())
        for k in ['actions','mask','state']:h.update(item[k].contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def build_caches(rt,train,val,p,status):
    manifests=p['cache_manifests']
    largest=json.loads(Path(manifests['5000']['path']).read_text())['rows']
    first=cache_item(rt,train,largest[0]['index'],100000+largest[0]['index'])
    per_window=sum(v.numel()*v.element_size() for v in first['features'].values())
    count=5000 if per_window*5000<=p['maximum_feature_cache_RAM_bytes'] else 2500
    assert per_window*count<=p['maximum_feature_cache_RAM_bytes']
    selected=json.loads(Path(manifests[str(count)]['path']).read_text())['rows']
    training=[]
    for n,spec in enumerate(selected):
        actual=train.spec(spec['index'])
        assert all(actual[k]==spec[k] for k in ['episode_index','frame','task_index','split'])
        item=first if n==0 and spec['index']==first['index'] else cache_item(rt,train,spec['index'],100000+spec['index'])
        training.append(item)
        if (n+1)%100==0:status('caching_clean_train_features',n+1)
    validation=[cache_item(rt,val,index,900+index) for index in p['validation_indices']]
    assert len(validation)==142 and len({r['episode_index'] for r in validation})==71
    assert len({r['sample'] for r in training})==count and len({r['episode_index'] for r in training})==308
    assert not {r['episode_index'] for r in training}&{r['episode_index'] for r in validation}
    manifest=dict(windows=count,episodes=308,validation_windows=142,validation_episodes=71,
        train_sha256=cache_digest(training),validation_sha256=cache_digest(validation),
        bytes_per_window=per_window,feature_RAM_bytes=per_window*count,
        feature_dtypes={str(k):str(first['features'][k].dtype) for k in LAYERS},
        metadata_source_sha256=manifests[str(count)]['sha256'],all_features_detached=True,
        current_RGB_only_with_native_future_noise_slots=True,real_future_images_in_input=False,
        hidden_state_disk_writes=0,nominal_stage_coverage='all3stages/every308episode per locked metadata',
        selection='Prelocked unique clean windows, no success/OOD-based selection')
    rt.initialization['cache_identity']=dict(train=manifest['train_sha256'],validation=manifest['validation_sha256'],windows=count)
    return training,validation,manifest
