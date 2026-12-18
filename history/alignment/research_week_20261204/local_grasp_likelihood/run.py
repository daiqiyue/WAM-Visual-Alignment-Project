"""Measure world-grid readouts without fitting a policy on development images."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from transformers import Dinov2WithRegistersModel
from v33.common import sha,write
from v66_arps.state import current_camera_tokens
from v92_checkpoint_io.checkpoint import load
from v124_future_noise_medoid import screen
from v157_clean_carried_regions.probe import assert_reader
from v246_pregrasp_target_localization import recover_and_compare as enc
from v315_raw_camera_probe_recovery.extract import teacher_grid
from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
from v320_contact_lead_visual_probe import probe
from v321_grasp_background_transfer import transfer
from v499_authorized_ice_evaluation.dispatch import live_allocation
from wrappers.models import CurrentObservation
from research_week_20261204.grasp_plane_filter.measure import read,save_csv
from .geometry import MODALITIES,OFFSETS,descriptors,fixture,fit,predict,project,target_density

HERE=Path(__file__).resolve().parent
ALIGN=HERE.parents[1]
PARENT=HERE.parent/'grasp_plane_filter'
BKG=ALIGN/'v321_grasp_background_transfer'

class Extractor:
    def __init__(self,folder):
        p=probe.checked()
        self.rt=screen.restore(folder,screen.checked())
        self.point=p['point']
        assert load(self.point['receipt'],self.rt,read(p['checkpoint_plan']))['step']==10000
        self.fingerprint=FrozenCheckpointFingerprint()
        self.verify()
        self.rt.model.eval().requires_grad_(False)
        self.teacher,loading=Dinov2WithRegistersModel.from_pretrained(str(enc.DINO),local_files_only=True,output_loading_info=True)
        assert not any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
        self.teacher.eval().requires_grad_(False).cuda()
        def matrix(n,k,seed):
            return torch.randn((n,k),generator=torch.Generator().manual_seed(seed)).cuda()/k**.5
        self.memory_proj=matrix(2048,32,26501)
        self.dino_proj=matrix(768,64,24601)
        self.dino_out=matrix(64,32,26502)
    def verify(self):
        assert self.rt.teacher is None and self.fingerprint(self.rt.model)==self.point['fingerprint']
    def grids(self,obs,seed,check):
        h,meta=self.rt.action_conditioning_pass(obs,seed)
        assert meta['camera_order']==['external','wrist'] and not meta['GT_future_in_condition']
        memory=self.rt.memories(h,obs)[0]
        if check:assert_reader(self.rt,{'current':obs},seed,memory)
        x=F.layer_norm(current_camera_tokens(memory).float(),(2048,))@self.memory_proj
        y=teacher_grid(self.teacher,obs,self.dino_proj)@self.dino_out
        data={k:v.reshape(2,14,14,32) for k,v in zip(MODALITIES,(x,y))}
        pool={k:F.adaptive_avg_pool2d(v.permute(0,3,1,2),(4,4)).reshape(2,-1).cpu().numpy() for k,v in data.items()}
        return {k:v.cpu().numpy() for k,v in data.items()},pool

def clean_source():
    calibration=read(ALIGN/'v142_projected_grasp/completed.json')
    split=read(ALIGN.parent/'dataset_split_v3.json')['episodes']
    tasks={r['task_index']:r['instruction'] for r in split if r['split']=='train'}
    truths={}
    for path,h in read(ALIGN/'v318_original_grasp_events/verified.json')['sources'].items():
        assert sha(path)==h
        for ep in read(path)['rows']:
            for item in ep['labels']:
                if item['lead']==16:
                    truths[ep['episode'],item['current'],item['target']]=item['world_point']
    previous={}
    for path,h in read(ALIGN/'v320_contact_lead_visual_probe/verified.json')['sources'].items():
        assert sha(path)==h
        previous.update(read(path)['tasks'])
    return tasks,truths,previous,calibration['camera_calibration']

def prediction_rows(sample,params):
    task,group,name,y,x,visibility=sample
    p=np.asarray(params['prior']);pts=np.asarray(params['points'])
    weights={'position_prior':p}
    for m in MODALITIES:
        for k in (m,m+'_shuffled'):
            weights[k]=predict(x[m],p,params[k])
    output=[]
    for k,prob in weights.items():
        pred=prob@pts
        err=100*(pred-y)
        output.append(dict(group=group,task=task,case=name,model=k,cm=np.linalg.norm(err),xy_cm=np.linalg.norm(err[:2]),
            within_grid=bool(np.all(np.abs(pts[40,:2]-y[:2])<=.04000001)),external_visible=visibility[0],
            wrist_visible=visibility[1],pred_x=pred[0],pred_y=pred[1],pred_z=pred[2]))
    return output

def clean(rt,out):
    tasknames,truths,old,cal=clean_source()
    evalrows=[]; params={}; fits=0; seen=set(); max_pool=0.
    for t in range(10):
        rows=old[str(t)]
        xyz=np.array([truths[(r['sample']['episode'],r['sample']['frame'],r['sample']['target'])] for r in rows])
        tr=np.array([r['sample']['split']=='train' for r in rows])
        train_indices=sorted(np.flatnonzero(tr),key=lambda i:rows[i]['sample']['episode'])
        points=np.median(xyz[tr],axis=0)+OFFSETS
        q=target_density(points,xyz[train_indices]); prior=q.mean(0)
        f,=(ALIGN/'v320_contact_lead_visual_probe').glob(f'CPU_*_t{t}/completed.json')
        sources=read(f);assert sha(sources['archive'])==sources['archive_sha256']
        with np.load(sources['archive']) as a:
            imgs,states=a['rgb'],a['states']
        samples=[]
        geom=cal[tasknames[t]]['geometry']
        for i,r in enumerate(rows):
            s=r['sample']; episode=s['episode'];assert episode not in seen;seen.add(episode)
            pose=states[i]
            obs=CurrentObservation(imgs[i,0],imgs[i,1],pose,tasknames[t])
            grid,pool=rt.grids(obs,320000+2000*episode+s['frame'],i==0)
            for m in MODALITIES:
                diff=float(np.abs(pool[m]-np.asarray(r[m])).max())
                max_pool=max(max_pool,diff)
                np.testing.assert_allclose(pool[m],r[m],atol=1e-5,rtol=1e-5)
            for v,k in enumerate(('external','wrist')):
                if s['views'][v]['in_frame']:
                    uv,_=project(xyz[i:i+1],pose,geom,k)
                    assert np.linalg.norm(128*uv[0]-.5-s['views'][v]['pixel_128'])<.25
            desc,visible=descriptors(grid,pose,geom,points)
            samples.append((t,s['split'],episode,xyz[i],desc,visible))
        p=dict(points=points.tolist(),prior=prior.tolist())
        for m in MODALITIES:
            x=np.array([samples[i][4][m] for i in train_indices])
            p[m]=fit(x,q,prior)
            p[m+'_shuffled']=fit(x,np.roll(q,1,axis=0),prior)
        params[str(t)]=p
        for i in np.flatnonzero(~tr):evalrows.extend(prediction_rows(samples[i],p))
        fits+=int(tr.sum())
        print('clean task',t,'train',tr.sum(),'validation',sum(~tr),flush=True)
    assert fits==308 and len(seen)==378 and len(evalrows)==350
    write(out/'clean_readout.json',params)
    return evalrows,dict(train=fits,validation=70,maximum_original_pool_difference=max_pool)

def dev(rt,out,suite,fitdir):
    params=read(fitdir/'clean_readout.json')
    priorfit=read(fitdir/'completed.json')
    assert priorfit['readout_sha256']==sha(fitdir/'clean_readout.json') and priorfit['qualified']
    frozen=read(TRANSFER_PLAN); past=read(BKG/'CPU_7231773/completed.json')
    original=transfer.render_and_score.inputs(transfer.SNAPSHOT_JOB)
    _,fixed,proto,_=original
    cal=read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
    archived=read(BKG/('GPU_7231774' if suite=='clean' else 'GPU_7231775')/'completed.json')['rows']
    rows=[]; maximum=0.
    with TemporaryDirectory() as tmp:
        with patch.object(transfer.render_and_score,'BASE',HERE),patch.object(transfer.render_and_score,'inputs',lambda _:original):
            transfer.render_and_score.render(transfer.SNAPSHOT_JOB,suite,tmp)
        for i,(name,r) in enumerate(archived.items()):
            base=r['clean'];task=frozen['task_map'][str(fixed['episodes'][base]['task'])]
            instruction=proto['cases'][name]['actual']['instruction']
            stamp=read(out/suite/(name+'.json'))['frames']['16']
            assert stamp==r['stamp']
            with np.load(Path(tmp)/(name+'.npz')) as a:
                transfer.registered_score.check_arrays(a,16,stamp)
                rgb=[np.array(Image.fromarray(a['16_'+v]).resize((128,128),Image.Resampling.BOX)) for v in ('image','wrist')]
                pose=a['16_pose']
            obs=CurrentObservation(*rgb,pose,instruction)
            grid,pool=rt.grids(obs,r['seed'],i==0)
            pp=past['state'][base]
            cov=transfer.design(pose[None],np.array(pp['past'],dtype=np.float32)[None],[pp['frame']])[0]
            for m in MODALITIES:
                for v,camname in enumerate(transfer.VIEWS):
                    mu,scale,avg,coef=map(np.asarray,past['fits'][task][v][m])
                    xy=128*np.clip(avg+((np.r_[cov,pool[m][v]]-mu)/scale)@coef,0,1)
                    diff=np.linalg.norm(xy-r['views'][camname]['predictions'][m])
                    maximum=max(maximum,float(diff));assert diff<1e-4
            geom=cal[instruction]['geometry'];p=params[task]
            desc,visible=descriptors(grid,pose,geom,np.asarray(p['points']))
            rows.extend(prediction_rows((int(task),suite,name,np.array(pp['point']),desc,visible),p))
    assert len(rows)==(100 if suite=='clean' else 200)
    return rows,dict(qualified_clean_source=str(fitdir),maximum_original_px_difference=maximum)

TRANSFER_PLAN=BKG/'plan.json'

@torch.no_grad()
def main(stage,fitdir):
    lock=read(HERE/'lock.json');assert all(sha(f)==h for f,h in lock['sources'].items())
    alloc=live_allocation();assert 'H100' in torch.cuda.get_device_name()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    out=HERE/('GPU_'+alloc['JobId']);out.mkdir()
    fixture()
    with TemporaryDirectory() as tmp:
        rt=Extractor(Path(tmp)/'runtime')
        rows,metadata=clean(rt,out) if stage=='validation' else dev(rt,out,stage,fitdir)
        rt.verify()
    save_csv(out/'cases.csv',rows)
    means={m:float(np.mean([r['cm'] for r in rows if r['model']==m])) for m in {r['model'] for r in rows}}
    import csv
    with (PARENT/'results/cases.csv').open() as f:
        ref={r['case']:float(r['cm']) for r in csv.DictReader(f) if r['group']==stage and r['model']=='pose_filtered'}
    assert set(ref)=={str(r['case']) for r in rows}
    means['pose_filtered']=float(np.mean(list(ref.values())))
    qualified=[m for m in MODALITIES if means[m]<min(means['position_prior'],means['pose_filtered'],means[m+'_shuffled'])]
    result=dict(stage=stage,cases_sha256=sha(out/'cases.csv'),lock=sha(HERE/'lock.json'),averages_cm=means,qualified=qualified,
                no_policy_updates=True,no_new_rollouts=True,**metadata)
    if stage=='validation':result['readout_sha256']=sha(out/'clean_readout.json')
    write(out/'completed.json',result)
    print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('validation','clean','plus'));p.add_argument('fitdir',nargs='?',type=Path)
    args=p.parse_args();main(args.stage,args.fitdir)
