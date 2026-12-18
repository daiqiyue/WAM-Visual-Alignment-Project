"""Real C0 feasibility, no optimizer, training updates, or simulator rollout."""
import json,os,random,traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image,ImageDraw
from v33.common import ROOT,SHARED,write,sha,digest,now,allocation
from v6.checkpoint import rng
from v6.data import Windows
from v7.runtime import WarmRuntime
from v67_arps.teacher import Teacher
from v67_arps.utils import fingerprint
from v34.verify_training import same_values
from .objective import native_fields,relations,bidirectional_KL,temporal_loss

BASE=Path(__file__).parent
ASSETS=SHARED/'assets/cosmos_visual_alignment/v97_temporal_correspondence'


def norm(values):
    return sum(float(g.float().square().sum()) for g in values if g is not None)**.5


def main():
    resources=allocation();torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=json.loads((BASE/'plan.json').read_text());assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    out=ASSETS/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    write(BASE/'GPU_status.json',dict(status='running',phase='C0_loading',GPU_job=os.environ['SLURM_JOB_ID'],optimizer_updates=0))
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt=WarmRuntime(out/'runtime','warm_baseline',0,inference=True)
    original=fingerprint(rt.model);saved=rng();teacher=Teacher();assert same_values(saved,rng())
    rows=[];gradient=[];parity=[];contact=[]
    video_params=[v for v in rt.e.transformer.parameters() if v.requires_grad]
    for split in ['train','validation']:
        data=Windows(split)
        for sample in p['samples'][split]:
            index=sample['index'];item=data.get(index)
            assert data.spec(index)==sample['spec']
            qualified=split=='train' and index in p['gradient_train_indices']
            if qualified:
                rt.model.eval();before=rt.predict_action(item['current'],97000+index);before_rng=rng()
            saved=rng();current,future,valid,meta=teacher.targets(item,data);assert same_values(saved,rng())
            assert bool(valid[0,0])
            if split=='train':rt.train_mode()
            else:rt.model.eval()
            features,mapping=rt.action_conditioning_pass(item['current'],900+index)
            assert not mapping['GT_future_in_condition']
            assert mapping['grid_hw']==[14,28] and mapping['latent_rgb_groups']==[[0],[2,4,6,8]]
            fields=native_fields(features[17])
            target=relations(current,future[:,0]).detach()
            predicted=relations(fields[:,0],fields[:,1])
            repeated=relations(fields[:,0],fields[:,0])
            teacher_repeat=relations(current,current).detach()
            loss=temporal_loss(features[17],current,future[:,0],valid[:,0])
            assert torch.isfinite(loss)
            with torch.no_grad():
                camera_metrics=[]
                for c in range(2):
                    q=F.softmax(target[:,c]/.1,-1)
                    entropy=-(q*q.clamp_min(1e-30).log()).sum(-1).mean()/np.log(64)
                    camera_metrics.append(dict(camera=['external','wrist'][c],
                        native_KL=float(bidirectional_KL(predicted[:,c],target[:,c])),
                        repeat_native_KL=float(bidirectional_KL(repeated[:,c],target[:,c])),
                        repeat_teacher_KL=float(bidirectional_KL(teacher_repeat[:,c],target[:,c])),
                        shuffled_teacher_KL=float(bidirectional_KL(target[:,c],target[:,c].flip(-1))),
                        normalized_target_entropy=float(entropy),target_diagonal_mass=float(q.diagonal(dim1=-2,dim2=-1).mean()),
                        teacher_near_change_MSE=float((future[:,0,c]-current[:,c]).square().mean())))
            if split=='train':
                memories=rt.memories(features,item['current']);assert all(torch.equal(m,features[17]) for m in memories)
                torch.manual_seed(500000+index);torch.cuda.manual_seed_all(500000+index)
                action=rt.action_loss(memories,item)
                a=torch.autograd.grad(action,[features[17]],retain_graph=True)[0]
                b=torch.autograd.grad(loss,[features[17]],retain_graph=True)[0]
                row=dict(index=index,sample=item['key'],action_FM=float(action.detach()),auxiliary_KL=float(loss.detach()),
                    action_gradient_native_H17=norm([a]),auxiliary_gradient_native_H17=norm([b]),
                    feature_gradient_cosine=float(F.cosine_similarity(a.float().flatten(),b.float().flatten(),dim=0)),
                    current_gradient=norm([b.reshape(1,2,14,28,-1)[:,0]]),future_gradient=norm([b.reshape(1,2,14,28,-1)[:,1]]))
                assert row['auxiliary_gradient_native_H17']>0 and row['future_gradient']>0 and row['current_gradient']>0
                if qualified:
                    grads=torch.autograd.grad(loss,video_params,retain_graph=True,allow_unused=True)
                    assert all(torch.isfinite(g).all() for g in grads if g is not None)
                    row['auxiliary_gradient_video_LoRA']=norm(grads);assert row['auxiliary_gradient_video_LoRA']>0
                    del grads
                gradient.append(row);del action,memories,a,b
            path=out/(split+f'_{index:04d}_relations.npz')
            np.savez_compressed(path,student=predicted.detach().cpu().numpy(),teacher=target.cpu().numpy(),
                repeat_student=repeated.detach().cpu().numpy(),repeat_teacher=teacher_repeat.cpu().numpy())
            row=dict(split=split,index=index,sample=item['key'],task_index=item['task_index'],episode_index=item['episode_index'],
                frame=item['current_index'],relation_file=str(path),relation_sha256=sha(path),KL=float(loss.detach()),
                cameras=camera_metrics,mapping=mapping,teacher_metadata=meta)
            rows.append(row)
            if split=='train' and sum(r['task_index']==item['task_index'] for r in rows if r['split']=='train')==1:
                table,frames=data.episode(item['episode_index']);t=item['current_index']
                # Every task's first prelocked training case, no outcome selection.
                contact.append((item['task_index'],t,[frames['image'][t+offset] for offset in [0,4,8]]))
            del features,fields,predicted,repeated,teacher_repeat,target,loss,current,future,valid
            if qualified:
                rt.model.eval();after=rt.predict_action(item['current'],97000+index)
                # Prediction forks its sampling RNG; other diagnostic work is
                # allowed to change global RNG, but cannot alter fixed-seed actions.
                assert np.array_equal(before,after)
                parity.append(dict(index=index,physical_action_exact=True,action_shape=list(after.shape),teacher_exclusively_loss=True))
                del before,after,before_rng
            write(BASE/'GPU_status.json',dict(status='running',phase='measuring_locked_clean_windows',GPU_job=os.environ['SLURM_JOB_ID'],completed_windows=len(rows),optimizer_updates=0))
            print('MEASURED',split,index,row['KL'],flush=True)
    assert fingerprint(rt.model)==original
    sheet=Image.new('RGB',(3*176,10*196),'white');draw=ImageDraw.Draw(sheet)
    for row,(task,t,frames) in enumerate(sorted(contact)):
        draw.text((3,row*196+2),f'task {task:02d} frame {t}: T0 / +4 / +8',fill='black')
        for col,frame in enumerate(frames):sheet.paste(Image.fromarray(frame).resize((176,176)),(col*176,row*196+20))
    sheet.save(out/'all10_prelocked_training_examples.png')
    result=dict(status='completed_C0_temporal_correspondence_feasibility_GPU_pending_CPU',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        resources=resources,plan_sha256=p['identity_sha256'],samples=rows,gradient_measurements=gradient,
        sampler_parity=parity,trainable_parameters_unchanged=True,original_trainable_sha256=original,
        teacher_cost=teacher.cost(),nominal_spatial_mapping=p['crop_mapping'],optimizer_updates=0,new_rollouts=0,
        trained_checkpoint=False,training_admitted=False,OOD_gain='unmeasured',figure=str(out/'all10_prelocked_training_examples.png'))
    write(out/'completed.json',result)
    write(BASE/'GPU_completed.json',dict(status=result['status'],result=str(out/'completed.json'),sha256=sha(out/'completed.json')))
    write(BASE/'GPU_status.json',dict(status='GPU_completed_CPU_pending',GPU_job=os.environ['SLURM_JOB_ID'],completed_windows=40,optimizer_updates=0))
    print('FEASIBILITY_COMPLETE_NO_UPDATES',flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/('failed_'+os.environ.get('SLURM_JOB_ID','unknown')+'.json'),dict(status='failed',traceback=traceback.format_exc(),optimizer_updates=0,new_rollouts=0))
        raise
