"""One frozen last-block CSA factor versus exact native CLIP, on the same40clean images."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import textwrap
import time
import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F
from safetensors import safe_open
from transformers import CLIPVisionConfig, CLIPVisionModel, CLIPImageProcessor
from matplotlib import font_manager
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage
from .attention import attention, final_block, official_reference

BASE = Path(__file__).resolve().parent
PARENT = ROOT / 'alignment/v61'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v61_instruction_teacher'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    plan = json.loads((BASE / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k:v for k,v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    parent = json.loads((PARENT / 'diagnostic_plan.json').read_text())
    original = list(csv.DictReader((PARENT / 'results/measurements.csv').open()))
    with np.load(PARENT / 'results/maps.npz', allow_pickle=False) as arrays:
        text = torch.from_numpy(arrays['text_embeddings'].copy())
        theia_maps = arrays['raw'].copy()
    assert text.shape == (10,768) and torch.allclose(text.norm(dim=-1),torch.ones(10),atol=1e-6)
    control = list(csv.DictReader((PARENT / 'actual_clip_control_v1/results/measurements.csv').open()))
    with np.load(PARENT / 'actual_clip_control_v1/results/maps.npz', allow_pickle=False) as arrays:
        native_maps = arrays['raw'].copy()
    assert len(control) == 40
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(20_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v62_sclip_teacher/diagnostic_v1'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(output,target_is_directory=True)
    config = json.loads((ASSETS / 'clip/config.json').read_text())
    model = CLIPVisionModel(CLIPVisionConfig.from_dict(config['vision_config']))
    with safe_open(ASSETS / 'clip/model.safetensors',framework='pt',device='cpu') as weights:
        state = {k:weights.get_tensor(k) for k in weights.keys() if k.startswith('vision_model.')}
        constant = state.pop('vision_model.embeddings.position_ids')
        assert torch.equal(constant,model.vision_model.embeddings.position_ids)
        assert set(state)==set(model.state_dict())
        model.load_state_dict(state,strict=True)
        projection=weights.get_tensor('visual_projection.weight').float()
    del state
    model.eval().requires_grad_(False)
    last = model.vision_model.encoder.layers[-1]
    official_function, official_module = official_reference(last.self_attn)
    processor=CLIPImageProcessor.from_pretrained(str(ASSETS/'clip'),local_files_only=True)
    write(output/'processor.json',processor.to_dict())
    rows,images,raw_maps,contrast_maps=[],[],[],[]
    encoder_seconds=0.
    for window in parent['windows']:
        for view,camera in enumerate(['image','wrist_image']):
            index=len(rows);old=original[index];task=window['task_index']
            assert (int(old['task_index']),int(old['episode_index']),int(old['frame']),old['camera'])==(task,window['episode_index'],window['frame'],camera)
            reference_case=control[index]
            assert (int(reference_case['task_index']),int(reference_case['episode_index']),int(reference_case['frame']),reference_case['camera'])==(task,window['episode_index'],window['frame'],camera)
            assert reference_case['rgb_sha256']==old['rgb_sha256']
            rgb=None
            with av.open(str(ROOT/window['videos'][view])) as container:
                container.streams.video[0].codec_context.thread_count=1
                for t,frame in enumerate(container.decode(video=0)):
                    if t==window['frame']:
                        rgb=frame.to_ndarray(format='rgb24');break
            assert rgb is not None and hashlib.sha256(rgb.tobytes()).hexdigest()==old['rgb_sha256']
            pixels=processor(images=rgb,return_tensors='pt')['pixel_values']
            assert pixels.shape==(1,3,224,224)
            started=time.monotonic()
            with torch.no_grad():
                encoded=model(pixel_values=pixels,output_hidden_states=True)
                prefix=encoded.hidden_states[-2]
                native_hidden,native_weights=final_block(last,prefix,False)
                native_error=float((native_hidden-encoded.last_hidden_state).square().mean().sqrt()/encoded.last_hidden_state.square().mean().sqrt())
                assert native_error <= 1e-5, native_error
                csa_hidden,csa_weights=final_block(last,prefix,True)
                operator,_=attention(last.self_attn,last.layer_norm1(prefix),True)
                reference=official_function(None,official_module,last.layer_norm1(prefix).transpose(0,1),csa=True).transpose(0,1)
                reference_error=float((operator-reference).square().mean().sqrt()/reference.square().mean().sqrt().clamp_min(1e-20))
                assert reference_error <= 2e-5, reference_error
                rowmass_error=float((csa_weights.sum(-1)-2).abs().max())
                assert rowmass_error <= 1e-5
                native_scores=F.normalize(F.linear(model.vision_model.post_layernorm(encoded.last_hidden_state[:,1:]),projection),dim=-1)@text.T
                native_grid=F.interpolate(native_scores[0,:,task].reshape(1,1,16,16),(14,14),mode='area').flatten()
                native_map=torch.softmax(native_grid/parent['spatial_temperature'],dim=0).reshape(14,14).numpy()
                map_error=float(np.abs(native_map-native_maps[index]).max())
                assert map_error <= 5e-6, map_error
                assert encoded.last_hidden_state.shape==(1,257,1024)
                cls=F.normalize(F.linear(encoded.pooler_output,projection),dim=-1)@text.T
                patches=model.vision_model.post_layernorm(csa_hidden[:,1:])
                scores=F.normalize(F.linear(patches,projection),dim=-1)@text.T
                correct=scores[0,:,task]
                contrast=correct-(scores[0].sum(-1)-correct)/9
                maps,metrics=[],{}
                for name,value in [('raw',correct),('contrast',contrast)]:
                    grid=F.interpolate(value.reshape(1,1,16,16),(14,14),mode='area').flatten()
                    probability=torch.softmax(grid/parent['spatial_temperature'],dim=0)
                    assert torch.isfinite(probability).all() and abs(float(probability.sum())-1)<1e-5
                    maps.append(probability.reshape(14,14).numpy())
                    metrics[name+'_TV_from_uniform']=float((probability-1/196).abs().sum()/2)
                    metrics[name+'_entropy_over_log196']=float(-(probability*probability.clamp_min(1e-30).log()).sum()/math.log(196))
                    metrics[name+'_top20_mass']=float(probability.topk(20).values.sum())
                averaged=scores[0].mean(0)
                cls_rank=1+int((cls[0]>cls[0,task]).sum())
                assert cls_rank==int(control[index]['CLS_instruction_rank'])
                patch_rank=1+int((averaged>averaged[task]).sum())
            encoder_seconds+=time.monotonic()-started
            rows.append(dict(task_index=task,episode_index=window['episode_index'],frame=window['frame'],camera=camera,
                instruction=parent['instructions'][task],rgb_sha256=old['rgb_sha256'],native_CLS_instruction_rank=cls_rank,
                native_patch_instruction_rank=int(control[index]['actual_patch_instruction_rank']),
                native_reconstruction_relative_RMS=native_error,official_CSA_operator_relative_RMS=reference_error,
                native_map_max_abs_error=map_error,CSA_rowmass2_error=rowmass_error,
                CSA_patch_instruction_rank=patch_rank,theia_patch_instruction_rank=int(old['instruction_rank']),
                raw_L1_from_theia_map=float(np.abs(maps[0]-theia_maps[index]).sum()),**metrics))
            images.append(rgb);raw_maps.append(maps[0]);contrast_maps.append(maps[1])
            write(BASE/'progress.json',dict(utc=now(),completed_images=len(rows),planned_images=40))
    assert len(rows)==40
    with (output/'measurements.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(output/'maps.npz',raw=np.stack(raw_maps),contrast=np.stack(contrast_maps))
    font=ImageFont.truetype(font_manager.findfont('DejaVu Sans'),12)
    for board_number,begin in enumerate(range(0,40,8)):
        board=Image.new('RGB',(1024,30+8*326),'white');draw=ImageDraw.Draw(board)
        draw.text((3,5),'RGB | native CLIP target | CSA target | CSA contrast target; all fixed0..3/196',fill='black',font=font)
        for local,index in enumerate(range(begin,begin+8)):
            row=rows[index];y=30+326*local
            caption=f"train task{row['task_index']} e{row['episode_index']} f{row['frame']} {row['camera']}; nativeCLSrank={row['native_CLS_instruction_rank']}, CSApatchrank={row['CSA_patch_instruction_rank']}, nativepatchrank={row['native_patch_instruction_rank']}; "+row['instruction']
            for j,line in enumerate(textwrap.wrap(caption,149)[:3]):draw.text((3,y+13*j),line,fill='black',font=font)
            draw.text((3,y+43),f"CSA TV raw={row['raw_TV_from_uniform']:.3f}, contrast={row['contrast_TV_from_uniform']:.3f}; not GT localization",fill='black',font=font)
            rgb=images[index];board.paste(Image.fromarray(rgb),(0,y+65))
            for col,probability in enumerate([native_maps[index],raw_maps[index],contrast_maps[index]],1):
                pixels=np.uint8(np.clip(probability/(3/196.),0,1)*255)
                heat=cv2.cvtColor(cv2.applyColorMap(cv2.resize(pixels,(256,256),interpolation=cv2.INTER_NEAREST),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
                board.paste(Image.fromarray(np.uint8(.45*rgb+.55*heat)),(256*col,y+65))
        board.save(output/f'board_{board_number:02d}.png')
    per_view={}
    for camera in ['image','wrist_image']:
        selected=[r for r in rows if r['camera']==camera]
        per_view[camera]=dict(images=len(selected),**{k+'_top1':sum(r[k]==1 for r in selected) for k in ['native_CLS_instruction_rank','native_patch_instruction_rank','CSA_patch_instruction_rank']},
            **{k:float(np.mean([r[k] for r in selected])) for k in ['raw_TV_from_uniform','contrast_TV_from_uniform','raw_entropy_over_log196','contrast_entropy_over_log196']})
    write(output/'summary.json',dict(status='completed_frozen_CLIP_CSA_readonly_port',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],
        images=40,per_view=per_view,native_plus_CSA_and_reference_checks_seconds=encoder_seconds,actual_frozen_vision_parameters=sum(p.numel() for p in model.parameters()),
        actual_CLIP_image_encoder_calls=40,new_GPU_compute=0,new_training_updates=0,new_rollouts=0,original_feature_cache_writes=0,
        learned_parameters_strict_load=True,constant_position_buffer_exact=True,same_RGB_hashes_and_text_embeddings=True,
        max_native_reconstruction_relative_RMS=max(r['native_reconstruction_relative_RMS'] for r in rows),
        max_official_CSA_operator_relative_RMS=max(r['official_CSA_operator_relative_RMS'] for r in rows),
        max_native_map_abs_error=max(r['native_map_max_abs_error'] for r in rows),
        caveat='Frozen CLIP-L14/HuggingFace port of official SCLIP final attention operator; SUM of QQ/KK softmax, residual and MLP kept. Same raw instructions and224singlecrop, no official promptensemble/sliding/PAMR or segmentationbenchmark. No policy or GTlocalization claim.',
        precision='CPU FP32; no GPU BF16 equivalence claim',storage=storage,policy_training_admitted=False,human_reviews=0))
    write(BASE/'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(output/'summary.json')))
    assert not torch.cuda.is_initialized()
    print('Completed all40 frozenCSA/nativeCLIP clean comparisons and official operator/native reconstruction checks; no policy updates or rollout.')


if __name__=='__main__':main()
