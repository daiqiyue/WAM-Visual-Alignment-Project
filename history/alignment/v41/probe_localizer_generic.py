"""Deterministic local Qwen grounding; preserve raw outputs and every image."""
from argparse import ArgumentParser
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from v6.data import Windows
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v41'


def parse_boxes(text, allowed):
    text=text.strip()
    if text.startswith('```'):
        text='\n'.join(text.splitlines()[1:])
        if text.rstrip().endswith('```'):text=text.rstrip()[:-3]
    try:
        value=json.loads(text.strip())
    except json.JSONDecodeError:
        return [],'invalid_JSON',[]
    if not isinstance(value,list):return [],'invalid_top_level_not_list',[]
    accepted,rejected=[],[]
    for index,row in enumerate(value):
        if not isinstance(row,dict):
            rejected.append(dict(index=index,reason='not_object'));continue
        label=row.get('label');box=row.get('bbox')
        if not isinstance(label,str) or label.strip().lower() not in allowed:
            rejected.append(dict(index=index,reason='unrequested_label',raw=row));continue
        if not isinstance(box,list) or len(box)!=4 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in box):
            rejected.append(dict(index=index,reason='invalid_coordinates',raw=row));continue
        if not all(0<=x<=1000 for x in box) or not (box[0]<box[2] and box[1]<box[3]):
            rejected.append(dict(index=index,reason='out_of_range_or_inverted',raw=row));continue
        accepted.append(dict(label=label.strip().lower(),bbox=[float(x) for x in box]))
    return accepted,'parsed_with_rejected_items' if rejected else 'parsed',rejected


def draw_outputs(out,records):
    font=ImageFont.load_default()
    path=Path('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf')
    if path.exists():font=ImageFont.truetype(str(path),12)
    colors=['#ef4444','#2563eb','#16a34a','#a855f7','#f59e0b','#06b6d4']
    cells=[]
    for row in records:
        overlay=Image.open(out/(row['key']+'_input.png')).convert('RGB');draw=ImageDraw.Draw(overlay)
        width,height=overlay.size
        for index,box in enumerate(row['boxes']):
            x1,y1,x2,y2=box['bbox'];pixels=[x1*width/1000,y1*height/1000,min(width-1,x2*width/1000),min(height-1,y2*height/1000)]
            draw.rectangle(pixels,outline=colors[index%len(colors)],width=2)
            draw.text((pixels[0],max(0,pixels[1]-13)),box['label'],fill=colors[index%len(colors)],font=font)
        overlay.save(out/(row['key']+'_overlay.png'))
        cell=Image.new('RGB',(256,288),'white');cell.paste(overlay.resize((256,256)),(0,32))
        ImageDraw.Draw(cell).text((3,2),f"Data task{row['task_index']} / {row['view']} / +{row['offset']}\n{row['parse_status']} boxes={len(row['boxes'])}",fill='black',font=font)
        cells.append(cell)
    assert len(cells)==40
    for page in range(2):
        sheet=Image.new('RGB',(1024,1440),'white')
        for index,cell in enumerate(cells[page*20:(page+1)*20]):sheet.paste(cell,((index%4)*256,(index//4)*288))
        sheet.save(out/f'contact_sheet_{page+1}.png')


@torch.inference_mode()
def main():
    parser=ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    allocation()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.manual_seed(41);torch.cuda.manual_seed_all(41)
    plan=json.loads((BASE/'probe_plan_generic.json').read_text())
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    for name,expected in plan['sources'].items():assert sha(ROOT/name)==expected,name
    receipt=json.loads((BASE/'download_completed.json').read_text())
    assert receipt['status']=='completed' and receipt['revision']==plan['revision']
    for item in receipt['files']:assert sha(item['local_path'])==item['sha256']
    safe_storage.BASE=BASE;safe_storage.storage_check(100_000_000)
    out=Path(plan['output']);assert out.is_relative_to(SHARED)
    if out.exists():
        assert args.resume
        assert json.loads((out/'contract.json').read_text())['plan_sha256']==plan['identity_sha256']
    else:
        out.mkdir(parents=True)
        write(out/'contract.json',dict(plan_sha256=plan['identity_sha256'],model_revision=plan['revision'],source_sha256=sha(__file__)))
    alias=BASE/'localizer_results_generic'
    if not alias.is_symlink():
        assert not alias.exists();alias.symlink_to(out,target_is_directory=True)
    status=dict(status='running',utc=now(),job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],completed_images=0,planned_images=40,results=[])
    write(BASE/'probe_status_generic.json',status)
    try:
        processor=AutoProcessor.from_pretrained(plan['assets'],local_files_only=True)
        model,loading=Qwen3VLForConditionalGeneration.from_pretrained(plan['assets'],local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
        assert not loading['missing_keys'] and not loading['unexpected_keys']
        model=model.eval().requires_grad_(False).cuda()
        dataset=Windows('train');train_ids={e['episode_index'] for e in dataset.episodes}
        old=json.loads((ROOT/'alignment/v40/grounding_results/all_detections.json').read_text())
        expected_images={(r['episode'],r['frame'],r['camera']):r['image_sha256'] for r in old}
        records=[]
        for sample in plan['samples']:
            assert sample['episode'] in train_ids
            key=f"task{sample['task_index']:02d}_e{sample['episode']:06d}_f{sample['frame']:05d}_{sample['camera']}"
            result_path=out/(key+'.json')
            if result_path.exists():
                assert args.resume
                record=json.loads(result_path.read_text());assert record['plan_sha256']==plan['identity_sha256']
                assert record['image_sha256']==expected_images[sample['episode'],sample['frame'],sample['camera']]
            else:
                _,frames=dataset.episode(sample['episode']);rgb=frames[sample['camera']][sample['frame']]
                image_hash=hashlib.sha256(rgb.tobytes()).hexdigest()
                assert image_hash==expected_images[sample['episode'],sample['frame'],sample['camera']]
                image=Image.fromarray(rgb);image.save(out/(key+'_input.png'))
                labels=[name.strip().lower() for name in sample['prompt'].strip().strip('.').split(' . ') if name.strip()]
                prompt=plan['prompt_template'].format(labels=json.dumps(labels))
                messages=[dict(role='user',content=[dict(type='image'),dict(type='text',text=prompt)])]
                text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
                inputs=processor(text=[text],images=[image],padding=True,return_tensors='pt').to('cuda')
                torch.cuda.synchronize();started=time.monotonic()
                generated=model.generate(**inputs,max_new_tokens=plan['max_new_tokens'],do_sample=False,use_cache=True)
                torch.cuda.synchronize();seconds=time.monotonic()-started
                tokens=generated[0,inputs['input_ids'].shape[-1]:]
                raw=processor.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                write(out/(key+'_generation.json'),dict(key=key,plan_sha256=plan['identity_sha256'],image_sha256=image_hash,prompt=prompt,raw_response=raw,output_tokens=len(tokens),seconds_generate=seconds))
                boxes,parse_status,rejected=parse_boxes(raw,labels)
                record=dict(sample,key=key,plan_sha256=plan['identity_sha256'],image_sha256=image_hash,image_shape=list(rgb.shape),
                    requested_labels=labels,prompt=prompt,detector_caption=sample['prompt'],raw_response=raw,boxes=boxes,parse_status=parse_status,
                    rejected_items=rejected,output_tokens=len(tokens),max_token_limit_reached=len(tokens)==plan['max_new_tokens'],
                    seconds_generate=seconds,coord_system='xyxy normalized0to1000',confidence_scores='unavailable',
                    same_image_as_original_Tiny_probe=True,not_a_ground_truth_accuracy_measure=True)
                write(result_path,record)
                del generated,tokens,inputs
            records.append(record)
            status['completed_images']=len(records);status['results'].append(dict(key=key,parse_status=record['parse_status'],boxes=len(record['boxes'])))
            write(BASE/'probe_status_generic.json',status)
            print(json.dumps(status['results'][-1]),flush=True)
        assert len(records)==40
        draw_outputs(out,records);write(out/'all_detections.json',records)
        write(BASE/'probe_result_generic.json',dict(status='completed_requires_visual_review',utc=now(),job=os.environ['SLURM_JOB_ID'],
            plan_sha256=plan['identity_sha256'],model_revision=plan['revision'],images=40,OOD_images=0,
            all_same_RGB_as_Tiny_probe=True,nonempty_images=sum(bool(r['boxes']) for r in records),
            invalid_JSON_images=sum(r['parse_status']=='invalid_JSON' for r in records),
            invalid_item_images=sum(bool(r['rejected_items']) for r in records),
            truncated_images=sum(r['max_token_limit_reached'] for r in records),
            seconds_generation_total=sum(r['seconds_generate'] for r in records),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
            all_raw_outputs_retained=True,no_accuracy_or_control_gain_claim=True,new_policy_updates=0,new_rollouts=0,
            decision='All40 outputs require paired AI review before label expansion or policy training. No automatic new training.',output=str(out)))
        status['status']='completed_requires_visual_review'
    except Exception:
        status.update(status='failed_infrastructure',error=traceback.format_exc());raise
    finally:
        status['finished_utc']=now();write(BASE/'probe_status_generic.json',status)


if __name__=='__main__':
    main()
