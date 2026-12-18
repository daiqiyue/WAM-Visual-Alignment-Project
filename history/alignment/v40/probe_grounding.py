"""All40 predeclared clean images, official frozen detector, no policy training."""
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import AutoConfig, AutoModelForZeroShotObjectDetection, AutoProcessor

from v6.data import Windows
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v40'


@torch.no_grad()
def main():
    allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = json.loads((BASE / 'grounding_probe_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for relative, expected in plan['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    receipt = json.loads((BASE / 'download_completed.json').read_text())
    assert receipt['status'] == 'completed' and receipt['revision'] == plan['revision']
    for item in receipt['files']:
        assert sha(item['local_path']) == item['sha256']
    safe_storage.BASE = BASE
    safe_storage.storage_check(50_000_000)
    out = Path(plan['output'])
    assert out.is_relative_to(SHARED)
    out.mkdir(parents=True, exist_ok=False)
    (BASE / 'grounding_results').symlink_to(out, target_is_directory=True)
    processor = AutoProcessor.from_pretrained(plan['assets'], local_files_only=True)
    config = AutoConfig.from_pretrained(plan['assets'], local_files_only=True)
    config.disable_custom_kernels = True
    model, loading = AutoModelForZeroShotObjectDetection.from_pretrained(plan['assets'],
        config=config, local_files_only=True, output_loading_info=True)
    assert not loading['missing_keys'] and not loading['unexpected_keys']
    model.config.disable_custom_kernels = True
    # Configure every already-constructed deformable attention module as well.
    for module in model.modules():
        if hasattr(module, 'disable_custom_kernels'):
            module.disable_custom_kernels = True
    model = model.float().eval().requires_grad_(False).cuda()
    dataset = Windows('train')
    train_ids = {e['episode_index'] for e in dataset.episodes}
    assert len(train_ids) == 308
    records, cells = [], []
    font = ImageFont.truetype('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf', 13) if Path('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf').exists() else ImageFont.load_default()
    colors = ['#ef4444','#2563eb','#16a34a','#a855f7','#f59e0b','#06b6d4']
    for sample in plan['samples']:
        assert sample['episode'] in train_ids
        _, frames = dataset.episode(sample['episode'])
        image = frames[sample['camera']][sample['frame']]
        original = Image.fromarray(image)
        inputs = processor(images=original, text=sample['prompt'], return_tensors='pt').to('cuda')
        torch.cuda.synchronize(); started = time.monotonic()
        output = model(**inputs)
        torch.cuda.synchronize(); seconds = time.monotonic() - started
        detection = processor.post_process_grounded_object_detection(output, inputs.input_ids,
            threshold=plan['box_threshold'], text_threshold=plan['text_threshold'],
            target_sizes=[original.size[::-1]])[0]
        boxes = detection['boxes'].float().cpu().numpy()
        scores = detection['scores'].float().cpu().numpy()
        labels = detection['text_labels']
        assert len(boxes) == len(scores) == len(labels)
        assert np.isfinite(boxes).all() and np.isfinite(scores).all()
        record = dict(**sample, image_shape=list(image.shape), image_sha256=__import__('hashlib').sha256(image.tobytes()).hexdigest(),
            detection_count=len(boxes), boxes_xyxy=boxes.tolist(), scores=scores.tolist(), labels=labels,
            seconds_model_only=seconds, no_ground_truth_accuracy_available=True)
        filename = f"task{sample['task_index']:02d}_e{sample['episode']:06d}_f{sample['frame']:05d}_{sample['camera']}"
        write(out / (filename + '.json'), record)
        overlay = original.copy(); drawing = ImageDraw.Draw(overlay)
        for index, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            box = [float(x) for x in box]
            box[0], box[2] = max(0.,box[0]), min(float(original.width-1),box[2])
            box[1], box[3] = max(0.,box[1]), min(float(original.height-1),box[3])
            if box[2] >= box[0] and box[3] >= box[1]:
                drawing.rectangle(box, outline=colors[index%len(colors)], width=2)
                drawing.text((box[0],max(0.,box[1]-14)), f'{label} {score:.2f}', fill=colors[index%len(colors)], font=font)
        overlay.save(out / (filename + '.png'))
        cell = Image.new('RGB',(256,288),'white')
        cell.paste(overlay.resize((256,256)),(0,32))
        ImageDraw.Draw(cell).text((4,2),f"Data task{sample['task_index']} / {sample['view']} / +{sample['offset']}\nboxes={len(boxes)}",fill='black',font=font)
        cells.append(cell)
        records.append(record)
        print(json.dumps(dict(task=sample['task_index'],view=sample['view'],offset=sample['offset'],boxes=len(boxes))),flush=True)
    assert len(records) == len(cells) == 40
    for page in range(2):
        sheet = Image.new('RGB',(1024,1440),'white')
        for index,cell in enumerate(cells[page*20:(page+1)*20]):
            sheet.paste(cell,((index%4)*256,(index//4)*288))
        sheet.save(out / f'contact_sheet_{page+1}.png')
    write(out / 'all_detections.json',records)
    write(BASE / 'grounding_probe_result.json',dict(status='completed_requires_visual_review',utc=now(),
        job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],model_revision=plan['revision'],
        clean_train_images=40,train_episodes=10,OOD_images=0,
        nonempty_images=sum(r['detection_count']>0 for r in records),empty_images=sum(r['detection_count']==0 for r in records),
        any_box_rate_is_not_accuracy=True,new_policy_updates=0,new_rollouts=0,
        all_predeclared_images_retained=True,teacher_frozen=True,
        peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
        model_seconds_total=sum(r['seconds_model_only'] for r in records),
        output=str(out),next_action='Inspect all40 overlays and missing/incorrect targets; do not launch policy training just because boxes are nonempty.'))


if __name__ == '__main__':
    main()
