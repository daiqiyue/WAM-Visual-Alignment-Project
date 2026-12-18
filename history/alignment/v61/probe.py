"""All fixed clean training images; diagnose a speculative task-relevance interface."""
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
from transformers import CLIPTextConfig, CLIPTextModelWithProjection, CLIPTokenizerFast
from matplotlib import font_manager
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage
from v6.teachers import identity_hash
from .readout import load_readout

BASE = Path(__file__).resolve().parent
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v61_instruction_teacher'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    plan = json.loads((BASE / 'diagnostic_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    fetched = json.loads((BASE / 'asset_fetch_completed.json').read_text())
    assert fetched['status'] == 'completed'
    for row in fetched['files']:
        assert sha(row['local_path']) == row['actual_sha256']
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(20_000_000)
    output = ASSETS / 'diagnostic_v1'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(output, target_is_directory=True)
    config = json.loads((ASSETS / 'clip/config.json').read_text())
    model = CLIPTextModelWithProjection(CLIPTextConfig.from_dict(config['text_config']))
    with safe_open(ASSETS / 'clip/model.safetensors', framework='pt', device='cpu') as weights:
        state = {k: weights.get_tensor(k) for k in weights.keys()
                 if k.startswith('text_model.') or k.startswith('text_projection.')}
        # The pinned older checkpoint persists this constant buffer; the installed
        # Transformers version registers it nonpersistently. Validate, never guess.
        position_buffer = state.pop('text_model.embeddings.position_ids')
        assert torch.equal(position_buffer, model.text_model.embeddings.position_ids)
        assert set(state) == set(model.state_dict())
        model.load_state_dict(state, strict=True)
        projection = weights.get_tensor('visual_projection.weight').float()
        ln_weight = weights.get_tensor('vision_model.post_layernorm.weight').float()
        ln_bias = weights.get_tensor('vision_model.post_layernorm.bias').float()
    del state
    model.eval().requires_grad_(False)
    tokenizer = CLIPTokenizerFast.from_pretrained(str(ASSETS / 'clip'), local_files_only=True)
    tokens = tokenizer(plan['instructions'], padding=True, truncation=True, max_length=77, return_tensors='pt')
    assert tokens['input_ids'].max() < config['text_config']['vocab_size']
    start = time.monotonic()
    with torch.no_grad():
        encoded = model(**tokens)
        assert model.config.eos_token_id == 2 and tokenizer.eos_token_id == 49407
        assert (tokens['input_ids'].max(-1).values == tokenizer.eos_token_id).all()
        expected_pool = encoded.last_hidden_state[torch.arange(len(plan['instructions'])), tokens['input_ids'].argmax(-1)]
        assert torch.equal(model.text_projection(expected_pool), encoded.text_embeds)
        text = F.normalize(encoded.text_embeds.float(), dim=-1)
    text_seconds = time.monotonic() - start
    text_parameters = sum(p.numel() for p in model.parameters())
    del model
    # Official normalization divides by the file called "var" directly, used as std.
    # Undo that exact operation, including its published BF16 statistics conversion.
    stats = ASSETS / 'theia_stats'
    mean = torch.from_numpy(np.load(stats / 'imagenet_mean_openai_clip-vit-large-patch14.npy', allow_pickle=False)).to(torch.bfloat16).float().reshape(1, 1, 1024)
    scale = torch.from_numpy(np.load(stats / 'imagenet_var_openai_clip-vit-large-patch14.npy', allow_pickle=False)).to(torch.bfloat16).float().reshape(1, 1, 1024)
    assert torch.isfinite(mean).all() and torch.isfinite(scale).all() and (scale > 0).all()
    readout = load_readout()
    teacher_identity = json.loads((ROOT / plan['cache_root'] / 'identity.json').read_text())
    rows, raw_maps, contrast_maps, rgb_images = [], [], [], []
    decoder_seconds = 0.
    for window in plan['windows']:
        for view, camera in enumerate(['image', 'wrist_image']):
            video = ROOT / window['videos'][view]
            rgb = None
            with av.open(str(video)) as container:
                container.streams.video[0].codec_context.thread_count = 1
                for frame_index, frame in enumerate(container.decode(video=0)):
                    if frame_index == window['frame']:
                        rgb = frame.to_ndarray(format='rgb24'); break
            assert rgb is not None and rgb.shape == (256, 256, 3)
            rgb_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
            payload_path = ROOT / window['features'][view]
            payload = torch.load(payload_path, map_location='cpu', weights_only=False)
            assert payload['rgb_sha256'] == rgb_hash
            assert payload['teacher_identity'] == identity_hash(teacher_identity)
            feature = payload['feature']
            assert feature.shape == (14, 14, 768) and feature.dtype == torch.bfloat16 and torch.isfinite(feature).all()
            start = time.monotonic()
            with torch.no_grad():
                predicted = readout(feature.float().reshape(1, 196, 768), backbone_no_cls=True)
                assert predicted.shape == (1, 256, 1024) and torch.isfinite(predicted).all()
                restored = predicted * scale + mean
                # Applying the image-level CLIP post-LN/projection to patches is our
                # exploratory readout, not a published localization guarantee.
                projected = F.linear(F.layer_norm(restored, (1024,), ln_weight, ln_bias,
                                                  config['vision_config']['layer_norm_eps']), projection)
                scores = F.normalize(projected, dim=-1) @ text.T
                task = window['task_index']
                correct = scores[0, :, task]
                contrast = correct - (scores[0].sum(-1) - correct) / 9
                uniform = torch.full((196,), 1/196.)
                maps, details = [], {}
                for name, values in [('raw', correct), ('contrast', contrast)]:
                    grid = F.interpolate(values.reshape(1, 1, 16, 16), (14, 14), mode='area').flatten()
                    probability = torch.softmax(grid / plan['spatial_temperature'], dim=0)
                    assert torch.isfinite(probability).all() and abs(float(probability.sum())-1) < 1e-5
                    maps.append(probability.reshape(14, 14).numpy())
                    details.update({name+'_entropy_over_log196':float(-(probability*probability.clamp_min(1e-30).log()).sum()/math.log(196)),
                                    name+'_TV_from_uniform':float((probability-uniform).abs().sum()/2),
                                    name+'_top20_mass':float(probability.topk(20).values.sum())})
                mean_scores = scores[0].mean(0)
                others = torch.cat([mean_scores[:task], mean_scores[task+1:]])
                details.update(instruction_rank=1+int((others > mean_scores[task]).sum()),
                    correct_over_best_other_margin=float(mean_scores[task]-others.max()),
                    correct_score_min=float(correct.min()), correct_score_max=float(correct.max()))
            decoder_seconds += time.monotonic()-start
            rows.append(dict(task_index=task, episode_index=window['episode_index'], frame=window['frame'],
                fraction=window['fraction'], camera=camera, instruction=plan['instructions'][task],
                rgb_sha256=rgb_hash, feature_sha256=sha(payload_path), **details))
            rgb_images.append(rgb);raw_maps.append(maps[0]);contrast_maps.append(maps[1])
    assert len(rows) == 40 and len({(r['task_index'],r['fraction'],r['camera']) for r in rows}) == 40
    with (output / 'measurements.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(output / 'maps.npz', raw=np.stack(raw_maps), contrast=np.stack(contrast_maps), text_embeddings=text.numpy())
    font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'), 12)
    for board_index, begin in enumerate(range(0, 40, 8)):
        board = Image.new('RGB', (768, 30+8*326), 'white');draw=ImageDraw.Draw(board)
        draw.text((8,5),'RGB | task-score map | task-minus-other-instructions map; fixed display 0..3/196', fill='black', font=font)
        for local, index in enumerate(range(begin, min(begin+8, 40))):
            row = rows[index]; y = 30+326*local
            caption = f"train task{row['task_index']} e{row['episode_index']} f{row['frame']} {row['camera']} rank={row['instruction_rank']}/10; " + row['instruction']
            for j, line in enumerate(textwrap.wrap(caption, width=111)[:3]):draw.text((3,y+13*j), line, fill='black', font=font)
            draw.text((3,y+41), f"TV raw={row['raw_TV_from_uniform']:.3f}, contrast={row['contrast_TV_from_uniform']:.3f}; cosine range {row['correct_score_min']:.3f}..{row['correct_score_max']:.3f}", fill='black', font=font)
            rgb = rgb_images[index];board.paste(Image.fromarray(rgb), (0,y+65))
            for column, weights in [(1,raw_maps[index]),(2,contrast_maps[index])]:
                intensity=np.uint8(np.clip(weights/(3/196.),0,1)*255)
                heat=cv2.cvtColor(cv2.applyColorMap(cv2.resize(intensity,(256,256),interpolation=cv2.INTER_NEAREST),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
                overlay=np.uint8(.45*rgb+.55*heat)
                board.paste(Image.fromarray(overlay),(256*column,y+65))
        board.save(output / f'board_{board_index:02d}.png')
    per_view = {}
    for camera in ['image','wrist_image']:
        group=[r for r in rows if r['camera']==camera]
        per_view[camera]=dict(images=len(group),correct_instruction_top1=sum(r['instruction_rank']==1 for r in group),
            mean_rank=float(np.mean([r['instruction_rank'] for r in group])),
            **{field:float(np.mean([r[field] for r in group])) for field in rows[0] if any(field.startswith(p) for p in ['raw_','contrast_'])})
    result=dict(status='completed_readonly_clean_teacher_diagnostic',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'],images=40,episodes=10,windows=20,per_view=per_view,
        CLIP_text_forward_seconds=text_seconds,Theia_readout_and_relevance_seconds=decoder_seconds,
        actual_CLIP_text_parameters=text_parameters,new_image_encoder_calls=0,CLIP_vision_encoder_constructed=False,
        learned_text_parameters_strict_load=True,constant_position_buffer_exact=True,
        legacy_EOS2_argmax_pooling_exact=True,
        original_teacher_feature_cache_writes=0,new_policy_parameters=0,new_training_updates=0,new_rollouts=0,new_GPU_compute=0,
        published_normalization_inverse='prediction * published_var_file_BF16 + published_mean_file_BF16; official code uses var as std, no guessed sqrt',
        speculative_interface='Post-LN+visual-projection applied to translated patch tokens; not official CLIP localization, no GT object mask or localization accuracy.',
        precision='CPU FP32 on existing BF16 encoder targets; future GPU BF16 equivalence not tested',
        storage=storage,policy_training_admitted=False,human_reviews=0)
    write(output / 'summary.json',result)
    write(BASE / 'completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(output/'summary.json')))
    assert not torch.cuda.is_initialized()
    print('Completed all40 clean images and5 fixed boards; no policy training/rollouts or OOD inputs.')


if __name__ == '__main__':
    main()
