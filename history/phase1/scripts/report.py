#!/usr/bin/env python3
"""Summarize saved evidence; never promotes a missing or failed run to success."""
import csv
import html
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    manifest=json.loads((ROOT/'asset_manifest.json').read_text())
    data_path=ROOT/'data_manifest.json'
    if data_path.exists():
        data=json.loads(data_path.read_text())
        existing={(a['repo_id'],a['file']) for a in manifest['assets']}
        manifest['assets'] += [a for a in data['assets'] if (a['repo_id'],a['file']) not in existing]
        (ROOT/'asset_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows=[]
    for file in sorted((ROOT/'outputs').glob('*/*/*/metadata.json')):
        m=json.loads(file.read_text())
        rollout='rollout_' in file.parent.name
        rows.append({'stage':file.parts[-4], 'model':m['model'],'case_id':m.get('case_id',file.parent.name),'kind':'simulator_rollout' if rollout else 'future_prediction','status':m['status'],'seconds':m.get('elapsed_seconds' if rollout else 'generation_seconds',''),'peak_vram_GiB':round(m.get('peak_allocated_vram_bytes',0)/2**30,3),'success':m.get('success',''),'termination_reason':m.get('termination_reason',''),'native_resolution_hw':str(m.get('native_resolution_hw','')),'prediction_horizon_s':max(m.get('frame_time_s',[0])),'review_status':m.get('review_status','not_applicable'),'path':str(file.relative_to(ROOT))})
    fields=['stage','model','case_id','kind','status','seconds','peak_vram_GiB','success','termination_reason','native_resolution_hw','prediction_horizon_s','review_status','path']
    with (ROOT/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    review_path=ROOT/'review.csv'
    reviewed={}
    if review_path.exists():
        with review_path.open() as f: reviewed={r['output_path']:r for r in csv.DictReader(f)}
    review_fields=['model','case_id','output_path','status','object_identity','instruction_motion','deformation_disappearance_penetration','unprompted_state_change','camera_consistency','repeat_current','notes']
    with review_path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=review_fields);w.writeheader()
        for row in rows:
            if row['kind']!='future_prediction':continue
            entry={'model':row['model'],'case_id':row['case_id'],'output_path':row['path'],'status':'pending',**{k:'pending' for k in review_fields[4:]}}
            w.writerow(reviewed.get(row['path'],entry))
    links=[]
    for r in rows:
        if r['kind']=='future_prediction':
            directory=str(Path(r['path']).parent)
            links.append(f"<article><h2>{html.escape(r['stage']+' / '+r['model']+' / '+r['case_id'])}</h2><p>Status: {r['status']}; review: pending</p><a href='{directory}/contact_sheet.png'><img loading='lazy' width='100%' src='{directory}/contact_sheet.png'></a><p><a href='{directory}/predicted_future.mp4'>Generated future</a> · <a href='{directory}/reference_future.mp4'>Recorded reference</a> · <a href='{directory}/comparison.mp4'>Comparison</a> · <a href='{r['path']}'>Metadata</a></p></article>")
    (ROOT/'review.html').write_text("<!doctype html><meta charset='utf-8'><title>WAM Phase 1 review</title><style>body{font:16px system-ui;max-width:1200px;margin:30px auto}article{border-top:1px solid #ccc;padding:20px 0}</style><h1>WAM Phase 1</h1><p>Generated future, simulator observation, and recorded reference are different artifacts. Fill review.csv; automated image errors are not physical judgment.</p>"+'\n'.join(links))
    verified=[a for a in manifest['assets'] if a['status']=='verified']
    asset_bytes=sum(a.get('actual_bytes',0) for a in verified)
    env_bytes=int(subprocess.check_output(['du','-s','--block-size=1',str(ROOT/'envs')],text=True).split()[0])
    output_bytes=int(subprocess.check_output(['du','-s','--block-size=1',str(ROOT/'outputs')],text=True).split()[0])
    resource={'verified_asset_bytes':asset_bytes,'environment_allocated_bytes':env_bytes,'output_allocated_bytes':output_bytes,'reserve_target_bytes':20_000_000_000}
    (ROOT/'evidence/resource_summary.json').write_text(json.dumps(resource,indent=2)+'\n')
    status=[]
    for path in sorted((ROOT/'outputs').glob('*/*/run_status.json')):
        m=json.loads(path.read_text());status.append(f"- `{path.relative_to(ROOT)}`: **{m['status']}**, Slurm `{m.get('slurm_job_id')}`.")
    stats=[]
    for stage in ['smoke','preview','pilot']:
        for model in ['lightwam','dit4dit']:
            subset=[r for r in rows if r['stage']==stage and r['model']==model]
            predictions=[r for r in subset if r['kind']=='future_prediction' and r['status']=='completed']
            rollouts=[r for r in subset if r['kind']=='simulator_rollout' and r['status']=='completed']
            success=sum(r['success'] is True for r in rollouts)
            avg=sum(float(r['seconds']) for r in predictions)/len(predictions) if predictions else None
            stats.append(f"| {stage} | {model} | {len(predictions)} | {success}/{len(rollouts)} | {avg:.3f} |" if avg is not None else f"| {stage} | {model} | 0 | {success}/{len(rollouts)} | not measured |")
    report='''# WAM Phase 1: released LIBERO base diagnosis

This report reflects files actually saved by the runs. Downloads, imports, and VAE reconstructions do not count as successful future predictions. Simulator success is obtained from the environment only. Missing measurements remain unavailable.

## Execution evidence

'''+ '\n'.join(status)+'''

| Stage | Model | Completed future clips | Simulator success/completed rollouts | Mean generation seconds |
|---|---|---:|---:|---:|
'''+ '\n'.join(stats)+'''

See `summary.csv` for per-case measurements, `review.html` for videos/contact sheets, `review.csv` for physical review, and per-run `load_audit.json` for every upstream load's missing/unexpected/shape differences. Failed run exceptions remain in `run_status.json` and Slurm logs. A generated video appearing successful does not count as simulator success.

## Scope and comparability

Light-WAM is trained on LIBERO-10 only: the pinned release configuration lists only the LIBERO-10 data directory, with corresponding `scripts/train_libero_10.sh`. DiT4DiT explicitly uses `datasets.vla_data.data_mix: libero_all`, combining spatial/object/goal/10. The bounded public search did not verify a Predict2.5-2B checkpoint trained exclusively on LIBERO-10; DiT4DiT is the requested fallback. NVIDIA Cosmos Policy and EasyWAM candidates did not establish the required 10-only training scope. This is a base-selection diagnosis, not a fair pure-backbone ranking or formal OOD benchmark.

The exact code commits, HF SHAs, file paths, source components, sizes and hashes are in `asset_manifest.json`. Cosmos uses the SHA resolved specifically from `diffusers/base/post-trained`; native and diffusers weight formats are never mixed. Shared runtime uses torch 2.7.1+cu128 (Light-WAM's version; one patch above DiT4DiT's 2.7.0 requirement), transformers 4.57.6, and DiT4DiT's exact diffusers commit. The complete installed versions are in `evidence/model-environment.lock.txt`. No existing environment was modified.

## Inputs, temporal mapping, and generation

`cases.jsonl` is frozen before any generation with a SHA256 in `evidence/cases.sha256`: the first metadata demonstration for each of ten tasks, frames 10/42/74, separate fixed generation seeds. These are real recorded RGB observations plus current 8D proprio. Simulator init-state IDs and original simulator versions are unknown for the recorded data, explicitly null/unknown. No fake simulator state or action replay is claimed. Reference is a recorded demonstration at exact original frame indices, not verified replay. No-op removal makes these recorded-frame times nominal 20 Hz rather than guaranteed original wall-clock times.

Camera order is external then wrist. Recorded RGB is used as stored. Simulator images are rotated 180 degrees, matching both native evaluators. Light-WAM uses per-view torchvision Resize to 224, concatenation, [-1,1] scaling, release proprio normalization and the training instruction template. DiT4DiT uses native INTER_AREA resizing, concatenation, current instruction, and interleaved sin/cos proprio for its original action head. Current proprio is not an extra video condition in DiT4DiT's native video extractor.

Light-WAM's 33 action-time frames / stride 4 give 9 video frames, nominal 0..1.6 s. Its video objective average-pools VAE latents by 2; the wrapper encodes only current RGB, pools its anchor, samples independent Gaussian future latents in the trained low-resolution space, runs 20 scheduler updates with the adapted video head, and decodes native 112x224 output. Its action path stays at 224x448 and retains the released direct action expert. Sampling through the full-resolution `infer_joint` path would mismatch this low-resolution training objective, so the diagnostic uses a minimal video-only wrapper around the trained modules.

DiT4DiT uses its adapted Cosmos extractor with 5 frames at nominal indices 0/2/4/6/8 (0..0.4 s), 224x448 output. The independent diagnostic explicitly sets `return_pred_future_video=True` and 20 full sampling steps. The original action extractor retains `future_num_inference_steps=1`, not increased for video quality. Both videos use native text CFG 1 and no real future action conditioning. Predictions are therefore not a test of arbitrary-action causal dynamics or deterministic reproduction of a unique demonstration. The directly common Light-WAM/DiT4DiT future times are 0.2 and 0.4 s; longer Light-WAM times have no counterpart.

Wrappers accept a `CurrentObservation` allowlist, never a full sample or reference. No true future RGB, latents, proprio or actions enter the model. The reference is opened after generation. Smoke repeats generation with fixed conditions/seed while replacing the evaluation reference; pixel hashes and pass/fail are saved. All diagnostics preserve the policy's global CPU/CUDA RNG through `fork_rng` and use dedicated generation generators. VAE `reconstruction.png` is labeled separately. Known condition frame 0 is excluded from clips and descriptive metrics. Raw outputs retain their native size; resizing is only for presentation/comparison. No full hidden-state or attention traces are saved.

## Original-policy simulator check

Both policies retain their released action heads and statistics. Light-WAM uses 32-action chunks, replans every 10 steps, native 30 settling steps and 700-step cap. DiT4DiT uses 8-action chunks, replans every 8 steps, native 10 settling steps and 520-step cap. Both use fixed init state 0 and initialization seed 7; different settling settings are preserved and are a source of differences. MuJoCo/robosuite versions are saved per rollout. The runtime uses MuJoCo 2.3.7 and robosuite 1.4.0; Light-WAM's training data path identifies MuJoCo 3.3.2. Equal seeds across these versions are not asserted to yield equal states. Saved simulator states and video identify the actual state used.

## Physical review and metrics

The review table tracks object identity, instruction motion, disappearance/deformation/penetration, state changes without interaction, camera consistency, and current-frame repetition. Unreviewed cases are pending; uncertain/not_assessable are allowed. Image MAE and repeat-current baseline are descriptive only on comparable recorded time indices, excluding frame 0. They are not human physical judgments, and neither PSNR/SSIM nor a small-sample FVD ranking is used.

## Interfaces and risks for later work

- AGRA: both backbones expose adapted video features and original action heads; future feature adapters must respect different spatial/temporal layouts and normalization. This phase exports videos and measurements, not training features.
- Robust-WAM: preserve preprocessing, first-frame conditioning, noise scales, and independent RNG. Video quality cannot be inferred from action success or a one-step noisy feature call. Simulation-version and four-suite training differences limit robustness comparisons.
- S-VAM: future latent schedules are available independently of policy extraction; causal use of predicted futures would require a later explicit design. Neither current video path is future-action-conditioned, and prediction horizons differ substantially.

No action-head training, model fine-tuning, or alignment was started. These remain outside Phase 1.

## Resources and reproduction

'''+f"Verified asset bytes: {asset_bytes:,}; allocated environment bytes: {env_bytes:,}; allocated output bytes: {output_bytes:,}. Project budget 120 GB, reserve target 20 GB. No other projects/caches were deleted.\n\n"+'''
Commands and fixed download URLs are in `evidence/commands.jsonl`; Slurm logs preserve host/job/exit status. Run `scripts/inventory.py`, `scripts/prepare_assets.py --download`, `scripts/prepare_cases.py --download`, and `scripts/setup_env.sh` for a fresh preparation. `scripts/smoke.sbatch` runs both models sequentially on the verified PACE account/partition/QOS and H100. `scripts/pilot.sbatch` is run only after smoke and throughput/budget review. `scripts/report.py` regenerates this report from saved measurements without inventing missing results.
'''
    (ROOT/'report.md').write_text(report)
    print(f'Summarized {len(rows)} actual case/rollout records')


if __name__=='__main__': main()
