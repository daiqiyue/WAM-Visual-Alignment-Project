# WAM Phase 1: released LIBERO base diagnosis

This report reflects files actually saved by the runs. Downloads, imports, and VAE reconstructions do not count as successful future predictions. Simulator success is obtained from the environment only. Missing measurements remain unavailable.

## Execution evidence

- `outputs/preview/dit4dit/run_status.json`: **completed**, Slurm `6597616`.
- `outputs/preview/lightwam/run_status.json`: **completed**, Slurm `6597616`.
- `outputs/smoke/dit4dit/run_status.json`: **failed**, Slurm `6597176`.
- `outputs/smoke/lightwam/run_status.json`: **failed**, Slurm `6597176`.

| Stage | Model | Completed future clips | Simulator success/completed rollouts | Mean generation seconds |
|---|---|---:|---:|---:|
| smoke | lightwam | 1 | 0/0 | 1.327 |
| smoke | dit4dit | 1 | 0/0 | 8.221 |
| preview | lightwam | 3 | 0/0 | 1.075 |
| preview | dit4dit | 3 | 0/0 | 0.921 |
| pilot | lightwam | 0 | 0/0 | not measured |
| pilot | dit4dit | 0 | 0/0 | not measured |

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

Verified asset bytes: 63,815,468,951; allocated environment bytes: 8,847,515,648; allocated output bytes: 22,573,056. Project budget 120 GB, reserve target 20 GB. No other projects/caches were deleted.


Commands and fixed download URLs are in `evidence/commands.jsonl`; Slurm logs preserve host/job/exit status. Run `scripts/inventory.py`, `scripts/prepare_assets.py --download`, `scripts/prepare_cases.py --download`, and `scripts/setup_env.sh` for a fresh preparation. `scripts/smoke.sbatch` runs both models sequentially on the verified PACE account/partition/QOS and H100. `scripts/pilot.sbatch` is run only after smoke and throughput/budget review. `scripts/report.py` regenerates this report from saved measurements without inventing missing results.
