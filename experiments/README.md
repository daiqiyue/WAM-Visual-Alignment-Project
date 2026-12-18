# Training and simulator reproduction

For the numbers in the course report, use [the CPU instructions](../README.md). This guide covers a new run using external model weights and a prepared environment. Nothing here submits jobs or schedules the historical final benchmark. All paths below are relative to the new run directory unless stated otherwise.

## 1. Prepare a separate run

For a clean installation, follow [the environment and download instructions](../README.md#run-from-a-new-machine-without-conv_ai) in the project README. If you have already prepared the run and passed `bash run.sh check`, skip to step 2. An existing workspace with the same layout also works. Use a fresh output path every time.

```bash
export WORKSPACE=/path/to/dml-inputs
export RUN=/path/to/new/dml_run
python3 experiments/prepare.py "$WORKSPACE" "$RUN"
cd "$RUN"
bash run.sh doctor
bash run.sh check
```

Preparation copies the small implementation and protocols into a new directory. It links the external vendor, asset, environment and overlay directories and leaves original outputs separate. Keep the external files available. The check verifies the 1,137 data hashes, 308/71 episode split, tail masks, time and camera order, reset behavior, wrist schedule and direct wrist gradients. The historical reset evidence remains labeled separately.

The GPU path expects the following layout. Use trusted project checkpoints only. Some restore paths read optimizer and random-number state using Python serialization.

| Path under `WORKSPACE` | Required contents |
| --- | --- |
| `phase1/envs/models/bin/python` | Prepared robotics Python environment |
| `phase1/vendor/` | DiT4DiT and LIBERO checkouts pinned in [C0.json](protocol/C0.json) |
| `phase1/assets/` | `mondo-robotics/dit4dit-model/dit4dit_libero`, `nvidia/Cosmos-Predict2.5-2B` and `IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot` |
| `alignment/vendor/` | LIBERO-plus at `4976dc30028e805ff8094b55501d532c48fec182` and S-VAM at `70e89a0f5e2c2b578039d3aba21609effeb706b7` with Depth-Anything-3 |
| `alignment/assets/` | `libero_plus`, `facebook/dinov2-with-registers-base`, `facebook/dinov3-vitb16-pretrain-lvd1689m` and `depth-anything/DA3NESTED-GIANT-LARGE` |
| `alignment/env_overlay/` | Empty directory created by the setup script on a fresh installation. The original cluster also kept graphics libraries here. |

The original environment used Python 3.10.13, PyTorch 2.7.1+cu128, Transformers 4.57.6, Diffusers 0.37.0.dev0, NumPy 1.26.4, SciPy 1.15.3, PyAV 16.0.1, OpenCV 4.11, pandas 2.2.3, PyArrow 23, MuJoCo 2.3.7 and robosuite 1.4.0. This version list describes the prepared environment. The setup procedure installs the pinned Diffusers source and downloads the simulator assets separately. The adapter and teachers use local files only. The package includes no download tokens.

## 2. Run on an allocated GPU

Use the account and partition assigned to you. The original formal training used one H100 80 GB per run. Model staging checks for 35 GB of free node-local space. Keep the same run directory across allocations. All commands below run **inside** a GPU allocation, from `$RUN`. The launcher rejects login nodes. On a Slurm cluster that supports the H100 resource label, an example allocation command is shown below. Adjust the account, partition, GPU label and time for local policy and the stage you are running. This command requests one shell and does not launch a training sequence.

```bash
srun --account="$ACCOUNT" --partition="$PARTITION" --gres=gpu:h100:1 \
  --cpus-per-task=8 --mem=96G --time=02:00:00 --pty bash -l
```

```bash
cd "$RUN"
bash run.sh audit
bash run.sh test continued_baseline
bash run.sh train continued_baseline 0
bash run.sh evaluate development continued_baseline \
  alignment/v3/outputs/formal_training/continued_baseline/seed0/step_05000.pt --limit 1
```

The audit compares the native hidden states and actions against the released interface. The test checks a four-window fit, gradients, future leakage and restoration. The training entry starts from C0 and saves steps 0, 500, 1,000, 2,500 and 5,000. Check `status.json` for completion and `resume_test.passed`. The example consumes one exposed development case. Omitting `--limit` selects 10 clean and 30 perturbed development cases.

For each additional mode, run its test once and train seeds 0, 1 and 2 independently. Each invocation trains a single model. Run the S-VAM preparation below before testing its distilled arm.

| Mode | Trainable path beyond the shared action LoRA |
| --- | --- |
| `continued_baseline` | Video LoRA |
| `frozen_video_baseline` | Video weights frozen |
| `agra_cosmos` | Video LoRA and a patch projector on block 8 |
| `robustwam_query_control` | Video LoRA and eight learned queries with no teacher loss |
| `robustwam_cosmos` | Same query path with a DINOv3 CLS prediction head |
| `svam_structure_control` | Fusion with frozen, randomly initialized decouplers |
| `svam_cosmos` | Same fusion with frozen, distilled decouplers |

For example, run `bash run.sh test agra_cosmos` followed by `bash run.sh train agra_cosmos 1` to train AGRA with seed 1. The action runs use AdamW at 1e-5 with rank-8 query and value LoRA. The alignment coefficient for AGRA and Robust-WAM is 0.1. Trainable video branches also receive video flow matching on valid windows. [The original training lock](protocol/formal_config_v3.json) records all modes and seed rules.

In this comparison the action expert sees 784 tokens from block 17. The first 392 cover the current observation. The next 392 come from a noisy future group. Each group is a 14 × 28 grid, with external and wrist images side by side. AGRA uses RGB offsets 0 and 2 to supervise the two groups. Robust-WAM predicts offsets 2, 4, 6 and 8 for both cameras. True future images supply training targets only.

## 3. S-VAM targets and intervention

After the audit, generate the fixed training and validation targets once. The first command checks 30 predetermined clips. The next reuses those files and fills the rest of the 300 training and 30 validation clips.

```bash
bash run.sh targets --diagnostic-only
bash run.sh targets
bash run.sh fit
bash run.sh distill 0
bash run.sh test svam_cosmos
bash run.sh train svam_cosmos 0
bash run.sh evaluate ablation svam_cosmos \
  alignment/v3/outputs/formal_training/svam_cosmos/seed0/step_05000.pt
```

The first denoising features and generated video use the same initial noise. A 1,024-update four-window check precedes 8,000 joint decoupler updates per seed. Selection uses the sum of held-out future semantic and geometry MSE. Use `bash run.sh distill 1` and `bash run.sh distill 2` for the other seeds. The structure control skips distillation. Both variants still require current-frame teachers during inference.

The ablation uses seed 0, 20 fixed development starts and three conditions per model. To reproduce the structure control, substitute `svam_structure_control` in both the mode and checkpoint path. The intervention preserves T0 and the raw video memory, matches future RMS by time and camera and checks the initial observations and physical states. Later states can diverge. Results appear under `outputs/evaluation/ablation/`.

## 4. Wrist localization

The wrist policy uses a separate multi-layer action input. Its 5,000-step starting point contains eight residual bridges and a matching optimizer state. A main-comparison checkpoint cannot be substituted.

### Build the starting point locally

After the audit, run the following inside a GPU allocation. Use a fresh run directory for the pair. The first command takes 5,000 updates. Each of the next two commands takes another 5,000 updates, independently starting from the first checkpoint.

```bash
cd "$RUN"
bash run.sh wrist-base
bash run.sh wrist native
bash run.sh wrist candidate
bash run.sh evaluate wrist native outputs/wrist/native/step_10000.pt
bash run.sh evaluate wrist candidate outputs/wrist/candidate/step_10000.pt
```

[base.py](alignment/wrist/base.py) reconstructs the original no-teacher initialization using seed 0 and the wrist sampler. It checks the ordered list of 5,000 samples against the training log, covering 4,877 distinct windows from 308 clean episodes. It records the initial trainable-parameter fingerprint and the first 16 loss comparisons in `outputs/wrist/base/prefix.json`. Inspect both fields before interpreting results. A mismatch means the new run differs numerically from the archive. It does not prevent an internally matched comparison. The rebuilt `step_5000.pt` uses a new serialization format. Both continuations verify their actual parent file hash and share the same AdamW state. The released C0, bundled centers and public clean videos supply the inputs. This path omits the old cluster scheduling, validation-only teacher diagnostics and compression jobs.

### Use archived weights if available

The archived route is optional. Use it in a separate run directory to avoid mixing parents. Pass the hash-matched archived 5,000-step checkpoint as a positional argument to both arms. Set `ARCHIVE_BASE` to the actual path of the archived file. If the original readout is available, the candidate also accepts `--readout /path/to/wrist_readout.npz`.

```bash
bash run.sh wrist native "$ARCHIVE_BASE"
bash run.sh wrist candidate "$ARCHIVE_BASE"
```

Omit `--readout` to fit the readout from the bundled clean object centers and the external clean frames. The centers come from simulator replay. Fitting uses 1,022 windows from 179 training episodes across six tasks. The 233 validation windows stay separate. Both policies use the same 5,000 ordinary windows across all ten tasks. The candidate adds one labeled window every fourth update, for 1,250 auxiliary losses.

Each of the eight cross-attention readers uses block 17 plus a residual from one of blocks 0, 4, 8, 12, 15, 19, 23 and 27. The location loss reads the first memory, with direct gradients on its 196 current wrist tokens. A frozen pose prior and a visual ridge regression predict a soft map of both centers. The auxiliary loss is cross-entropy weighted by 0.00100351. The policy runs without the readout at evaluation.

Existing trusted 10,000-step checkpoints can be passed directly to the wrist evaluator instead of retraining. Use `v107_action_key_main/none/GPU_7177286/checkpoint_10000.pt.gz` for the native arm and `v184_query_free_wrist_policy/training/checkpoint_10000.pt.gz` for the candidate, both relative to the historical asset root if you have access to it. The public bootstrap does not download those trained course checkpoints. The evaluator verifies the archived file hashes and canonical first observations. It uses the simulator renderer without the original cluster-specific video compression and glass-render acceleration. A mismatched start stops the run.

## 5. Interpret a rerun

The bundled trial records are the source of the report tables. The launcher writes independent development results, with case metadata, actions and videos. It refuses an existing evaluation directory. A step-limit failure is a policy outcome. A renderer error leaves an incomplete run. Keep both records.

The v3 training core retains its original source hashes. The wrist and intervention code collects the relevant functions from several historical scripts into small modules. The launchers replace the course cluster’s submission chain. The portable package was checked on CPU with the original data and archived wrist parameters. GPU training and closed-loop simulation were not repeated during packaging. The original formal protocol is included for auditing, and its exposed trials are excluded from the new launcher.
