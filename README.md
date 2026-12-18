# Does Visual Alignment Improve Robot Control Under Visual Shifts?

Deep Learning final project · Qiyue Dai, GyuYeop Do, Yuzhuo Chen

A robot can succeed in a familiar kitchen and fail when the lighting or background changes. We asked whether teaching its video model what to look for helps it finish the same tasks under these changes. Our own experiment teaches the policy to locate two objects in the wrist camera.

**Main finding.** Under visual shifts, AGRA completed 11 more trials than ordinary continued training (144 vs. 133 out of 267). Its advantage over a frozen video model was only five trials. The wrist loss recovered 14 cases and lost four in a separate one-seed development comparison. The strongest remaining challenge was background texture.

[Results by condition](#results) · [Training instructions](experiments/README.md) · [Recorded metrics](results/) · [Learning curves](history/alignment/v5/learning_progress.md) · [Research archive](history/INDEX.md)

## Quick start

Clone the repository and run the analysis from its root. The first run needs only Python 3.10+.

```bash
git clone https://github.com/daiqiyue/WAM-Visual-Alignment-Project.git
cd WAM-Visual-Alignment-Project
python3 reproduce.py
```

The terminal should show **133 → 144** successes for continued training vs. AGRA and **62 → 72** for the separate wrist comparison. For an exact CSV check on Linux, run the following after the command above.

```bash
for f in results/*.csv; do cmp "$f" "outputs/${f##*/}" || exit 1; done
```

The root workflow lets you recompute the course results or train new policies in a separate workspace. The [historical research tree](history/INDEX.md) records how we arrived here and what we tried later. It includes incomplete runs, unsuccessful ideas and cluster-specific scripts. Use the root workflow for a fresh installation.

## From pixels to actions

A demonstration contains an instruction, a sequence of images from two cameras, robot state and the demonstrator's actions. During a rollout the simulator supplies the current observations. The policy predicts a chunk of actions, executes part of it and observes again. Small deviations can change what the robot sees next, so we measure whether the simulator actually reports task completion.

```text
external camera + wrist camera + instruction
                     |
             Cosmos video DiT  <-- noisy future positions
                     |
       block 17 video memory (784 tokens)
                     |
         action DiT + state + noisy actions
                     |
        action chunk -> simulator -> next observation
```

This diagram describes the v3 interface. Each temporal group contains 14 × 28 tokens, with the two camera views side by side. One group represents the present. The other starts from future noise. A policy can therefore use predictive features without generating a complete RGB movie on every call. Ground-truth future images enter supervised training targets only. The [interface audit](history/representation_path_audit.md) explains this distinction.

We kept the released action expert for the main comparison. Each policy learned its own action adapters from the common starting point. This lets the policy adjust to a changed representation without requiring a randomly initialized action expert. The later wrist experiment uses multiple video layers and has its own control.


| Goal | Start here |
| --- | --- |
| Check the reported results on a laptop | [Recompute the tables](#reproduce-the-report) |
| Install the environment and download the public inputs | [Set up a new machine](#run-from-a-new-machine-without-conv_ai) |
| Train policies or evaluate in simulation | [Experiment guide](experiments/README.md) |

## Reproduce the report

From the directory containing this README, run the following with **Python 3.10 or later**. The tables use the Python standard library and the included trial records. No GPU, model downloads or internet access are needed.

```bash
python3 reproduce.py
```

The command checks input hashes, matches cases across policies and writes seven CSV files to `outputs/`. Run it with `--out another_directory` to keep a separate copy. To also draw the S-VAM validation curves, install Matplotlib in a separate Python environment or use the GPU environment below.

```bash
python3 -m pip install "matplotlib>=3.6"
python3 reproduce.py --plot
```

| Report item | Generated file |
| --- | --- |
| Clean, C0 and category-level counts | `breakdown.csv` |
| Paired success rates and counts | `formal.csv` |
| Individual training seeds | `by_seed.csv` |
| Task-balanced differences and 95% bootstrap intervals | `task_macro_intervals.csv` |
| Predicted-future interventions | `svam_ablation.csv` |
| Measured validation errors | `svam_validation.csv`, optional `svam_validation.png` |
| Wrist localization by visual shift | `wrist.csv` |

## Run from a new machine without Conv_AI

This route starts from the **released DiT4DiT LIBERO policy (C0)**. It covers post-training and development rollouts. You can reconstruct the wrist starting point locally. The original report tables above use archived outcomes. The launcher keeps the previously exposed final cases out of new evaluations.

### 1. Prepare Linux and Python

Use a Linux x86-64 host with Python 3.10, Git, a C/C++ toolchain and enough space for the downloads, extracted simulator assets, Python packages and outputs. Full training uses a Slurm compute node with one visible NVIDIA GPU, BF16 support, a CUDA 12.8-compatible driver and NVIDIA EGL. The course jobs used an H100 80 GB. The staging code checks for 35 GB free in the node's `/tmp`. CPU table reproduction has none of these GPU requirements.

On Ubuntu 22.04 the following are example system dependencies. On a managed cluster use the corresponding system modules or ask the administrator to supply missing shared libraries. The [Wand bindings](https://docs.wand-py.org/en/latest/guide/install.html) need ImageMagick with MagickWand. A GPU driver with working NVIDIA EGL is still required for rendering.

```bash
sudo apt-get update
sudo apt-get install -y git build-essential python3.10-venv python3.10-dev \
  libgl1 libegl1 libglib2.0-0 libglfw3 libosmesa6 libglew-dev \
  imagemagick libmagickwand-dev ffmpeg
```

From the repository root containing `reproduce.py`, choose a **new** writable parent visible to the compute nodes. The example uses a sibling directory. Keep the inputs and run outputs separate. Use the same shell for the commands below.

```bash
export PROJECT="$PWD"
export WORKSPACE="$(dirname "$PROJECT")/dml-inputs"
export RUN="$(dirname "$PROJECT")/dml-run-01"
python3.10 -m venv "$WORKSPACE/phase1/envs/models"
source "$WORKSPACE/phase1/envs/models/bin/activate"
python -m pip install --upgrade pip wheel setuptools==75.8.2
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r setup/requirements.txt
python -m pip check
```

The [PyTorch wheel pair](https://pytorch.org/get-started/previous-versions/) matches the training environment. [requirements.txt](setup/requirements.txt) pins the direct dependencies, including the [Diffusers Git revision](https://github.com/huggingface/diffusers/commit/3996788b602eaae4da41a1d45726b62e662b73cf) used for Cosmos. Skip the older vendor requirements files. They specify conflicting versions.

### 2. Get access and inspect the downloads

Sign in to Hugging Face and accept the access terms on [Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) and [DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m). Wait for access before downloading those weights. Use your own read token at the [interactive CLI prompt](https://huggingface.co/docs/huggingface_hub/en/guides/cli). Keep credentials out of the checkout and logs.

```bash
hf auth login
hf auth whoami
python setup/bootstrap.py plan
```

The plan runs offline. The full Hub payload is **56.99 GB** in decimal units, before unpacking, vendor checkouts, the environment, teacher caches and checkpoints. The [resource manifest](setup/resources.json) pins each repository revision. The [episode manifest](experiments/protocol/episodes.sha256) lists the 1,137 exact dataset paths and SHA-256 hashes.

| Source | Downloaded content | Approx. GB |
| --- | --- | ---: |
| [DiT4DiT](https://huggingface.co/mondo-robotics/dit4dit-model) | LIBERO policy weights, config and normalization statistics | 21.28 |
| [Cosmos](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) | Video model, VAE, scheduler, text encoder and tokenizer | 21.23 |
| [Depth Anything 3](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE) | S-VAM geometry teacher | 6.76 |
| [DINOv2](https://huggingface.co/facebook/dinov2-with-registers-base) | S-VAM and AGRA semantic teacher | 0.35 |
| [DINOv3](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) | Robust-WAM supervision | 0.34 |
| [Clean LIBERO-10](https://huggingface.co/datasets/IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot) | 379 Parquet files and two camera videos per episode | 0.63 |
| [LIBERO-Plus](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main) | Official `assets.zip` for evaluation | 6.40 |

### 3. Download the pinned inputs

Run these on a host with outbound internet access. The setup script creates the directory layout expected by the training code. It checks the four Git revisions, skips already verified files and stops on a mismatch. You can repeat an interrupted stage.

```bash
python setup/bootstrap.py code "$WORKSPACE"
python setup/bootstrap.py models "$WORKSPACE"
python setup/bootstrap.py data "$WORKSPACE"
python setup/bootstrap.py plus "$WORKSPACE"
python setup/bootstrap.py verify "$WORKSPACE"
```

For a full setup, the first four stages can also be run with `python setup/bootstrap.py all "$WORKSPACE"`. The first command checks out [DiT4DiT](https://github.com/Mondo-Robotics/DiT4DiT), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [S-VAM](https://github.com/Haodong-Yan/S-VAM) with its Depth Anything 3 code, and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus). The next commands download the weights, clean demonstration files and simulator assets respectively. The Plus stage verifies the archive before extracting it and linking the assets into the simulator. Keep this workspace in place while running experiments. The final verification reads the local files without downloading.

If DINOv3 access is pending, append `--without-dinov3` to the `models`, `verify` and `prepare.py` commands. Skip `robustwam_cosmos` until the models and verification stages succeed without that option. Cosmos access is required for every training mode. HTTP 401 or 403 usually means the active account lacks access to a required repository.

### 4. Check the environment and start an experiment

```bash
python experiments/prepare.py "$WORKSPACE" "$RUN"
cd "$RUN"
bash run.sh doctor
bash run.sh check
```

The `doctor` command checks library imports without a GPU. If MagickWand cannot be found, install ImageMagick and its development libraries or load the site module. For a nonstandard installation, export `MAGICK_HOME` to its prefix and add the corresponding library directory to `LD_LIBRARY_PATH`. Run the check again before requesting a GPU.

The CPU checks verify the split, masks, camera and time mapping, trial reset, wrist gradients and wrist sample order. Run `bash run.sh audit` next **inside a Slurm GPU allocation**. Then follow the [training and simulator guide](experiments/README.md) for the three alignment methods, controls and wrist experiment. Re-enter `$RUN` after changing nodes. The launcher uses the Python environment linked into that directory.

The wrist experiment needs a shared 5,000-update checkpoint. On a fresh installation, `bash run.sh wrist-base` builds it from C0. The two continuations share that checkpoint and optimizer state. No historical course checkpoint or private readout is needed for this route.

**Verification scope.** The packaged tables, CPU checks, original file hashes and sample ordering were checked with the course assets. A clean network installation, extraction of the entire Plus archive, and end-to-end GPU training and rollouts have not been revalidated on a second machine. New results can vary with the GPU, libraries and renderer.

## What we compared

The starting policy was the released DiT4DiT checkpoint with Cosmos-Predict2.5-2B. It had already seen `libero_all`. We used 308 clean LIBERO-10 demonstrations for post-training and held out 71 by episode. The visual shifts came from a **LIBERO-Plus Long subset**. We used them only for evaluation.

| Approach | What the policy learns | Matched control |
| --- | --- | --- |
| AGRA adaptation | Match DINOv2 image patches at video block 8. The action expert reads block 17. | Continued training and a second baseline with frozen video weights |
| S-VAM adaptation | Predict semantic and depth features from the model’s own generated video, then fuse them into the action input. | Same fusion architecture with undistilled predictors |
| Robust-WAM adaptation | Predict real future DINOv3 features from learned time and camera queries. | Same queries without prediction loss |
| Our wrist localization | Locate the two task objects using a frozen readout on current wrist features. The readout is removed for deployment. | Same starting policy, optimizer state and training windows without localization loss |

## Training recipe and controls

The methods are Cosmos adaptations of prior work. We developed the wrist localization objective. The main comparison crosses **seven configurations with seeds 0, 1 and 2**. Each trains independently for 5,000 action updates. C0 is evaluated once as a reference. It is never counted as three independent runs. See the [training lock](experiments/protocol/formal_config_v3.json), [implementation differences](history/alignment/v5/method_fidelity.md) and [completion records](experiments/protocol/formal_training_complete_v3.json).

| Component | Implementation |
| --- | --- |
| Post-training | Clean LIBERO-10, 308 training episodes and 71 episode-disjoint validation episodes. The released checkpoint already saw the broader LIBERO collection. |
| Policy optimizer | AdamW, constant learning rate 1e-5, betas (0.9, 0.95), weight decay 1e-8, gradient norm limit 1 |
| Low-rank adaptation | Rank 8 on query and value projections of the action expert and any trainable video backbone |
| Main objectives | Action flow matching with weight 1. Video flow matching with weight 1 for trainable video branches on fully valid future clips. Tail masks exclude unavailable supervision. |
| AGRA | Weight 0.1 on mean cosine distance over valid DINOv2 patches. Train the video adapters and small projector. |
| Robust-WAM | Weight 0.1 on mean cosine distance over valid DINOv3 CLS targets. Keep the queries at inference and drop the auxiliary head. |
| S-VAM distillation | Separate 8,000 AdamW updates per seed at 1e-4, batch 1, no gradient accumulation. Semantic and depth MSE each have weight 1. |
| Wrist continuation | Another 5,000 updates for each arm from the same multi-layer 5k checkpoint and optimizer. Spatial cross-entropy weight 0.00100351 every fourth update for the candidate and zero for the control. |

**AGRA.** Block 8 features are projected toward DINOv2 patch features at RGB offsets 0 and 2 for each camera. Offset 2 supervises the single future group used here. The action expert reads block 17. The earlier alignment affects the action input through shared video computation. This design leaves open whether direct access to more aligned layers or times would help. [Projector](experiments/alignment/src/agra.py) · [Training step](experiments/alignment/v3/engine.py)

**S-VAM.** We save a one-step representation and continue sampling with the same noise trajectory. DINOv2 and Depth Anything 3 extract targets from the generated frames. Two predictors learn to approximate those targets. The 300 training clips come from 271 episodes, and the 30 validation clips come from 10 separate episodes. Repeated presentations do not increase the number of demonstrations. During policy training the video model and predictors are frozen, while the fusion module and action adapters learn. Current-frame teachers still cost computation online. The control uses the same fusion and frozen random predictors. [Predictors](experiments/alignment/src/svam.py) · [Target generation](experiments/alignment/v3/generate_targets.py)

**Robust-WAM.** Eight learned queries represent two cameras at offsets 2, 4, 6 and 8. Their time positions correspond to the intended action times. They interact with action tokens and read video memory. Only the supervised arm predicts frozen DINOv3 features from real future observations. The matched query control separates the effect of adding queries from the prediction objective. [Queries](experiments/alignment/src/robustwam.py) · [Losses](experiments/alignment/v3/methods.py)

**Wrist localization.** Each of eight readers adds a residual from one of blocks 0, 4, 8, 12, 15, 19, 23 and 27 to block 17. We fit a pose prior and visual readout using simulator-derived object centers from clean demonstrations. The readout predicts a soft spatial map over the 196 current wrist patches. Freezing it still lets errors flow into the video adapters. Both arms see the same sequence of ordinary training windows across ten tasks. The 1,250 auxiliary updates draw from six labeled tasks. Neither object coordinates nor the readout are needed when acting. [Code](experiments/alignment/wrist/) · [Schedule and labels](experiments/protocol/)

### How to run the comparisons

After setup and the interface audit, follow the [GPU guide](experiments/README.md#2-run-on-an-allocated-gpu). Each command below illustrates one stage inside an allocation. Set the mode and seed explicitly and use the corresponding checkpoint for evaluation. The GPU guide lists the complete mode matrix and prerequisites. Training the same output twice can conflict with saved checkpoints.

```bash
cd "$RUN"
mode=agra_cosmos
seed=0
bash run.sh test "$mode"
bash run.sh train "$mode" "$seed"
ckpt="alignment/v3/outputs/formal_training/$mode/seed$seed/step_05000.pt"
bash run.sh evaluate development "$mode" "$ckpt" --limit 1
```

Check the run's status and restoration test before starting a larger evaluation. Use the [S-VAM sequence](experiments/README.md#3-s-vam-targets-and-intervention) before training that branch. Use a separate prepared run for the [wrist pair](experiments/README.md#4-wrist-localization). The launcher supports exposed development cases. The full v3 table can be reconstructed from archived trials. The [historical final protocol](experiments/protocol/final_protocol_v3.json) is available for audit and should not be used to choose new checkpoints.


## Results

### Formal comparison

The 3,278 rows are 22 policy evaluations × 149 trials. Each evaluation includes 50 new clean starts, 10 previously exposed clean starts for pairing, and 89 visual shifts. The table below reports only the **50 new clean starts** for clean performance. [Full breakdown](results/breakdown.csv) includes the other ten separately and the combined count.

| Policy | New clean | Lighting | Background | Sensor noise | OOD micro |
| --- | ---: | ---: | ---: | ---: | ---: |
| C0 | 48/50 (96.0%) | 23/29 (79.3%) | 4/30 (13.3%) | 17/30 (56.7%) | 44/89 (49.4%) |
| Continued | 147/150 (98.0%) | 66/87 (75.9%) | 16/90 (17.8%) | 51/90 (56.7%) | 133/267 (49.8%) |
| Frozen | 142/150 (94.7%) | 67/87 (77.0%) | 18/90 (20.0%) | 54/90 (60.0%) | 139/267 (52.1%) |
| Fusion control | 148/150 (98.7%) | 64/87 (73.6%) | 17/90 (18.9%) | 51/90 (56.7%) | 132/267 (49.4%) |
| S-VAM | 149/150 (99.3%) | 70/87 (80.5%) | 16/90 (17.8%) | 51/90 (56.7%) | 137/267 (51.3%) |
| Query control | 147/150 (98.0%) | 67/87 (77.0%) | 14/90 (15.6%) | 56/90 (62.2%) | 137/267 (51.3%) |
| Robust-WAM | 147/150 (98.0%) | 67/87 (77.0%) | 18/90 (20.0%) | 46/90 (51.1%) | 131/267 (49.1%) |
| AGRA | 150/150 (100.0%) | 71/87 (81.6%) | 18/90 (20.0%) | 55/90 (61.1%) | 144/267 (53.9%) |

**Reading the table.** Micro success divides total successes by total trials. Macro success first balances the variants within each task and perturbation category, then gives each task and category equal weight. A task with fewer lighting variants has less influence on micro than on macro. The same 89 starts are reused across seeds. The reference has one evaluation. It has no training seed.

[Task and category counts](history/alignment/v5/ood_success_by_task_category.csv) · [Variant-level outcomes](history/alignment/v5/ood_success_by_variant.csv) · [Case IDs and tasks](history/alignment/v5/case_mapping_v3.csv) · [Individual trials](data/formal_by_case_v3.csv)

### What changed on paired starts?

**Main comparison.** Each setting used three training seeds, 5,000 updates per seed and the same 89 visual cases per seed. The 267 trials reuse the 89 cases. Each percentage-point difference below uses pooled success counts.

| Method | Control | Control successes | Method successes | Change |
| --- | --- | ---: | ---: | ---: |
| AGRA | Continued training | 133/267 | 144/267 | +4.1 pp |
| AGRA | Frozen video | 139/267 | 144/267 | +1.9 pp |
| S-VAM | Same fusion | 132/267 | 137/267 | +1.9 pp |
| Robust-WAM | Same queries | 137/267 | 131/267 | −2.2 pp |

AGRA improved over continued training in all three seeds. The advantage over frozen video was smaller, and its task-level interval included zero. The interval calculation gives equal weight to tasks and perturbation categories. It resamples the ten tasks with the three observed seeds held fixed.

[Paired flips](results/formal.csv) help interpret the averages. AGRA recovered 16 trials and lost 5 against continued training. Against frozen video it recovered 12 and lost 7. The task-balanced 95% intervals for these two changes were [+1.11, +7.41] and [−0.37, +4.07] percentage points. S-VAM had 14 gains and 9 losses relative to its own control. Robust-WAM had 11 gains and 17 losses. Both [task-level intervals](results/task_macro_intervals.csv) include zero. These are conditional comparisons on this subset, with ten task clusters.

### Did the teachers teach anything?

AGRA's seed-0 validation patch alignment loss fell from 0.9834 to 0.3097. Robust-WAM's seed-0 future prediction head reached 0.6871 cosine at step 5,000, compared with 0.9078 for repeating the current teacher. That score describes the prediction head in a particular validation setting. It does not measure everything encoded in the queries. See [training samples](history/alignment/v5/learning/alignment_training_raw.csv), [validation checkpoints](history/alignment/v5/learning/alignment_validation_points.csv) and [same-state diagnostics](history/alignment/v4/v4_analysis_report.md).

For S-VAM seed 0, held-out future semantic MSE fell from 0.26216 to 0.24148 between updates 6,000 and 8,000. Depth MSE fell from 0.46414 to 0.43979. The late improvements argue against declaring convergence. The small fixed validation pool limits what we can infer about other scenes.

![S-VAM validation future MSE by seed](results/svam_validation.png)

### Closed-loop development checks

**S-VAM development check.** Prediction error was still falling at 8,000 distillation updates. With seed 0, the original future, repeating the predicted present and reversing future order yielded 5/10, 6/10 and 7/10 perturbed successes. All three reached 10/10 clean. This small check found no net benefit from the original future ordering.

The undistilled control scored 6/10, 5/10 and 6/10 on the same perturbed starts. All three control conditions also scored 10/10 clean. The intervention changes only the predicted future slots within each camera and matches their RMS. Starting states and randomization rules are paired. Subsequent physical states can differ. Reordering may itself shift the input distribution. [120 trials](data/svam_ablation.csv) · [Action changes](history/alignment/v5/closedloop_paired_changes.csv)

**Wrist development check.** On a separate, previously examined set, the matched 10,000-step control achieved 62/120 and wrist localization achieved 72/120. The wrist policy recovered 14 cases and lost 4. Both completed 20/20 clean. This one-seed result needs independent confirmation. Its scores cannot be ranked against the main table.

| Visual change | Matched continuation | With wrist supervision | Net |
| --- | ---: | ---: | ---: |
| Lighting | 32/40 | 36/40 | +4 |
| Background | 12/40 | 13/40 | +1 |
| Sensor noise | 18/40 | 23/40 | +5 |

[Paired wrist cases](data/wrist_pairs.csv) · [5,000 update records](history/alignment/v184_query_free_wrist_policy/production/GPU_7205171/updates.jsonl)

## Exploratory work beyond the course comparison

We first checked [released video predictors](history/phase1/report.md) and the [action interface](history/representation_path_audit.md). Generating plausible frames alone cannot establish closed-loop control. We then ran the formal comparison and inspected shared failures, learning curves and intervention results. Subsequent studies used different architectures and exposed development cases. Their scores stay separate.

* [Multi-layer action head and Theia](history/alignment/v6/README.md). This branch examined a newly initialized expert. A later [clean-only comparison](history/alignment/THREE_CLEAN_ALIGNMENT_RESULTS.md) measured 68/120 without alignment, 62/120 with Theia patches, 65/120 with relation distillation, 62/120 with cross-view matching and 70/120 with phase matching. The last method lost a clean trial and its paired interval included zero.
* [V-JEPA2 and the native action interface](history/alignment/native_kv_weight_followup/current_result.md). Following interface checks, we used the 784-token path and matched 5,000 additional updates from a common 10k wrist parent. No new alignment scored 66/120. Both 0.001 and 0.01 current key/value supervision scored 65/120. This did not improve over the matched continuation.
* [Further diagnostics and separate controllers](history/alignment/research_week_20261204/README.md). Later camera, retrieval and manipulation studies sometimes use custom perturbations or fewer tasks. Check each protocol before interpreting results. Earlier augmentation studies in the archive are excluded from the clean-only comparisons.

The most consistent observation is that better predictions of a visual teacher can coexist with little change in task completion. A useful follow-up would test the wrist signal on independently chosen tasks and seeds, with the same optimizer state and budget in both arms.

## Code and data

| Location | Purpose |
| --- | --- |
| [reproduce.py](reproduce.py) | Recompute tables, paired differences and plots |
| [data/](data/) | Trial outcomes, S-VAM measurements and original source hashes |
| [experiments/alignment/v3/](experiments/alignment/v3/) | Shared video pass, teacher targets, losses, training and checkpoint code |
| [experiments/alignment/src/](experiments/alignment/src/) | LoRA, S-VAM, Robust-WAM and AGRA modules |
| [intervention.py](experiments/alignment/intervention.py) | Prediction replacements and per-view scale matching |
| [wrist/](experiments/alignment/wrist/) | Wrist readout, residual bridges, auxiliary gradient and paired continuation |
| [protocol/](experiments/protocol/) | Data split, model identities, case lists, wrist labels and training order |

The full historical CSV contains 3,278 trials, including clean trials and a released reference. The main table uses only 1,869 Plus rows from the seven trained configurations. The two development analyses have separate inputs. All previously reported cases are exposed.

For training, checkpoint restoration and simulator runs, see **[GPU reproduction](experiments/README.md)**. Those steps require external assets and a prepared robotics environment. The archive contains no weights, raw videos, Python environments or simulator assets.


## Troubleshooting and scope

| Symptom | Check |
| --- | --- |
| Input changed or source mismatch | Use a fresh clone. Run `sha256sum -c SHA256SUMS` on Linux. Keep original data and protocol locks unchanged. |
| Missing checkpoint or incomplete distillation | Verify the seed, the status file, restoration test and expected step. The S-VAM teacher stage must finish before training the distilled arm. |
| EGL or renderer failure | Verify an allocated GPU, NVIDIA EGL and MagickWand. Keep invalid runs separate from true simulator step-limit failures. |
| Download or verification failure | Confirm repository access, disk space and revision. Repeat the failed bootstrap stage. Avoid mixing a different dataset split or vendor revision. |
| Different new numbers | Compare seed, checkpoint parent, training order, GPU precision, renderer and initial observation hashes before attributing differences to alignment. |

**Public release boundary.** The portable reproduction package covers the course comparison and wrist pair. The history tree provides research source and result records for inspection. It excludes private machine configuration, third-party checkouts, credentials, checkpoints, raw demonstrations, large tensors, videos and redundant job snapshots. Historical plans and progress notes can describe an earlier state or refer to files outside this repository. Model and dataset access remains subject to each provider's terms.
