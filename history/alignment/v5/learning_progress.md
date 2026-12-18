# Learning progress — recovered measurements, no new training

Updated UTC 2026-10-28T17:16:56.238436+00:00. All sources and unmodified raw points are indexed in learning/summary.json. No GPU checkpoint supplement was necessary for the recorded core target-learning curves.

## S-VAM optimization and sampling

8,000 means optimizer.step updates for **each** decoupler initialization. Both branches update on each step through their summed MSE. Batch1, accumulation1, AdamW LR1e-4 constant (no scheduler), weight decay1e-8, joint clip1. Each seed sees8,000 presentations of300 fixed generated-target clips: first200 clips27 times, last100 clips26 times (26.67 passes). There are271 unique train episodes, not8,000 independent demonstrations; validation30 clips come from10 separate episodes. Video/teachers are frozen and target noise trajectories are fixed. Validation never enters the optimizer.

Historical evaluation checks30 fixed train cases and all30 validation cases. Training objective loss is separately logged every25 updates on its rotating single case and allfive RGB times. The figure below uses matched **future** train-probe/validation MSE and future repeat-current reference. All available raw points are plotted; no smoothed values replace them. Seed0 has no1500-point measurement; it is not imputed.

![S-VAM raw learning curves](figures/svam_learning_raw.png)

![S-VAM training objective](figures/svam_training_objective_raw.png)

## Fixed late-training comparisons

|seed|branch|interval|val future MSE start→end|relative reduction|cosine start→end|improved cases/30|improved episodes/10|
|---:|---|---|---|---:|---|---:|---:|
|0|semantic|4000→8000|0.26838→0.24148|10.02%|0.80426→0.82623|30|10|
|0|semantic|6000→8000|0.26216→0.24148|7.89%|0.80942→0.82623|27|9|
|0|geometry|4000→8000|0.50091→0.43979|12.20%|0.89052→0.90216|30|10|
|0|geometry|6000→8000|0.46414→0.43979|5.25%|0.89657→0.90216|28|10|
|1|semantic|4000→8000|0.26650→0.24179|9.27%|0.80560→0.82573|30|10|
|1|semantic|6000→8000|0.26605→0.24179|9.12%|0.80578→0.82573|27|9|
|1|geometry|4000→8000|0.50062→0.43633|12.84%|0.89040→0.90185|30|10|
|1|geometry|6000→8000|0.46819→0.43633|6.80%|0.89617→0.90185|29|10|
|2|semantic|4000→8000|0.26707→0.23884|10.57%|0.80541→0.82823|30|10|
|2|semantic|6000→8000|0.25189→0.23884|5.18%|0.81726→0.82823|26|9|
|2|geometry|4000→8000|0.50198→0.43811|12.72%|0.89025→0.90235|30|10|
|2|geometry|6000→8000|0.46510→0.43811|5.80%|0.89638→0.90235|28|9|

**判断：尚无8,000步已充分或已平台化的证据。** 三个seed在6,000→8,000的语义验证MSE仍下降5.18%–9.12%，几何下降5.25%–6.80%，各分支覆盖9或10个验证episode；验证cos也上升。这是同一固定小型生成目标分布上的进展，不代表泛化控制收益。不能把这组结果写成已经收敛，也不因此自动启动续训。

![All-time matched objective](figures/svam_all_time_MSE_raw.png)

The optimizer can fit the target and heldout target learning progresses. Step count alone establishes neither convergence nor a plateau. The fixed late intervals retain per-case and per-episode differences; frames/noise within an episode are not independent demonstrations. This narrow generated-target pool does not establish generalization to arbitrary futures. The repeat-current cosine/all-time MSE references are exact CPU arithmetic on existing saved target tensors; prediction curves remain original measured model outputs, without new inference. Current-time/per-camera prediction curves remain unavailable.

## Distillation and target-generation costs

|operation|actual Slurm jobs|sum active wall seconds|allocated GPU-hours|
|---|---|---:|---:|
|decoder_seed0|6619834,6619911,6619944|471|0.1308|
|decoder_seed1|6620692|488|0.1356|
|decoder_seed2|6620693|488|0.1356|
|target_generation_and_teacher_extraction|6619417,6619565,6619566|1458|0.4050|
|archived_earlier_sampler_precision_target_attempt|6619301|308|0.0856|

The330 saved generation records sum to728.09s for sampling/first-hidden/native-trajectory checks/RGB conversion. This excludes teacher extraction, video encoding and setup. Retained-corpus production includes the first30-case native diagnostic job plus the two jobs that newly generated the remaining300cases; omitting the reused first30 would undercount cost. The earlier archived sampler-precision attempt is listed separately. A separate teacher-only stopwatch is unavailable. Decoder allocations include loading330 cached samples, validation and checkpoint I/O; optimization-only time is unavailable. Concurrent jobs are summed as GPU cost, not described as serial elapsed wall time. These costs are not the full v3 bill.

## AGRA and Robust-WAM

Each curve belongs to the checkpoint lineage used in the completed formal comparison: the four reused seed0 pilots remain identified by their actual checkpoint paths; no unrelated pilot/formal curves are joined. Training action/video/alignment losses are separate. Validation is142 fixed windows/71 old episode-disjoint episodes. Robust `query_future_cosine` in old logs means the **auxiliary head output** after training-style noisy-GT-action validation, not all raw-query information. Different teachers and losses cannot be ranked by their numerical scale.

![AGRA learning](figures/agra_cosmos_learning_raw.png)

![Robust learning](figures/robustwam_cosmos_learning_raw.png)

|mode|seed|step|val action loss|val alignment loss|current cosine|future/head cosine|repeat-current cosine|
|---|---:|---:|---:|---:|---:|---:|---:|
|agra_cosmos|0|0|0.004347|0.983393|0.025043|0.008171|unavailable|
|agra_cosmos|0|500|0.004339|0.696558|0.387470|0.219413|unavailable|
|agra_cosmos|0|1000|0.004348|0.546151|0.512211|0.395487|unavailable|
|agra_cosmos|0|2500|0.004357|0.392148|0.634422|0.581282|unavailable|
|agra_cosmos|0|5000|0.004374|0.309721|0.698591|0.681966|unavailable|
|agra_cosmos|1|0|0.004347|0.992925|0.014713|-0.000562|unavailable|
|agra_cosmos|1|500|0.004335|0.700679|0.386461|0.212181|unavailable|
|agra_cosmos|1|1000|0.004347|0.548196|0.513291|0.390317|unavailable|
|agra_cosmos|1|2500|0.004342|0.391613|0.636196|0.580578|unavailable|
|agra_cosmos|1|5000|0.004332|0.309493|0.698963|0.682051|unavailable|
|agra_cosmos|2|0|0.004347|0.997837|0.002410|0.001916|unavailable|
|agra_cosmos|2|500|0.004362|0.703191|0.378688|0.214930|unavailable|
|agra_cosmos|2|1000|0.004336|0.547380|0.511954|0.393286|unavailable|
|agra_cosmos|2|2500|0.004337|0.391726|0.635271|0.581277|unavailable|
|agra_cosmos|2|5000|0.004350|0.309367|0.698800|0.682465|unavailable|
|robustwam_cosmos|0|0|0.084300|0.992114|unavailable|0.007886|0.907796|
|robustwam_cosmos|0|500|0.065373|0.346413|unavailable|0.653587|0.907796|
|robustwam_cosmos|0|1000|0.038194|0.339031|unavailable|0.660969|0.907796|
|robustwam_cosmos|0|2500|0.013309|0.329999|unavailable|0.670001|0.907796|
|robustwam_cosmos|0|5000|0.008765|0.312882|unavailable|0.687118|0.907796|
|robustwam_cosmos|1|0|0.084549|0.995126|unavailable|0.004874|0.907796|
|robustwam_cosmos|1|500|0.065305|0.345102|unavailable|0.654898|0.907796|
|robustwam_cosmos|1|1000|0.037137|0.338316|unavailable|0.661684|0.907796|
|robustwam_cosmos|1|2500|0.012769|0.331223|unavailable|0.668777|0.907796|
|robustwam_cosmos|1|5000|0.009315|0.324132|unavailable|0.675868|0.907796|
|robustwam_cosmos|2|0|0.084705|1.019233|unavailable|-0.019233|0.907796|
|robustwam_cosmos|2|500|0.068021|0.345546|unavailable|0.654454|0.907796|
|robustwam_cosmos|2|1000|0.041454|0.338239|unavailable|0.661761|0.907796|
|robustwam_cosmos|2|2500|0.013047|0.328291|unavailable|0.671709|0.907796|
|robustwam_cosmos|2|5000|0.008478|0.310257|unavailable|0.689743|0.907796|

**AGRA判断：** 2500→5000的三个seed验证对齐loss均继续下降约21%，当前cos约0.635→0.699、未来约0.581→0.682；有监督目标学习进展，尚无对齐平台证据。验证动作FM loss约0.0043基本持平且seed间方向混合，不能把教师拟合进展当成动作泛化改善。

**Robust判断：** 2500→5000验证动作loss仍下降约27%–35%，辅助头loss下降约2%–5.5%。因此动作适配和辅助目标均不能被称为已充分训练。辅助头cos仍低于repeat-current约0.908；这不代表原始query没有信息，也不自动支持增加训练时长就能改善OOD。V5不启动动作续训。

Unavailable historical curves: per-view decoupler/AGRA/Robust predictions, validation video FM loss, AGRA repeat-current and Robust temporal-delta trajectories. Existing v4 endpoint diagnostics retain their original sample/condition scope; they are not appended as if measured at intermediate checkpoints. No missing point is interpolated or labelled measured. The action FM implementation averages four action-noise copies per window; these are not four independent demonstrations.

## Sufficiency categories

- Training targets can be fit: supported by recorded optimizer and fixed train-probe losses.
- Validation targets progress: supported by the actual raw points and fixed late comparisons.
- Plateau reached: not established by8,000 alone; judge the late validation changes above.
- Full control-training sufficiency: unresolved; all policies independently adapted their own action LoRA for5,000 updates, not full action-head retraining. AGRA/Robust jointly trained action adapters with video adapters; S-VAM froze its learned decouplers/video then trained fusion/action adapters. An intermediate saved checkpoint is not a separate frozen-video experiment requiring another fresh head.

Current and future features already exist in the native action interface. V5 does not modify the action head, precision, normalization, LoRA budget, teachers or losses. A small exploratory closed-loop intervention supplies a different kind of evidence than loss curves; its outputs remain separate from v3 formal results.

Available repeat-current future cosine by camera (reference only; prediction camera curves unavailable):

|branch|external|wrist|
|---|---:|---:|
|semantic|0.87915|0.67998|
|geometry|0.92022|0.80081|

AGRA/Robust validation is only recorded at0/500/1000/2500/5000; lines join measured markers as visual guides, not additional measurements. A plateau in the final few hundred steps cannot be localized. Robust has38 zero auxiliary-loss updates per seed, all with no valid future targets; these are masked losses, not perfect predictions. Seelearning/masked_future_loss_counts.json.
