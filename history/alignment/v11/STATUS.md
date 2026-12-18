# v11 status

最新完成核对：训练2000、40条控制评测与修复分项读出全部COMPLETED/0:0。6869480实际349GPU秒，0/1000/2000各20原验证窗口的aggregate全部复现；旧失败408秒与源码保留，原训练/rollout不受影响。v11实际6852GPU秒，含v10累计11737秒。最新CPU报告与实测曲线：../reviews/20261108_completed/review.md。Theia clean9/10、OOD18/30，对照17/30、自一致性19/30，未见可信额外收益；不延长原配方，暂缓S-VAM扩训。本次没有提交新训练或重跑评测；当前队列为空。以下为历史快照。

v11全部40有效开发rollout完成：clean9/10、OOD18/30（光照9/10、背景5/10、传感器4/10）；同增强无对齐OOD17/30、自一致性19/30。仅多一个旧自一致性也成功的光照案例，背景/传感器不优于无对齐，未见可信额外OOD收益，目标未达。80组新配对、全部reset/cache/RNG/action检查通过，13个真实520步失败、0评测基础设施错误/重跑。独立分项读出失败408GPU秒，错误只在补测索引；CPU6869422实际复现并核对20原样本/60原增强记录后，修复重试6869480已核实H100 RUNNING。原训练/40结果/协议不改。入口alignment/v11/control_completed_findings.md；错误与修复readout_retry/BUG.md。

Earlier snapshots:

v11新策略clean10全部完成：9/10，与同增强无对齐及自一致性两对照的成败标签完全相同。20组clean起点/输入配对、counter/cache/RNG/action检查通过。主评测6868936仍运行，已提交32/40有效结果，完整30条OOD尚未齐，不给整体OOD成绩。CPU前缀/clean审计分别完成2秒/3秒。入口alignment/v11/clean_completed_findings.md。

Earlier snapshots:

v11固定2000训练与CPU终审全部完成：3795GPU秒，参数/全部loss恢复、重复推理、有限权重/source/sampler检查通过。完整曲线已生成并AI查看；终点Theia对齐1-cos0.541103，动作验证无匹配对照优势。40例开发评测6868936已核实RUNNING，无新成功率；CPU汇总6868937/任务配对6868943等待，时间视角读出6868944排在主评测后。入口alignment/v11/training2000_findings.md。

Earlier snapshots:

v11固定2000训练已COMPLETED/0:0，实际3795GPU秒；308episodes/1987windows，精确参数/全部loss恢复及重复推理通过。终点action clean/aug相对同增强无对齐+2.16%/+0.61%，无离线优势；对齐1-cos0.541103。CPU终审6868174运行后才提交40开发rollout，无新成功率。入口alignment/v11/training2000_findings.md。

Earlier snapshots:

v11固定1000验证完成：clean动作FM0.00348304、aug动作FM0.03811608，相比同增强无对齐分别+0.25%/+0.29%，尚无离线优势；Theia验证1-cos0.631079。CPU6868427实际完成116秒，1000权重参数有限，覆盖308episode/999窗口；曲线AI查看、无人类标注。训练6868084仍运行，实际1162/2000步，固定终点和40开发案例不变。无新成功率。入口alignment/v11/paired1000_findings.md。

Earlier snapshots:

Latest verified live: training6868084 RUNNING, 608/2000 contiguous updates,308 eligible training episodes covered. New success rate unavailable. CPU fixed1000 checkpoint/validation/plot readout6868427 is submitted with delayed start, not completed; final endpoint remains2000. Existing terminal gate6868174 and paired-analysis queue6868279 stay pending. Source policy unchanged.

Earlier snapshots:

Latest verified: training6868084 RUNNING, 388/2000 updates, 307/308 eligible training episodes, no validation-episode use. Historical paired-effect CPU6868263 completed2s: oldOOD+6.67pp, task-resampling interval[-6.67,+20]pp; no stability claim. New analysis protocol locked before new rollout outcomes, CPU queue6868279 waits on6868174. Entry diagnostics/execution_findings.md. New success rate unavailable.

Earlier snapshots:

Latest actual: 71/2000 committed updates under job6868084. First16 exact smoke prefix and initial20 clean/aug action validation equal oldv8 control. No new closed-loop result. See training_running_findings.md.

Earlier snapshots:

Actual CPU evaluation pipeline6868148 COMPLETED/0:0 in15seconds: old80 controls and40 exact paired starts audited; actual log/score figures generated and visually inspected by assistant, no human review.13 new pipeline sources frozen. CPU terminal-training gate6868174 verified PENDING on6868084; submits only fixed40 after full2000/restore/source/finite/budget pass. Training6868084 remains RUNNING; no new success rate yet.

Earlier snapshots:

Latest execution: actual smoke6867859 passed699GPU-sec and cost admission. Independent C0 full2000 job6868084 verified RUNNING on one H100; CPU evaluation-pipeline preflight6868148 running. No new rollout score yet. Details smoke_findings.md and evidence/pilot_admission.json.

Earlier snapshots:

Latest verified 2026-11-08: smoke6867859 COMPLETED/0:0,699 allocated GPU seconds. Both16-update arms completed; oldv8 control prefix exact, both all-loss/parameter restore and repeat inference passed. Teacher first-window detached/frozen checks and actual video-LoRA/H17 gradient recorded. No full2000 or new rollout submitted; current user request is status/loss review. See ../training_status_review_latest.md. Older paragraphs below are execution snapshots.

Earlier snapshots:

Implemented clean-target/augmented-H17 objective, unchanged v8 control replay, inherited original C0 expert and projector, and generic exact restore orchestration. CPU clean-pixel/global-RNG/source-route preflight executed; proof evidence/cpu_preflight.json. Actual pretrained combined objective/teacher extraction/GPU gradients/restore/sampling not run yet. No new trained policy or rollout score.

Driver uses frozen v9 train/save/restore machinery with explicit v11 factory/objective/validation bindings; legacy v9 internal field names are orchestration compatibility fields, not its augmentation or self-target objective. Existing v3–v10 source/result files remain untouched.

Decision DECISION.md. Next: freeze sources, check resource admission, real H100 smoke; no full2000 or evaluation before correctness/cost gate.

Execution update: CPU40-seed clean-target/source-route checks passed; inherited loss/bridge proof verified.101 frozen sources, allocated-only entry rejects login before torch. Smoke6867859 is RUNNING on H100 node compute-node, cap900seconds. Startup prolog delay was followed by resumed prolog and a passed source/allocation guard; do not restart merely on slow output. No completed16-update/GPU-gradient/restore result yet, no full2000 or rollout. Combined completedv10 plus all maximumv11 stages16585GPU-sec stays below18000.
