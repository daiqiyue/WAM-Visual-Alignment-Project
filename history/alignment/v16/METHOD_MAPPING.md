v16完整80条旧开发已完成且通过终审：无对齐clean10/10、OOD18/30；memory对齐clean9/10、OOD21/30。OOD三增零损集中两个任务，clean损失009真实520失败，尚非稳定普遍收益，目标未达。40组A/B及60组clean/OOD初始状态精确配对；19050分配GPU秒。入口alignment/v16/completed_findings.md；下一阶段固定配置补seed1/2（尚未运行），140保留未运行。以下旧进度为历史快照。

# v16 mechanism mapping

- Published C0 saw libero_all; post-training uses LIBERO-10 only, unchanged episode-level split.
- Existing v8 relative memory consistency is reused verbatim: eight 1x784x2048 actor memories; detached own-clean target; FP32 relativeMSE. The live video/bridge representations receive its gradient, native head receives primary actionFM. No external teacher, new head, projector, norm or PE.
- Current RGB conditions existing future Gaussian slots. Same future noise and action noise/time across clean/augmented branches; GT future is original video-loss-only. No future-token interface redesign.
- Native base H17 plus residual layers0/4/8/12/15/19/23/27; existing two-camera/time/token ordering unchanged.
- Both methods fresh independent C0, seed0,5000 updates, same cached augmentation/labels/LR; auxiliary weight0/.1 is the only new-pair factor. Full runs do not inherit smoke weights.
- Official optical functions: pinned LIBERO-plus code, external-only, correct pre-policy180 rotation. Original photometric half changes both cameras. Blur/warps preserve nominal grid, not exact pixel correspondence.
- CPU cache/coverage completed. GPU gradients, restore and native inference checks are not yet completed. Planned80 closed-loop trials are old exposed development, not v3final, reserved or full Plus.
- Fixed endpoint and cases are selected before new outcomes. Earlier2000 models differ in budget/augmentation and are historical context only.
- User GPU-hour ceiling removed; actual filesystem and Slurm restrictions remain.

Actual500 measured: CPU6893621 passed82s, finite336 parameters and preserved validation RNG/module flags. Memory-relativeMSE -1.18% vs matched control but actions essentially equal; no control claim. Known-family/known-severity development mapping: diagnostics/exposure_revision1; episode split does not establish unseen physical starts.

Actual1000: 999 windows/308trainEP; four normalized demonstration quarters249/256/252/243; photo517/official483; all50 optical cells actually used. Clean videoFM964/1000 updates due unchanged future-validity gate. Dataset IDs map to official task names by instruction. Offline optical action-1.24%/background-3.18%, video+0.14%; no closed-loop claim.

已复用v8保留协议140case及既有raw40-state数值审计；新metadata核对13份canonical执行清单，保留task/variant/init组合重叠0，未提交保留评测。原协议预先含旧视觉变体fallback；当前官方光学训练意味着不能称未见家族，训练/C0物理起点重合仍未知。入口diagnostics/reserved_reuse/report_corrected.md，仅为后续配置锁定后使用的元数据证据，不是新控制成绩。

Actual2000 CPU audited: all1987 planned unique windows/308trainEP,2000 action updates and1940 valid clean-video FM updates, identical augmented inputs. Background actionFM-6.70% but clean/official-optical+0.54%/+0.49%; memory relative error-13.80% to own moving target. No control benefit demonstrated. Reserved reuse remains metadata-only; original140 case protocol unchanged.

Actual2500 core midpoint: all1987 real windows/308trainEP,2500 action and2429 valid videoFM updates, identical sampled augmentation across modes. Auxiliary moving-clean memory error-16.89%; clean/optical action+0.17%/-0.47%, background-5.89%; no control outcome yet. No new interface, teacher, head, LR or evaluation change.

Actual3500: CPU6895014 passed87s and6895015 coverage11s. 3500 action/3403 valid clean-video FM updates,1987 windows/308trainEP, photo1750/official1750. Moving-clean memory error-21.31% but optical/background action-1.12%/-4.43% and clean+0.37%; no control result. Native interface/teacher scope/head/LR unchanged.

Actual5000 COMPLETE both independent C0 arms: all336 tensors/optimizer finite, exact all-loss/parameter restoration and native repeat. Locked5000 equals recovery latest all seven payload fields (CPU6895200).5000 action/4878 valid videoFM updates,1987 windows/308trainEP. Auxiliary is own-clean actor-memory consistency, not S-VAM/generated-teacher or external semantic distillation. Optical memory-26.11%; optical/background action-3.63%/-4.50%, clean/video essentially equal. Control evaluation80 is now running, no completed success table yet.
