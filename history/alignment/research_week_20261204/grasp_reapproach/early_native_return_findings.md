# Returning control before the missed grasp

All 16 locked development episodes executed from the same verified states as the original and late-return reference episodes. Independent CPU job 7612827 verified state, actions, case identity and scoring receipts. The five successful H100 allocations used 1,194 seconds in total.

| Existing development subset | Original | Return at empty alarm | Return before closure |
| --- | ---: | ---: | ---: |
| Background textures | 0/3 | 0/3 | 1/3 |
| Camera viewpoints | 2/6 | 2/6 | 4/6 |
| Robot initial states | 0/2 | 0/2 | 1/2 |
| Sensor noise | 1/3 | 1/3 | 2/3 |
| Object layout | 0/2 | 0/2 | 0/2 |
| Total | 3/16 | 3/16 | 8/16 |

The early switch gained five successes and lost none. It passed the precommitted action opportunity gate of three net gains and at most one loss. Rescues were `plus_long_0076_i47`, `plus_long_0389_i20`, `plus_long_0774_i05`, `plus_long_0991_i33`, and `plus_long_1608_i05`. Action prefixes, switch times and simulator outcomes were checked for all 16. Selection used contact evidence and the schedule of the missed closure in the archived episode, so performance of a causal switch policy remains undetermined. The independently tested guarded policy remains 19/20 clean and 113/139 seven-category OOD. [Paired outcome receipts](early_native_return/verified.json) · [Figure](early_native_return/early_return_timing.pdf) · [Job chain](early_native_return_jobs.tsv)

### Physical mechanism across all five rescues

Exact CPU playback verified all 48 tapes. The first command difference matched the scheduled switch in every early and late intervention. In three of the five rescued episodes, the original and late arms never had sustained bilateral contact with the intended object. Early return established sustained contact and achieved its placement. In the other two, the reference arms had briefly established sustained contact before the empty alarm and never placed the target. Early return grasped four and two commands sooner, respectively, and completed both placements. In the background bowl case, the early actor first grasped at step 94, placed the bowl at 174 and completed the task at step 436. [All 48 physical replays](early_native_return/physics_verified.json) · [Exact bowl case](early_native_return/physics_0_CPU_7612943/verified.json)

All 32 action and physical-state arrays have checksum-matched copies on the course share. Measured total usage was 399.380 GB, including all prior shared files. [Archive receipt](early_native_return/shared_receipt.json)

### Candidate supervision from original clean data

The original event inventory provides 523 labeled frames at a lead of 16 commands before verified target contact in 308 training episodes. These include 215 later-target events. The disjoint clean split has 116 corresponding labels across 70 episodes, including 46 later-target events. These data cover the same 16 task-and-target pairs in training and validation. A lead from true contact in original clean trajectories is a supervised training reference. It differs from the diagnostic takeover time derived from the failed closure. To test a causal policy, the deployment deadline must come from the currently selected clean donor, and the live decision must use only already observed images and proprioception. [Original event inventory](../../v318_original_grasp_events/verified.json) · [Checked clean episode-and-frame index](early_native_return/clean_grasp_support.json)
