# Deployment profile from completed closed-loop runs

On the 210-start panel with familiar perturbation variants, the appearance router's median first eight-action packet took **279.6 ms**, with a 90th percentile of **285.5 ms**. Relative to the same actor measured separately in the same H100 job, the router added a median **1.9 ms** on the 32 starts routed to native and **2.9 ms** on the 178 starts routed to retrieval. The action arrays, termination, and executed step counts matched the selected actor in the verified pairs. Timing order was fixed by the evaluation runner and can influence the difference. [Policy timing and data digests](deployment_profile.json) · [Verified per-case measurements](fresh_panel_results/paired_cases.csv)

| Policy | First packet median, ms | First packet p90, ms | Median of per-episode packet medians, ms | Official simulator wall time median, s |
|---|---:|---:|---:|---:|
| Native v184 | 257.0 | 264.4 | 254.28 | 24.49 |
| Fixed DINOv2 retrieval | 277.4 | 288.3 | 0.26 | 10.79 |
| Appearance router | 279.6 | 285.5 | 0.26 | 12.35 |

Packet timing synchronizes CUDA around the policy call. The retrieval path encodes both views once, computes a layout and warps a clean demonstration. Most packets during that demonstration are controller corrections, with native inference used for continuation. A native first-packet parity call is also included in the measured retrieval path. For router starts selecting retrieval, the 90th percentile of per-episode packet medians was **250.5 ms**, reflecting variation in how much of each episode was handled by the native continuation. The sub-millisecond median describes the dominant packet type in many episodes. [Timing instrumentation](fresh_panel_run.py) · [Retrieval and continuation](../scene_retrieval_alignment/direct.py)

The 140-start, six-category official subset recorded full simulator wall time, including reset and different episode lengths. Across its 420 trials, 18 exceeded 120 seconds, spanning four allocations. The wall clock has substantial tails. Nine of the 18 occurred in one allocation. The table keeps every trial and reports policy-call timing separately. [Verified timing distributions](deployment_profile.json) · [Official paired cases](expanded_results/paired_cases.csv)

The usual observed peak allocation in the policy's PyTorch process was **6.64 GB** in 617 of 630 runs. The overall observed maximum was **22.33 GB** across 13 runs, 12 native and one fixed retrieval. Those 13 first packets took 2.5 to 16.4 seconds. All three paths ran in processes with both actors available, and PyTorch allocation excludes the renderer, CUDA allocations outside PyTorch, and allocator reservation. These data do not establish a lower GPU memory requirement for the router. [Peak counts and outlier cases](deployment_profile.json)

This analysis reused all recorded runs and added zero new evaluations or model updates. [Reproduction source](deployment_profile.py)
