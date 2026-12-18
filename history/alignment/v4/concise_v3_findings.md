# Completed v3 findings — frozen historical results, v4 exposed diagnostics

All21 trained models completed5000 updates; all22 model/reference evaluations completed149 episodes each (3278 valid). The 18/22 snapshot is history. No v3 final rerun is needed. Existing policies/checkpoints/CSV/source manifests remain immutable. v3 final remains the historical test of the v3 locked configurations; it is exposed diagnostic data for every subsequent v4 modification.

## Counts, splits and aggregation

Every trained setting has3 actual training seeds. Clean reports50 new initializations/seed;10 exposed init0 pairing references are separate. Plus has89 fixed Long visual variants/seed:29 light,30 background,30 noise. Micro is total successes/89; macro is the equally weighted mean of30 task/category cells, one light cell having2 rather than3 variants. Same task/variant repeated for3 training seeds does not create3 new independent tasks. C0 is one reference run, not3 fabricated seeds; its released weights saw libero_all. New post-training used LIBERO-10 only:308 train/71 episode-level validation,4861 unique training windows/model.

| setting | seed | new clean | old paired clean | Plus micro counts | Plus macro % |
| --- | --- | --- | --- | --- | --- |
| continued_baseline | 0 | 50/50 | 9/10 | 45/89 | 51.11 |
| continued_baseline | 1 | 49/50 | 10/10 | 45/89 | 51.11 |
| continued_baseline | 2 | 48/50 | 10/10 | 43/89 | 48.89 |
| frozen_video_baseline | 0 | 48/50 | 10/10 | 44/89 | 50.00 |
| frozen_video_baseline | 1 | 47/50 | 9/10 | 48/89 | 54.44 |
| frozen_video_baseline | 2 | 47/50 | 10/10 | 47/89 | 53.33 |
| svam_cosmos | 0 | 50/50 | 10/10 | 44/89 | 50.00 |
| svam_cosmos | 1 | 50/50 | 10/10 | 48/89 | 54.44 |
| svam_cosmos | 2 | 49/50 | 10/10 | 45/89 | 51.11 |
| svam_structure_control | 0 | 49/50 | 10/10 | 43/89 | 48.89 |
| svam_structure_control | 1 | 49/50 | 10/10 | 44/89 | 50.00 |
| svam_structure_control | 2 | 50/50 | 8/10 | 45/89 | 51.11 |
| robustwam_cosmos | 0 | 50/50 | 10/10 | 42/89 | 47.78 |
| robustwam_cosmos | 1 | 49/50 | 9/10 | 43/89 | 48.89 |
| robustwam_cosmos | 2 | 48/50 | 9/10 | 46/89 | 52.22 |
| agra_cosmos | 0 | 50/50 | 10/10 | 47/89 | 53.33 |
| agra_cosmos | 1 | 50/50 | 9/10 | 50/89 | 56.67 |
| agra_cosmos | 2 | 50/50 | 10/10 | 47/89 | 53.33 |
| robustwam_query_control | 0 | 48/50 | 10/10 | 45/89 | 51.11 |
| robustwam_query_control | 1 | 49/50 | 9/10 | 45/89 | 51.11 |
| robustwam_query_control | 2 | 50/50 | 10/10 | 47/89 | 53.33 |
| C0_reference | reference once | 48/50 | 10/10 | 44/89 | 50.00 |

## Predeclared matched comparisons and recorded sensitivity checks

| method | control | macro delta pp | conditional95% pp | seed deltas pp | posthoc task p | posthoc Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| svam_cosmos | svam_structure_control | +1.85 | [-1.48,+5.19] | +1.11/+4.44/+0.00 | 0.4375 | 1 |
| svam_cosmos | frozen_video_baseline | -0.74 | [-3.33,+1.48] | +0.00/+0.00/-2.22 | 0.78125 | 1 |
| robustwam_cosmos | robustwam_query_control | -2.22 | [-6.67,+2.59] | -3.33/-2.22/-1.11 | 0.46875 | 1 |
| robustwam_cosmos | continued_baseline | -0.74 | [-4.44,+3.70] | -3.33/-2.22/+3.33 | 0.875 | 1 |
| agra_cosmos | continued_baseline | +4.07 | [+1.11,+7.41] | +2.22/+5.56/+4.44 | 0.0625 | 0.375 |
| agra_cosmos | frozen_video_baseline | +1.85 | [-0.37,+4.07] | +3.33/+2.22/+0.00 | 0.28125 | 1 |

The predeclared intervals resample10 matched task clusters, retaining all seed/variant cases. They condition on the selected seeds/variants and are not multiplicity-adjusted. The task sign-flip and six-comparison Holm checks were added after outcomes and assume null sign exchangeability; they are labelled supplemental, not substituted for the original result. AGRA vs continued has a limited positive signal, not a confirmed broad significant gain. Frozen is an additional declared comparison, not a replacement chosen because of its score. S-VAM and Robust have no clear extra benefit versus their structural controls.

## Representation learning and control are different findings

S-VAM generated-target semantic/geometry validation MSE0.24148/0.43979 beats repeat-current0.34576/0.70103. Current references, future tokens, and fusion affect the learned representation/action; this is existing evidence, not a new wiring result. Prior action ablations zeroed whole branches including current-time outputs, leaving future-only reliance unresolved. Robust auxiliary-head deployed cosine0.69293 is below repeat-current0.90780 and has cross-view cosine0.97477 vs teacher0.31339; raw query information and input/timestep distribution are still separate questions. The prior higher-LR four-sample experiment fit training inputs but harmed heldout/deployed prediction; v4 will not repeat it.

## Costs and deployment scope

| setting | median segment neural seconds /8 actions | Torch peak GiB | online teacher |
| --- | --- | --- | --- |
| continued_baseline | 0.2449 | 20.47 | no teacher at execution |
| frozen_video_baseline | 0.2169 | 20.46 | no teacher at execution |
| svam_cosmos | 0.2896 | 22.98 | online DINOv2 + DA3 current reference |
| svam_structure_control | 0.2960 | 22.98 | online DINOv2 + DA3 current reference |
| robustwam_cosmos | 0.2488 | 20.48 | no teacher at execution |
| agra_cosmos | 0.2440 | 20.48 | no teacher at execution |
| robustwam_query_control | 0.2466 | 20.48 | no teacher at execution |

Neural timing includes current S-VAM teachers but excludes renderer/IPC/initialization; resumed evaluation timing covers its latest executed segment. It is not end-to-end simulator latency. Offline S-VAM generated330 targets (300 train clips/271 train episodes,30 clips/10 validation episodes), retained all near-black failures, and trained3 decoder initializations8000 steps each. These offline costs are additional to action training; target/teacher shards and source identities are in the existing cache manifest. Total v3 allocated GPU hours74.48:pilot/audit/development12.91, newly scheduled formal training17.81, final evaluation43.75, including setup/failures/recovery. Four seed0 pilots were reused and are accounted for in the first bucket, not counted twice.

## Current diagnostic boundaries

Only fixed Long visual variants were tested. No full LIBERO-Plus, new-task, or original-paper full-configuration claim follows. All final failures were520-step limits; semantic failure stages require visual evidence. Agent-assisted reviews remain distinct from human confirmation. V4 uses existing final videos only for exposed case explanation; new model diagnostics use old development/episode-disjoint train-validation inputs, and no new loss is chosen on a fresh test claim.
