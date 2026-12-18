# Cached Theia teacher temporal reference

CPU read of all20 fixed posttraining-validation windows,10 episodes,2 views,RGB offsets0/2. No teacher encoder, policy or simulator forward. No new target cache written.

|View|Valid future window/views|Repeat-current teacher future1-cosine|Current+future aggregate1-cosine|Future-current teacher RMS|
|---|---:|---:|---:|---:|
|all_views|40|0.12153751|0.06076871|0.25952971|
|external|20|0.05866837|0.02933414|0.19862962|
|wrist|20|0.18440666|0.09220328|0.32042980|

The repeated representation comes from the real current-frame frozen Theia encoder. This is a diagnostic oracle reference, not an executable matched policy without online teacher cost. Cosine uses the same FP32 channel-wise convention as the auxiliary objective; current identity can show tiny floating-point residuals.
Only teacher-target temporal variation is measured. Predicted current/future/view losses were not separately logged, so this cannot establish learned future-specific quality or identify a control-failure cause. RGBoffset2 is the existing first representative future, not supervision of every future RGB frame.
All rows remain available, including any invalid-future masks. Two windows within an episode and the two camera views are not independent demonstrations. C0 previously sawlibero_all; these episodes are posttraining-disjoint, not a pretraining-heldout guarantee.
