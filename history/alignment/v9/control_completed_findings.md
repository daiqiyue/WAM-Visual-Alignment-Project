# v9 augmentation-only control: complete40 development trials

Control40/40 complete; the enclosing80-trial evaluation6865025 remains RUNNING for the memory-consistency model. CPU audit6865571 COMPLETED11seconds/0:0, with no extra GPU model execution.

|Training augmentation|Clean|OOD|Lighting|Background|Sensor|
|---|---:|---:|---:|---:|---:|
|v8_original|9/10|17/30|8/10|5/10|4/10|
|v9_coverage|9/10|15/30|7/10|4/10|4/10|

All success-label flips relative to the same-budget old control:

- loss: plus_case007, benchmark task2, Background Textures, KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_table_20.
- gain: plus_case013, benchmark task4, Background Textures, LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate_table_27.
- loss: plus_case015, benchmark task5, Light Conditions, STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy_light_39.
- loss: plus_case025, benchmark task8, Background Textures, KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_table_2.

One gain and three losses, net-2/30 OOD successes; clean outcomes unchanged. Added corruption coverage did not improve this fixed single-seed development control. This does not prove augmentation is universally ineffective; tasks/severities and seed coverage are limited. It does not measure the additional consistency loss, whose full outcomes are still pending.

All40 source contracts, finite executed actions, counter/cache resets, chunk RNG rules, and40 old/new initial-state/input pairs passed the reused CPU analyzer. Only initial conditions and RNG rules are paired; later trajectories can differ. All16 failures are genuine520-step limits; no infrastructure error or policy-failure rerun.

Scope:10 clean +30 exposed LIBERO-Plus development cases, training seed0,2000 updates; not the full benchmark or an unseen final test. PublishedC0 sawlibero_all; posttraining onlyLIBERO-10. Do not pool the40 old reference trajectories with the40 new ones as independent new trials.

The actual complete80-result figure gate correctly rejected partial data; no final success figure was generated. Unknown consistency entries remain empty, not zero. The original case list/checkpoints/source contract remain locked.

Independent saved partial snapshot:evaluation/evidence/control40_snapshot/. Validated raw cases:evaluation/closedloop_by_case.csv. Completed control proof:evaluation/evidence/control40_completion.json. Newer final analysis may replace the live derived CSVs; this snapshot stays unchanged.

Next action:finish the consistency arm in the existing allocation and evaluate its paired gains/losses before selecting any new alignment experiment. No additional training or new heldout evaluation is launched from these partial results.
