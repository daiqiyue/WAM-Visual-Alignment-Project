# Completed augmentation-only control vs preserved v7 reference

Both40-case policies have valid outcomes and40/40 exact paired initial states and policy inputs. This is one exposed development seed, not independent final evaluation.

|Model|Clean|Lighting|Background|Sensor|OOD total|
|---|---:|---:|---:|---:|---:|
|Prior v7 no augmentation|10/10|8/10|4/10|3/10|15/30|
|V8 augmentation only|9/10|8/10|5/10|4/10|17/30|

All outcome flips, with both directions retained:

- loss: clean_case009, task9, Clean; KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it
- gain: plus_case005, task1, Sensor Noise; LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket_view_0_0_100_0_0_initstate_0_noise_30
- gain: plus_case007, task2, Background Textures; KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_table_20

OOD increases by2/30 (+6.67 percentage points), while clean loses1/10 (-10 points). The clean-to-OOD gap falls from50 to33.33 points, partly because clean worsens. It does not reach the goal of OOD close to retained clean performance. This is an augmentation-training contrast; no gain is attributable to the additional memory consistency loss, whose matched rollout cohort is still running.

The background gain is task2 stove/moka-pot; the sensor gain is task1 cream-cheese/butter basket; the clean loss is task9 mug/microwave. No contact/attention-based causal explanation is established.

The old v7 checkpoints/videos were reused, not rerun. No new heldout policy trial or training was launched. Frozen native action protocol, reset/counter/cache/RNG checks remain unchanged. C0 saw libero_all; post-training remainsLIBERO10-only.
