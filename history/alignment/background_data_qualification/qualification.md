# LIBERO-10 raw state/action qualification

Actual CPU audit: completed_all10_data_qualification. No new training or policy rollout.

- Episodes: 379; original split 308 train / 71 validation.
- Raw state frames: 101732; converted action frames: 101469.
- HTTP bytes actually read: 151,156,488 (144.15 MiB). Original image datasets were not read.
- All converted actions were rechecked against uniquely identified raw subsequences after the existing gripper conversion.
- The fixed timing test passed for every episode: raw observation joints[t] equal world-state joints[t+1]. The offset was not fitted per episode.
- Unknown raw demonstrations were excluded; no validation episode was moved into training.

| Raw task ID | Task | Training episodes | Validation episodes | Fixed timing |
|---|---|---:|---:|---|
| 0 | turn on the stove and put the moka pot on it | 33 | 8 | passed |
| 1 | put the black bowl in the bottom drawer of the cabinet and close it | 28 | 7 | passed |
| 2 | put the yellow and white mug in the microwave and close it | 28 | 6 | passed |
| 3 | put both moka pots on the stove | 24 | 5 | passed |
| 4 | put both the alphabet soup and the cream cheese box in the basket | 35 | 8 | passed |
| 5 | put both the alphabet soup and the tomato sauce in the basket | 27 | 6 | passed |
| 6 | put both the cream cheese box and the butter in the basket | 40 | 9 | passed |
| 7 | put the white mug on the left plate and put the yellow and white mug on the right plate | 31 | 7 | passed |
| 8 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 29 | 7 | passed |
| 9 | pick up the book and place it in the back compartment of the caddy | 33 | 8 | passed |

The action identity does **not** establish that existing LeRobot RGB or proprio equals a raw-state rerender. That earlier join remains unverified. The new route renders both conditions anew at one physical state, creating a separate data domain. Any later learning experiment must use a matched data-regime control.

Native10 GPU6887675 and complete-environment observation GPU6887708 are submitted diagnostics, not completed training. They use fixed first-training-episode poses and procedural textures only; no LIBERO-Plus assets, formal results or reserved cases enter the data generation.

Training admission remains false until these checks and the action/proprio/window contract have passed. All code/logs remain personal; cached arrays, XML and RGB assets reside in the authorized team storage.

Evidence: evidence/summary.json; evidence/plan.json; evidence/jobs.json.
