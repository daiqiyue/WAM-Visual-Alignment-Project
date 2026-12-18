# Grip before lift: controlled evidence

## A fixed lift did not recover the grasp

In 13 matched contact events from 8 exposed LIBERO-Plus Long starts, we inserted either eight upward wrist commands or an eight-command wait after the same confirmed contact. The upward packet used one amplitude derived from 304 original clean training demonstrations. The robot wrist rose a median of 5.30 cm. The greatest rise of an intended object during the packet was 0.42 cm. The upward packet and wait had stable bilateral contact at packet end in 0/13 and 6/13, respectively. The corresponding whole-task outcomes were 0/13 and 1/13. These events were selected for recovering contact in an earlier physics diagnostic, and the arms used privileged contact to determine the insertion point. This evidence does not score a deployed policy. [Paired traces and checks](probe_readback.json) · [English height plot](active_lift_paired.pdf)

## Temporal visual features recognized more successful lifts

We registered all 308 original training demonstrations and the 71 clean development validation demonstrations, with disjoint episode IDs. The eligible 1,065 training windows include 30 negatives from 28 demonstrations. The 244 validation windows include 5 negatives from 5 demonstrations in 3 tasks. All five validation negatives occur before the first verified contact. Fitting used 306 training episodes with eligible windows. No LIBERO-Plus image, simulator state, or action was used in fitting. [Label coverage and fixed partition](CPU_7601651/verified.json)

| Readout | Episode-balanced accuracy | Successful lifts recognized | Unsuccessful lifts recognized |
| --- | ---: | ---: | ---: |
| Proprioception and action history | 83.8% | 212/239 | 4/5 |
| Current-image DINOv2 control | 87.4% | 228/239 | 4/5 |
| Current and previous DINOv2 frames | 89.4% | 236/239 | 4/5 |

The temporal arm improves accuracy by 2.0 percentage points over the current-image control. Its ten gains and two losses versus that control include one gain and one loss among the five negatives. In the three tasks with negatives, the task-balanced difference versus the current-image control is −6.36 points, with a descriptive task interval from −43.33 to +21.88 points. The preregistered gate requires at least +3 points and a positive lower limit against both controls. The readout stayed offline. In particular, this validation set provides no test of slip recognition after confirmed contact. [Frozen readout and all 244 predictions](readout_GPU_7601780/verified.json) · [Paired gains and losses](classification_readback.json)

The two verified GPU extractions used 372 and 367 allocated H100 seconds. The original odd array shard used 48 additional seconds before failing Slurm job-identity validation. Its standalone replacement completed the original work. Total GPU allocation for the feature comparison was 787 H100 seconds (0.219 hours). No policy scores were produced by these jobs. [Execution and recovery](readout_jobs.tsv)

## The temporal features did not improve vertical motion estimates

We used the same 244 validation windows for a separate continuous readout. The learned heads estimate the difference between the object's measured rise and the wrist's measured rise. The rigid reference assigns the wrist rise directly to the object. The table reports episode-weighted absolute error and the unweighted error of the five unsuccessful lifts. [Secondary protocol](motion_lock.json) · [Raw vertical estimates](readout_GPU_7601780/motion_verified.json)

| Readout | Overall MAE (cm) | MAE on unsuccessful lifts (cm) |
| --- | ---: | ---: |
| Rigid motion reference | 0.119 | 0.951 |
| Proprioception and action history | 0.144 | 0.520 |
| Current-image DINOv2 control | 0.220 | 0.573 |
| Current and previous DINOv2 frames | 0.230 | 0.579 |

The temporal view increases full-set error by 0.086 cm versus proprioception. The two feature methods give comparable errors on the five unsuccessful lifts, where proprioception also has the lower error. The classifier's gain on ordinary successful lifts did not carry over to either failure detection or estimating object rise. These results leave active regrasp and recovery untested. They do not justify deploying this visual readout or the fixed upward action. The mechanics evidence points back to the ability to establish a load-bearing grasp before a lift.

## The fingers touched in different directions

We compared the first three contact frames for all 13 restored contacts with the corresponding successful first grasps in the selected original clean donors. The 13 comparisons use 8 distinct exposed starts and 6 distinct clean donors. For each frame we measured the greatest angle between the actual contact normals of the two fingers. The median of the event-level measurements was 172.6° for clean and 90.0° for the disturbed replays. Sufficiently opposed normals (over 120°) appeared in at least two of the three frames in 13/13 clean references and 1/13 disturbed events. The disturbed angle was smaller in every one of the eight starts when matched within start. This identifies a difference in the geometry at acquisition. The diagnostic does not estimate contact forces or prove that correcting the approach pose would recover the task. [Protocol](contact_geometry_protocol.md) · [Verified per-contact normals](contact_geometry_CPU_7602217/verified.json) · [Independent paired calculation](contact_geometry_readback.json)

The next intervention should use the clean grasp approach as the reference for which opposing object surfaces the fingers reach, with the current wrist alignment as the matched control. Full task completion and retained contact through the first lift should be measured independently of the geometry used for training.
