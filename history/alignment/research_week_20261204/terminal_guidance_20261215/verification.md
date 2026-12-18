# How to check the terminal guidance experiment

[Findings in Chinese](findings.md) · [Paper draft](object_supervision.pdf) · [Paired trajectory viewer](cases.html) · [Numerical evidence](evidence.zip) · [Archive receipt](receipt.json)

## Offline reproduction

Check the SHA-256 of the archive against the receipt. Extract to an empty directory and use Python 3.10+ with NumPy, with assertions enabled. The scripts read relative to their own directory.

```bash
sha256sum -c SHA256SUMS
python -B verify.py
```

The archive carries all new scored action streams, their simulator receipts, earlier step-three streams and native reference arrays. The verifier checks the manifest, binary record checksums, step-four arithmetic with the saved precision, command and gripper decoding, reset counters, first active history, timing pairs, simulated wrist data, predicate strings, task omissions, site distances and decomposition. It recomputes numerical tables. It does not recreate the policy or run a simulator. Regenerating those requires the private project, task assets and models. Earlier results on pages 1–12 have their own [video](../contact_flow_20261215/verification.md) and [phase](../phase_policy_20261215/GUIDE.md) reproduction instructions in the project. None of these files has been published.

## What was fixed

- [Protocol](protocol.md) and [hashed inputs](frozen.json) were saved before inference. The previous study fixed the controller, gain, target readouts and 72 cases. The current intervention changes when the velocity correction is applied. [Guide](grasp_field.py), [sampler](guide_sampler.py), [actual runner](actor_flow.py), [record reconstruction](rebuild.py), [independent physical replay](physics.py).
- [New outcomes](all_pairs.csv), [all trials with native references](all_trials.csv), [all guided-policy blocks](all_blocks.csv), [complete pair table](paired.csv), [counts](counts.csv), [directional contrasts](effects.csv), [swaps](discordant.csv), [timing changes](timing.csv), [leave one task out](deletions.csv). For changes of contrasts, values in the count columns can be −2 to +2, not just binary swaps. Extra is the paired edited contrast minus its clean counterpart. Tasks use the six original training IDs. For the actual instruction see the nested first.instruction field in [reference metadata](reference.json). Do not infer task IDs or object order from case numbers.
- [First active common states](anchors.csv), [transmission estimates](transmission.csv), [block summaries](process.csv), [events](event_details.csv), [event summaries](events_summary.csv). The primary estimates use all cases. Three never-triggered edited cases retain zero motion contrasts. For first closure we report a zero-based index and mark absence with −1. Touch and lift are short-window proxies. They do not determine the simulator outcome.
- [Offline geometry plan](location_plan.md), [role binding](roles.json), [site predictions](sites.csv), [endpoint distances](endpoints.csv), [distance summaries](distances.csv), [squared distance identity](decomposition.csv). These analyses were added during collection. The final squared-error decomposition is exploratory. The exact mapping uses the order of goal subjects for the simulator trace and the order of training labels for the regressor. It checks the object names in the task definitions. The selected site uses the same slot at the first matched trigger for all arms. Distances use two horizontal coordinates. Initial object positions enter only the offline calculation. Site errors are measured against an imperfect proxy using the training mean grasp offset. They are not grasp labels. Seeds of the stratified bootstrap are 15122407 for success, 15122409 for transmission and 15122410 for site distances. Intervals condition on these tasks, training set and policy.

## Preservation and limitations

The [pilot log](log-7767775.txt) records an ambiguous NumPy truth value when comparing an old deserialized packet to a packet in memory. All four trajectories were saved before the exception. No actions were rerun. [Independent pilot check](pilot_gate.py) and [receipt](pilot_gate.json) verify parity from the binary records. The restore fingerprint check ran before the pilot. Its post-execution fingerprint and peak allocation were unavailable. Each of the other 71 groups checked the model after all four trajectories. [Minimal reproducer](test_pilot.py) catches the exception, accepts equivalent JSON and rejects a change to any of the six compared fields. [Future runner](actor_next.py) normalizes the pilot representation after saving. It was not used for these scored trials.

[Slurm ledger](jobs.psv) and [resource summary](compute.json) include the failed pilot allocation in the total, once. The command-level timing includes verification forwards. Simulator replay, analysis and rendering used CPU jobs. The accounting cut precedes the final packaging and project registration. Previously trained checkpoints, native archive, old step-three trajectories and the separate V-JEPA 2 training comparison are outside this round's compute. No new policy updates or evaluations of reserved cases.

## Quota recovery and additional tables

The scratch file limit interrupted the first physical replay after 61 complete groups. For these groups, the lossless ZIP `replay_store.zip` on the project filesystem holds the original CSV and NPZ files. Each was checked against its receipt before and after packaging. The numerical evidence archive expands these files at top level and includes the original unused package script. Run `python -B verify_all.py` inside the expanded numerical archive for the complete check including the [case pairs](paired_events.csv) and [failure summary](failure_summary.csv).

GPU jobs 7767877 and 7767880 failed to write completion receipts for groups 69 and 70 after all eight action streams were saved and the post-case fingerprint assertion had run. [Recovery](recovery.py) verifies every packet in those streams, the case assignment and the logs before recreating the two receipts. It reads the older 61 groups by checksum and replays the remaining 11 groups. All recorded actions under the original plan are retained. Peak memory is only available for the 69 other groups. No rolled-out case was replaced. [Recovery evidence](recovery.json) and [job ledger](jobs.psv) preserve the failures. Canceled analysis dependencies received no allocation.

In the event tables H is archived B at step three. The two digits in touch_lift describe the two short-window proxies in order. The first two task predicates record each placement. In one task, a third predicate records stove activation. The event counts are descriptive. A missing intervention never removes the case from task statistics. The updated manuscript uses paper_main.py and the verified archive uses seal.py.

## Final artifact versions

Use `python -B verify_evidence.py` in the extracted archive. It adds the [first-block bound](gate_cases.csv), [conditioning rule](contraction.py), [later requests](shadow_summary.csv) and a check against the independent tally to all earlier numerical checks. These supplementary analyses were added after inspecting the outcomes. The project stores the last 11 groups in `replay_completion.zip`. The evidence archive expands both batches. Verification of the expanded archive does not require either separate ZIP.

For inspection use [article.py](article.py), [figure_final.py](figure_final.py), [results_figure.png](results_figure.png), [findings.md](findings.md), [archive.py](archive.py) and [register_results.py](register_results.py). The original recovery runner successfully completed physics. Its table stage imported an older file of the same name. [The corrected table entry point](resume_tables.py) selects this experiment's analysis. Two figure jobs initially omitted CSV extensions. An intermediate graphic used the wrong nested viewport. The delivered figure fixes its scales and was checked visually. The superseded graphic is excluded from the downloadable verification archive. All job logs remain available.

