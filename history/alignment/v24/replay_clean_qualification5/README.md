# Native sensor-time canonical rendering qualification

This independent version fixes the diagnostic probe timing; no policy, training, checkpoint or historical evaluation is changed. Task0/plus_case001 and captures0/64/128 remain fixed. The completed attempt2 control pass is reused read-only (all304 recorded commands,305 states). Only one new probe replay is run.

Attempt2 correctly replayed the original outcome at step304 and passed all78 physical model checks, but forced observations recomputed at end-of-step did not match cached source proprio. Native robosuite samples observables during its substeps. Cached observations must not be replaced by recomputed end-of-step values.

The new probe wraps only the five native RGB/proprio sensor callbacks. Each returns its exact original value. At requested sampling instants, the complete current MjData is copied into the canonical renderer, whose native counterpart sensor is evaluated; the source is never forwarded or stepped by the probe. RNG and all checked source cached fields must remain identical. Stored source sensor values must equal the actual returned observation. Canonical proprio must match exactly, initial canonical RGB must match the historical real clean trial, and all305 probe replay states must equal the reused control.

A real CPU MuJoCo fixture has passed: original return identity, source data, RNG, inactive behavior and restored hooks; it also demonstrates the difference between stored sample-time values and later state. The prior contact-copy fixture is reused with byte-identical helper and test source. Actual robot/render qualification still requires the allocated GPU and subsequent CPU admission.

No policy inference, optimization, future input or new independent policy rollout is involved. Replayed success is not a new performance score. This one-case infrastructure result does not qualify all tasks or prove the original full trajectory bit-identical, because historical beyond-initial states were not stored. No exposed development trajectory enters training.

Code remains in personal scratch; assets, arrays, logs, fixtures and snapshots are in shared course storage. Entries: evidence/plan.json, CPU_sensor_fixture.json, submission.json; outputs/probe/result.json; evidence/completed.json. Prior attempts and real failures are preserved.

Version4 preserves sensor modality metadata with functools.wraps. Version3 failed in the new diagnostic callback during settling, before recorded commands; failure and allocated time are preserved. The fixture now checks metadata too. Scientific criteria remain identical.

Version5 explicitly activates the canonical GL context for canonical camera sampling and restores the source context afterward, including at installation. The pinned MjSim.render does not switch contexts automatically. The new CPU fixture checks switch ordering; actual original/canonical input hashes are saved before assertions. Version4 failed the original input guard, with exact flat physics; old evaluations ran one environment per renderer process and are not reclassified.
