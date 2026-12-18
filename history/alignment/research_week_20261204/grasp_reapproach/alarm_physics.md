# Contact and task progress at the frozen aperture alarms

The corrected old-development replays found 59 persistent empty-carry alarms and 11 persistent aperture drops. A case can end successfully after a genuine empty grasp, and a case can fail while holding the object at the alarm. Compare the alarms against paired physical readback before proposing a new policy.

Replay exact stored actions from the same verified simulator state through the original terminal step. Include every eligible carry case and all hold alarms. At each scheduled carry tick, record whether the expected object has had two-finger contact over the previous eight commands, whether another task object has sustained two-finger contact, and whether the intended object's goal is already satisfied. Use all qualifying alarm and non-alarm ticks. For a drop, require a three-command two-finger contact run after closure, absence of recent contact at the alarm, and a still-pending goal. Also report unaided subsequent acquisition in the same closure. Two-finger contact is a simulator diagnostic proxy and can miss a real grasp.

Use only the old exposed panel. Physical records are solely for diagnosis. The clean training corpus, thresholds, deployed action code and untouched evaluation evidence remain fixed. No controllers run in this experiment.
