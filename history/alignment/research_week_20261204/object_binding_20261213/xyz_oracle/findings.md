# Does a late vertical correction improve cup placement?

Jobs 7732653_0 through 7732653_4 completed with exit 0:0. They replayed 20 command sequences across all five eligible exposed cup-on-plate cases, covering three distinct physical starts. The verification reproduced the archived prefix, complete command, step count and terminal results for all three control arms in each case. It also reconstructed the intervention commands from the recorded physical states. Allocation durations sum to 1,689 seconds across five two-CPU jobs. No GPU was allocated.

| Arm | Whole task | Cup predicate at terminal | Cup placed with no fingertip contact at all open commands +17 to +24 |
| --- | ---: | ---: | ---: |
| Original tape | 0/5 | 0/5 | 0/5 |
| Equal 12-command pause | 0/5 | 0/5 | 0/5 |
| Privileged XY | 1/5 | 2/5 | 2/5 |
| Privileged XY with downward command | 1/5 | 2/5 | 2/5 |

Every outcome of interest agrees between the two correction arms on every case. Each of the two successful cup placements also remained placed without finger contact in the entire measured window. The same lighting case, `plus_long_2450_i39`, is the only whole-task gain over the pause. The successful late cup placement in `plus_long_1771_i23` did not complete its full task. All post-opening windows were observable.

| Exposed case | XY-only horizontal error at open | XYZ horizontal error at open | XY-only mug height relative to plate | XYZ mug height relative to plate | Nonzero downward commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| `plus_long_0233_i23` | 11.17 cm | 11.17 cm | 2.52 cm | 2.52 cm | 0 |
| `plus_long_1708_i23` | 6.21 cm | 6.21 cm | 6.69 cm | 6.22 cm | 3 |
| `plus_long_1771_i23` | 2.59 cm | 2.59 cm | 1.04 cm | 1.04 cm | 4 |
| `plus_long_0968_i23` | 3.20 cm | 4.66 cm | 2.11 cm | 2.31 cm | 12 |
| `plus_long_2450_i39` | 2.03 cm | 2.03 cm | 1.21 cm | 1.16 cm | 8 |

The result concerns a single 12-command controller and a fixed 1 cm mug-body-origin target. In the largest-offset case, horizontal movement used all of the available command norm. In the comparison with 12 downward commands, the change in physics increased the measured opening errors. Whole-task gains from vertical correction were zero. The observed outcomes leave the value of actual surface clearance, differently timed correction or a larger control budget unresolved.

The predeclared advancement rule required new whole-task gains across at least two distinct physical starts. This gate failed. The protocol stops before training a visual head for this late vertical correction. The exact geometry used here comes from the physical simulator. These are mechanism results on previously seen selected failures. The experiment adds neither new deployable policy scores nor evaluation cases to the benchmark record.

[Frozen protocol](protocol.md) · [Per-case measurements](per_case.csv) · [Independent arithmetic and archived-control checks](verified.json)
