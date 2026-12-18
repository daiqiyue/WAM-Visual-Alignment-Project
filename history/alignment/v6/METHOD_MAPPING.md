# v6 method mapping

| Mechanism | Actual implementation | Status / limit |
|---|---|---|
| Multi-depth readout | `readout.py`: route each even native action block to one Cosmos layer | CPU/native-head parity and all7 GPU four-step inference tests passed; self blocks untouched |
| Fresh action head | `runtime.py`: new native constructor, all head parameters trainable, digest | All167,287,560 head/bridge parameters trainable; actual7-arm GPU updates completed |
| Shared initialization | Same seed6000 and fresh head/bridge for all arms | All7 initial head/bridge SHA256 match in smoke_complete.json |
| Direct H8 read | Cross-attention read index2 consumes post-block8 | Nonzero action and weighted alignment H8 gradients measured in actual GPU updates |
| AGRA target | Actual high-noise action-pass H8, two latent groups / two cameras | RGB offsets0/2; unchanged short clip adaptation |
| Theia teacher | Pinned CDiV encoder patches, no translators, no CLS | Strict198-key loading and64 real GPU updates passed |
| Teacher isolation | `targets(window,data)` only enters cosine loss | `action_conditioning_pass` accepts CurrentObservation only |
| Video update | Native action/video FM + rank8 video Q/V LoRA | Matched joint baseline; not frozen-projector-only |
| S-VAM compatibility | Frozen selected H17 decoders; shared fusion applied to eight video depths | New fusion/head trained from scratch; no real-future targets |
| S-VAM control | Same random decoders, fusion/head initialization and freeze scope | Independent C0 start |
| Restore | Trainable parameters, optimizer, RNG and source identity | All7 smoke arms have0 next-update parameter/loss difference |
| Evaluation | Fixed20-window validation plus locked4/10-task development control subset | All24 new rollout traces valid; clean0/4 and Plus0/4 for each500-step arm; no new formal claim |
| Data coverage | Task-balanced episode cycle and early/mid/late stage rotation | Every500-step pilot covered all308 eligible train episodes and500 distinct windows; independent validation retained |
| Baseline adequacy | Own full-data500 baseline continues to5000 with identical core code/optimizer/data protocol | Separate bounded stage submitted; not a matched5000-step teacher comparison; no automatic teacher/S-VAM expansion |

Differences from original AGRA include native DiT-B width/alternating block order,
shared 256-wide bridge, two latent groups and LoRA video optimization. Matching
depth indices does not make this the original complete training recipe. Current
Theia use is a new teacher ablation, not an established robustness improvement.

Real correctness evidence: `evidence/cpu_tests.json`, `native_head_cpu_test.json`,
`theia_cpu_loading.json`, `smoke_complete.json`, and per-arm`updates.jsonl` /
`status.json`. All new checkpoint files are physically in team shared storage.
The64-step smoke establishes executable updates, gradients, sampling and exact
restoration. It is not sufficient evidence of head convergence or control efficacy;
the512-step fixed-window capacity diagnostic and500-step expanded-data pilot remain separate.
The locked pilot control floor motivates a baseline-only training-adequacy check;
it does not establish that Theia, multi-depth input or alignment is ineffective.

2026-11-06 interim check: baseline continuation is still running, about3100/5000
updates. Validation actionFM at1000/2000/2500 is0.403170/0.250083/0.295299 on the
unchanged20 windows. This is fluctuating validation progress, not demonstrated
convergence. The5000-step clean control has not run. Theia and S-VAM expansion
remains on hold pending that fixed check; `adequacy_latest.md` records the snapshot.
