# Baseline action-head training adequacy

This is a separate bounded continuation, not a rerun of v3 or the 500-step comparison.

```json
{
  "training_accounting": {
    "job_id": "6843048",
    "state": "COMPLETED",
    "GPU_seconds": 6778,
    "exit_code": "0:0",
    "raw": "6843048|COMPLETED|6778|0:0"
  },
  "training_status": {
    "status": "completed",
    "mode": "multilayer_baseline",
    "seed": 0,
    "updates_completed": 5000,
    "planned_updates": 5000,
    "small_fit": false,
    "job_id": "6843048",
    "no_new_final_evaluation": true,
    "GPU": "NVIDIA H100 80GB HBM3",
    "checkpoint_bytes": 2049511589,
    "resume_test": {
      "passed": true,
      "parameter_max_abs_difference": 0.0,
      "loss_abs_difference": 0
    },
    "inference_test": {
      "shape": [
        8,
        7
      ],
      "exact_repeat": true,
      "routing": [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7
      ]
    },
    "elapsed_seconds": 6701.667968211987
  },
  "decision": "No teacher/S-VAM expansion is automatic; assess the fixed baseline adequacy evidence first.",
  "control_status": {
    "status": "completed",
    "contract": {
      "plan": "00a57c9b79e68511c597d73c9cc590109f7882f5d7e165fd3684db599deafb80",
      "model": {
        "mode": "multilayer_baseline",
        "training_seed": 0,
        "step": 5000,
        "checkpoint": "/path/to/Conv_AI/alignment/v6/outputs/adequacy5000_attempt0/multilayer_baseline/seed0/step_05000_locked.pt",
        "shared_checkpoint": "/path/to/shared/checkpoints/cosmos_visual_alignment/alignment/v6/outputs/adequacy5000_attempt0/multilayer_baseline/seed0/step_05000_locked.pt",
        "sha256": "cac38f9c60a6f7a0831c1d8397eb16022d570233f48b91c813393934078dbc19"
      },
      "sources": {
        "alignment/v6/runtime.py": "b83ef184f2b1ae2a629d4d205bb9c19b6f828fd65900e6fbdcd412c41c724918",
        "alignment/v6/readout.py": "135b4bbcb6c7237108f46983100cfa017b4e862fb55360f40092fd9bc8463645",
        "alignment/v6/checkpoint.py": "6285c3a9bcc558e8e5cd0c1f6b72b0182dbd119e33eaa338240029e5f3df122e",
        "alignment/v6/teachers.py": "2bde69f53e212a7aab17b690382fafbd42eaf7dfdd1a7a508e8e49028f6e05d0",
        "alignment/v6/storage.py": "4263cff3af6f574701477ea7e15c6fa21fde9ab4c1dca46d9ce0644bc9ba9c46",
        "alignment/v3/evaluate.py": "b2227f073b10b6b59bac77e36504c743c08acc4121b81953cfeb28cc6e53d3ef",
        "alignment/v3/formal_render.py": "77b5def725b0d4532a481c49e5310f3b20ac32ac96d7a461450ce06e97103b1a",
        "phase1/scripts/run_diagnostic.py": "c24dad09bd14268a12974cbde14b789536a9fae97d6fceda1d5d6b01256a33eb",
        "alignment/scripts/evaluate_plus.py": "d01f9e6437ac58549809f9ceaa1af450708bf525720888ac98cf21826d350086",
        "alignment/scripts/isolated_render.py": "72855cfd84c7fae435ffb536fe1738146603d28a8a5a159303b08e7f392ecd10",
        "alignment/scripts/bind_egl_cuda.py": "45d53ac62bd99887447cb3a8abea9be633d6510c22a198b5996ed3659d5f804e",
        "alignment/v6/evaluate_adequacy.py": "068ba4fd2f93bf73d9e3b60d77df65206dd55f38b620ec86e17e1148279e5af0"
      }
    },
    "mode": "multilayer_baseline",
    "training_seed": 0,
    "checkpoint_step": 5000,
    "role": "new exposed-development pilot evaluation; not v3 final or full LIBERO-Plus",
    "planned_trials": 4,
    "completed_trials": 4,
    "job_id": "6845044",
    "results": [
      {
        "case_id": "task00_clean",
        "metadata": "/path/to/Conv_AI/alignment/v6/outputs/adequacy5000_control_attempt0/multilayer_baseline/seed0/clean/task00_clean/metadata.json",
        "success": false,
        "steps": 520
      },
      {
        "case_id": "task01_clean",
        "metadata": "/path/to/Conv_AI/alignment/v6/outputs/adequacy5000_control_attempt0/multilayer_baseline/seed0/clean/task01_clean/metadata.json",
        "success": false,
        "steps": 520
      },
      {
        "case_id": "task02_clean",
        "metadata": "/path/to/Conv_AI/alignment/v6/outputs/adequacy5000_control_attempt0/multilayer_baseline/seed0/clean/task02_clean/metadata.json",
        "success": false,
        "steps": 520
      },
      {
        "case_id": "task03_clean",
        "metadata": "/path/to/Conv_AI/alignment/v6/outputs/adequacy5000_control_attempt0/multilayer_baseline/seed0/clean/task03_clean/metadata.json",
        "success": false,
        "steps": 520
      }
    ],
    "GPU": "NVIDIA H100 80GB HBM3",
    "segment_seconds": 322.08170038001845,
    "parent_policy_peak_allocated_bytes": 22296336896,
    "neural_chunk_latency_seconds": {
      "median": 0.2575368865218479,
      "count": 260,
      "scope": "resident policy, excludes renderer/IPC/model loading; includes first prompt encode"
    }
  },
  "updated_UTC": "2026-11-06T16:35:09.301169+00:00",
  "control_accounting": {
    "job_id": "6845044",
    "state": "COMPLETED",
    "GPU_seconds": 617,
    "exit_code": "0:0",
    "raw": "6845044|COMPLETED|617|0:0"
  },
  "control_results": [
    {
      "case_id": "task00_clean",
      "status": "completed",
      "success": false
    },
    {
      "case_id": "task01_clean",
      "status": "completed",
      "success": false
    },
    {
      "case_id": "task02_clean",
      "status": "completed",
      "success": false
    },
    {
      "case_id": "task03_clean",
      "status": "completed",
      "success": false
    }
  ],
  "control_completed": true,
  "control_successes": 0
}
```
