"""Preserve read-only clean phase audit evidence and paired instruction results."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from report import archive_files


def run():
    p="contact_deadline/"
    sources=[
        "clean_phase_recovered.json","clean_phase_panel_verified.json","clean_phase_panel_findings.md",
        "phase_intervals_7734195_0.json","phase_intervals_7734195_1.json",
        *(f"phase_panel_7734165_{task}.json" for task in range(2,10)),
        "clean_phase_supervision.jsonl.gz","clean_phase_supervision_receipt.json",
        "clean_censoring_probe_verified.json","clean_survival_probe_verified.json",
        "clean_phase_validation_verified.json",
        *(f"phase_validation_7734439_{task}.json" for task in range(10)),
        "clean_censoring_findings.md","clean_phase_censoring.pdf","remaining_goal_retry_lock.json",
        "remaining_goal_verified.json","remaining-7733991.log","remaining-7734407.log",
        "remaining_GPU_7734407/verified.json",
        *[f"remaining_GPU_7734407/plus_long_{case}.{ext}"
          for case in ("0209_i29","0215_i39") for ext in ("json","npy")],
    ]
    archive_files([p+x for x in sources],"clean_phase_evidence.tar.xz","clean_phase_shared_receipt.json")


if __name__=="__main__":
    run()
