"""Publish the checked continuation integration evidence to the existing private team share."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from report import archive_files


def archive():
    root = "contact_deadline"
    files = [
        "continuation_smoke_findings.md","continuation_smoke_verified.json","continuation_smoke.md",
        "continuation_smoke_lock.json","continuation_smoke_retry_lock.json","continue-7733653.log",
        "continue-7733778.log","continue_allocation.psv","anchor_panel_lock.json","anchor_panel_verified.json",
        "anchor_panel.md","clean_handoff_support.json","replanning_protocol.md",
    ]
    files.extend(f"continue_GPU_7733778/{p.name}" for p in sorted((HERE/"continue_GPU_7733778").iterdir()))
    files.extend(p.name for p in sorted(HERE.glob("anchor_panel_7733674_*.json")))
    archive_files(tuple(f"{root}/{p}" for p in files),
                  "native_handoff_smoke_evidence.tar.xz","native_handoff_shared_receipt.json")


if __name__ == "__main__":
    archive()
