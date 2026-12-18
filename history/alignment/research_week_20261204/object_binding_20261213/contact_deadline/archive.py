"""Archive verified evidence in the private course share under the team cap."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))

from report import archive_files


def archive():
    data = json.loads((HERE/"verified.json").read_bytes())
    assert data["verified_all"] and data["verified_cases"] == data["locked_cases"] == 64
    files = (
        "lock.json", "protocol.md", "verified.json", "per_case.csv", "stages.json",
        "allocation.psv", "findings.md", "deadline_results.pdf", "clean_support.md",
        "clean_support.json", "clean_motion.json", "deadline_label_support.json",
        "short_budget_support.json",
    )
    sources = tuple(s["archive"] for s in data["segments"])
    logs = tuple(p.name for p in HERE.glob("replay-773297[68]_*.log"))
    named = tuple(f"contact_deadline/{name}" for name in (*files,*sources,*logs))
    archive_files(named,"cup_contact_deadline_evidence.tar.xz","deadline_shared_receipt.json")


if __name__ == "__main__":
    archive()
