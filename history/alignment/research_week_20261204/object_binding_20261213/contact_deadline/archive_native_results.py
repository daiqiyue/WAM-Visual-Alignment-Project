"""Preserve the finalized native continuation and its personal-scratch action receipts."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from report import archive_files


def run():
    d=ROOT/"contact_deadline"
    final=json.loads((d/"native_panel/verified.json").read_text())
    assert len(final["rows"])==56 and final["training_updates"]==final["protected_cases_read"]==0
    entries=[d/"native_panel"/s for s in ("verified.json","verified.csv","findings.md","continuation_success.pdf",
              "continuation_success.png","execution.json")]
    jobs=("continue_GPU_7733778","continue_GPU_7733952","continue_GPU_7733953","continue_GPU_7733954",
          "continue_GPU_7733955","continue_GPU_7733957","continue_GPU_7734114","continue_GPU_7734115",
          "continue_GPU_7733956","recovery_GPU_7734483","recovery_GPU_7734596","recovery_GPU_7734597")
    for j in jobs:
        for path in (d/j).glob("*"):
            if path.suffix in (".npy",".json") and path.is_file() and path.stat().st_size>0:
                if path.suffix==".npy" and not path.with_suffix(".json").is_file():
                    continue
                entries.append(path)
    entries.extend(d/"native_panel"/f"slot_{n}.json" for n in range(8))
    entries.extend(d/"native_panel"/f"retry_{slot}_{job}.json" for slot,job in ((0,7734114),(1,7734115),(6,7733956)))
    archive_files([str(p.relative_to(ROOT)) for p in entries],
                  "native_continuation_final_evidence.tar.xz","native_continuation_final_shared_receipt.json")


if __name__=="__main__":
    run()
