"""Archive verified late-placement evidence without replacing the earlier receipt."""

from pathlib import Path

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE = Path(__file__).resolve().parent


def main():
    packet = HERE / "packet_CPU_7574519"
    labels = HERE / "late_labels_7574534"
    readout = HERE / "readout_7574477"
    packet_check = read(packet / "verified.json")
    label_check = read(labels / "verified.json")
    assert packet_check["episodes"] == 70 and label_check["training_ids"] == 308
    assert sha(packet / "cases.csv") == packet_check["cases"]
    files = {
        str(path): sha(path)
        for path in (
            packet / "cases.csv",
            packet / "verified.json",
            labels / "verified.json",
            labels / "support_comparison.json",
            readout / "verified.json",
            readout / "predictions.json",
        )
    }
    sources = label_check["assets"]
    assert len(sources) == 10
    for path, digest in sources.items():
        assert Path(path).is_relative_to(labels) and sha(Path(path)) == digest
    files.update(sources)
    publish(HERE.parent, files, "carry_and_placement_dec05", "placement_followup_shared_receipt.json")


if __name__ == "__main__":
    main()
