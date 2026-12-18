"""Compare fully verified native-interface arms at the first action only."""

from argparse import ArgumentParser
from pathlib import Path

from v33.common import sha
from v352_initial_action_visual_sensitivity import readback as tool


BASE = Path(__file__).resolve().parent
ALIGNMENT = BASE.parent
FULL = ALIGNMENT / "v349_fixed_endpoint_progress"
EARLY = ALIGNMENT / "v343_spatial_early_recovery/development/paired.json"
PROJECTED = ALIGNMENT / "v345_action_projection_trial/development/paired.json"


def read_checked(path, checksum_key):
    content = tool.read(path)
    assert all(sha(f) == h for f, h in content[checksum_key].items())
    return content


def run(name):
    if name == "spatial_v3":
        source = FULL / "v3_shards_0123456.json"
        proof = read_checked(source, "source_sha256")
        assert proof["full_fixed_development"] and proof["original_clean_training_only"]
        records = proof["verified_rows"]
        arms = ("v3", "matched_native", "common_10k")
        references = [source]
    else:
        source = EARLY if name == "early_cap" else PROJECTED
        proof = read_checked(source, "sources")
        anchor = FULL / "v2_shards_0123456.json"
        older = read_checked(anchor, "source_sha256")
        assert proof["development_only"] and proof["same_budget"] == 750 and older["full_fixed_development"]
        arms = (("capped_early", "native_early", "common_10k") if name == "early_cap" else
                ("action_projection", "capped_early", "native_early", "common_10k"))
        assert set(proof["rows"]) == set(arms[:-1])
        native = [r for r in older["verified_rows"] if r["arm"] == "common_10k"]
        case_order = [r["case_id"] for r in native]
        assert all([r["case_id"] for r in proof["rows"][arm]] == case_order for arm in arms[:-1])
        records = [r for arm in arms[:-1] for r in proof["rows"][arm]] + native
        references = [source, anchor]
    tool.analyze(records, arms, {str(f): sha(f) for f in references}, BASE / f"{name}.json")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=("spatial_v3", "early_cap", "projection"))
    run(parser.parse_args().branch)
