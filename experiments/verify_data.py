"""Check every training asset and exercise the policy reset without loading a model."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from v3.common import ROOT, BASE, write
from v3.evaluate import Policy


def main():
    repo = json.loads((ROOT / "dataset_split_v3.json").read_text())["repo_id"]
    manifest = (ROOT / "protocol/episodes.sha256").read_text().splitlines()
    assert len(set(manifest)) == len(manifest) == 1137
    for line in manifest:
        expected, relative = line.split("  ", 1)
        path = ROOT / "phase1/assets" / repo / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative
    write(BASE / "evidence/data_download.json", {"verified": len(manifest)})
    from wrist.base import check_order
    assert len(check_order()) == 5000
    print("Wrist base order matches all 5,000 historical samples.")
    from wrist.train import schedule
    from wrist.localization import tests
    steps, examples = schedule()
    assert sum(r["label"] is not None for r in steps) == 1250
    print(f"Wrist schedule checked against {len(examples)} training labels.")
    assert tests()
    print("Passed: direct gradient on current wrist patches only.")
    dummy = SimpleNamespace(mode="CPU", reference_cache={"old": 1})
    policy = Policy(dummy)
    policy.calls = 5
    reset = policy.reset()
    assert not dummy.reference_cache and policy.calls == 0 and reset["RNG_seed"] == 7
    history = json.loads((ROOT / "protocol/historical_reset_checks.json").read_text())
    assert history["passed"]
    write(BASE / "evidence/evaluation_reset_tests.json",
          dict(passed=True, fresh_cpu_reset=reset, historical_rollouts=history))
    print("Verified 1,137 clean data files and the CPU counter/cache reset.")


if __name__ == "__main__":
    main()
