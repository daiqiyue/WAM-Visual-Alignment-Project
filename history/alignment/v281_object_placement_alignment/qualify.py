"""Route validated physical object placement through the same native auxiliary contract."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v276_expert_release_waypoint import readout
from v278_registered_placement_readout import readout as registered
from v280_release_action_alignment import qualify as contract


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"


def sample_train(train, coefficient):
    pools = defaultdict(list)
    for row in train:
        pools[row["window"]["task_index"]].append(row)
    for task, candidates in sorted(pools.items()):
        seen = set()
        ordered = sorted(candidates, key=lambda r:digest([281, task, r["window"]]))
        for r in ordered:
            w = r["window"]
            n = w["episode_index"]
            if n in seen:
                continue
            seen.add(n)
            design = readout.parts(r)["proprio"]
            pred = readout.predict(np.r_[design, np.asarray(r["native"]).ravel()][None], coefficient)[0]
            yield dict(window=w, design=design.tolist(), pooled_native=r["native"], predicted=pred.tolist(),
                       true=r["target_m"])
            if len(seen) == 3:
                break


def freeze():
    contract.fixture()
    assert not PLAN.exists()
    dispatch = read(registered.BASE / "dispatch.json")
    assert dispatch["eligible"] and dispatch["labels"] == sha(registered.TARGETS)
    for key in ("gpu", "independent_audit"):
        slurm_done(dispatch[key])
    raw = registered.BASE / f"GPU_{dispatch['gpu']}/completed.json"
    independent = registered.BASE / "verified.json"
    data, result, locked = map(read, (raw, independent, registered.PLAN))
    assert data["plan"] == result["plan"] == locked["identity_sha256"]
    assert result["extraction"] == sha(raw) and result["gate_passed"]["native"]
    assert data["labels"] == sha(registered.TARGETS) and data["optimizer_updates"] == data["new_policy_rollouts"] == 0
    train = [r for r in data["rows"] if r["window"]["split"] == "train"]
    episode = np.asarray([r["window"]["episode_index"] for r in train])
    held = {r["window"]["episode_index"] for r in data["rows"] if r["window"]["split"] == "validation"}
    assert not set(episode) & held and len(train) == result["train_windows"] == 340
    labels = np.asarray([r["target_m"] for r in train])
    assert min(np.linalg.norm(labels, axis=-1)) >= .02
    weights = readout.ridge(readout.features(train, "native"), labels,
                            readout.weight_by_episode(episode), readout.PENALTY)
    samples = list(sample_train(train, weights))
    assert len(samples) == len({r["window"]["episode_index"] for r in samples}) <= 21
    files = (Path(__file__), Path(contract.__file__), Path(readout.__file__), BASE / "GRADIENT_GPU.sbatch",
             BASE / "AUDIT_CPU.sbatch", registered.PLAN, registered.TARGETS, raw, independent)
    p = dict(utc=now(), original_clean_only=True, source_checkpoint=locked["source_checkpoint"],
             checkpoint_plan=locked["checkpoint_plan"], fit="verified held-object displacement to stable placement, clean train-only ridge",
             frozen_readout=[r.tolist() for r in weights], train_count=len(train), probe_count=len(samples),
             samples=samples, original_actor_preserved=True, beta_metres=contract.BETA,
             weighting_rule="min(1, .05 / median norm ratio, .20 / p95 norm ratio)",
             sources={str(f):sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],len(samples),flush=True)


if __name__ == "__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=("freeze", "qualify", "audit"))
    a.add_argument("job", nargs="?")
    p = a.parse_args()
    with patch.multiple(contract, BASE=BASE, PLAN=PLAN):
        {"freeze":freeze,"qualify":contract.qualify,"audit":lambda:contract.audit(p.job)}[p.stage]()
