"""Replay either continuation using the same 5k policy, AdamW state and clean windows."""
import argparse
import csv
import gzip
import io
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from v3.common import ROOT, write
from v3.data import ExpandedWindows
from v3.checkpoint import rng, restore_rng
from . import localization as loc
from .network import WristRuntime
from .update import optimizer, update

CONFIG = ROOT / "protocol"
PLAN = json.loads((CONFIG / "wrist.json").read_text())


def schedule():
    def window(r):
        return dict(split=r["split"], **{k: int(r[k]) for k in ("episode_index", "task_index", "frame")})

    with (CONFIG / "wrist_centers.csv").open() as f:
        train = [dict(window=window(r), centers=json.loads(r["centers"]))
                 for r in csv.DictReader(f) if r["split"] == "train"]
    rows = []
    with (CONFIG / "wrist_schedule.csv").open() as f:
        for r in csv.DictReader(f):
            w = window(r)
            i = int(r["index"])
            label = train[int(r["label_index"])] if r["label_index"] else None
            assert i == 5000 + len(rows) and w["split"] == "train"
            assert bool(label) == ((i + 1) % 4 == 0)
            key = f"episode{w['episode_index']}:frame{w['frame']}"
            rows.append(dict(index=i, window=w, label=label, reference=dict(key=key)))
    assert len(rows) == 5000 and len(train) == 1022
    assert len({r["window"]["episode_index"] for r in train}) == 179
    assert len({r["window"]["episode_index"] for r in rows}) == 308
    return rows, train


def trainable(runtime):
    return {k: v for k, v in runtime.model.named_parameters() if v.requires_grad}


def load_weights(runtime, payload, opt=None):
    params = trainable(runtime)
    assert set(params) == set(payload["parameters"])
    with torch.no_grad():
        for name, p in params.items():
            t = payload["parameters"][name]
            assert p.shape == t.shape and p.dtype == t.dtype and torch.isfinite(t).all(), name
            p.copy_(t)
    if opt is not None:
        assert payload["optimizer_parameter_names"] == [list(params)]
        opt.load_state_dict(payload["optimizer"])
        restore_rng(payload["rng"])


def load_archive(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    x = torch.load(io.BytesIO(gzip.decompress(path.read_bytes())), map_location="cpu", weights_only=False)
    assert x["version"] == "v84_head_fit_v1"
    return x


def fit(rt, rows, projection):
    windows = [r["window"] for r in rows]
    rt.model.eval()
    data = ExpandedWindows("train")
    x, features = loc.extract(rt, data, windows, projection)
    tasks = np.array([w["task_index"] for w in windows])
    episodes = np.array([w["episode_index"] for w in windows])
    return loc.fit_wrist(x, features, tasks, episodes, loc.label_density(rows))


def parent_hash(path):
    from .base import BASE, FILE
    if path == FILE:
        info = json.loads((BASE / "completed.json").read_text())
        assert info["step"] == 5000
        return info["sha256"]
    return PLAN["start_checkpoint_sha256"]


def starting_state(path):
    from .base import SPEC, FILE
    identity = parent_hash(path)
    if path == FILE:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == identity
        data = torch.load(path, map_location="cpu", weights_only=False)
        assert data["version"] == "dml_wrist_base_v1" and data["spec"] == SPEC
    else:
        data = load_archive(path, identity)
    return data, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["native", "candidate"])
    from .base import FILE
    parser.add_argument("base", type=Path, nargs="?", default=FILE,
                        help="Omit to use the local wrist-base run. An explicit archive must match its locked hash.")
    parser.add_argument("--readout", type=Path, help="Optional archived, hash-checked NPZ")
    args = parser.parse_args()
    from wrappers.models import assert_compute_node
    assert_compute_node()
    assert not args.readout or args.arm == "candidate"
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    rows, train = schedule()
    path = args.base.resolve()
    if path == FILE and args.readout:
        parser.error("Fit a new readout for the local base. --readout is only for the archived base.")
    base, parent = starting_state(path)
    assert base["step"] == 5000 and base["exact_training_resume_available"]
    out = ROOT / "outputs/wrist" / args.arm
    record = out.parent / "shared_parent.sha256"
    record.parent.mkdir(parents=True, exist_ok=True)
    if record.exists():
        assert record.read_text().strip() == parent, "The two wrist arms must share the same base"
    else:
        with record.open("x") as f:
            f.write(parent + "\n")
    out.mkdir(parents=True, exist_ok=False)
    rt = WristRuntime(out / "runtime")
    opt = optimizer(rt)
    load_weights(rt, base, opt)
    data = ExpandedWindows("train")
    head = projection = None
    weight = 0.
    if args.arm == "candidate":
        weight = PLAN["weight"]
        gen = torch.Generator().manual_seed(loc.PROJECTION_SEED)
        projection = torch.randn((2048, loc.FEATURE_WIDTH), generator=gen).cuda() / loc.FEATURE_WIDTH**.5
        if args.readout:
            assert hashlib.sha256(args.readout.read_bytes()).hexdigest() == PLAN["readout_sha256"]
            head = loc.fitted_readout(args.readout, {r["window"]["task_index"] for r in train})
        else:
            head = fit(rt, train, projection)
        restore_rng(base["rng"])
    del base
    with (out / "updates.jsonl").open("x", buffering=1) as log:
        for row in rows:
            if not weight:
                row["label"] = None
            result = update(rt, opt, data, row, weight, projection, head, check=row["index"] == 5003)
            log.write(json.dumps(result) + "\n")
            if result["step"] in (7500, 10000):
                params = trainable(rt)
                state = dict(arm=args.arm, step=result["step"], parent=parent,
                             parameters={k: v.detach().cpu() for k, v in params.items()},
                             optimizer_parameter_names=[list(params)], optimizer=opt.state_dict(), rng=rng())
                path = out / f"step_{result['step']}.pt"
                torch.save(state, path.with_suffix(".partial"))
                path.with_suffix(".partial").replace(path)
    assert data.coverage_report()["unique_episodes"] == 308
    write(out / "completed.json", dict(arm=args.arm, step=10000, weight=weight,
                                      coverage=data.coverage_report()))


if __name__ == "__main__":
    main()
