"""Intervene on actual wrist action memory at verified, matched physical states."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v33.evaluate import array_hash
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v249_background_target_localization import diagnose as grid
from v250_background_pregrasp_replay import registered_score as registration, render_and_score as replay
from v251_pregrasp_action_causality import diagnose as causal
from v261_gallery_same_state import diagnose as parent


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
RESULT = BASE / "verified.json"
WRIST = np.arange(784).reshape(2, 14, 2, 14)[0, :, 1, :].ravel()
ARMS = ("ood", "foreground", "equal_context", "remaining_wrist", "entire_wrist")
SIDES = np.stack(np.unravel_index(np.arange(196), (14, 14)), axis=-1)


def regions(coverage):
    assert coverage.shape == (196,) and np.isfinite(coverage).all() and ((coverage >= 0) & (coverage <= 1)).all()
    visible = np.flatnonzero(coverage > 0)
    if not len(visible):
        return None
    foreground = visible[np.argsort(-coverage[visible], kind="stable")[:4]]
    other = np.flatnonzero(coverage == 0)
    assert len(other) >= len(foreground)
    sq_dist = np.square(SIDES[other] - SIDES[foreground].mean(0)).sum(1)
    match = other[np.argsort(sq_dist, kind="stable")[:len(foreground)]]
    complement = np.setdiff1d(np.arange(196), foreground)
    return dict(ood=WRIST[:0], foreground=WRIST[foreground], equal_context=WRIST[match],
                remaining_wrist=WRIST[complement], entire_wrist=WRIST)


def observed_regions(mask):
    # coverage_grid returns fixed-point uint16, including 65535 for full cells.
    coverage = grid.coverage_grid(mask).ravel()
    assert coverage.dtype == np.uint16
    return regions(coverage.astype(np.float64) / np.iinfo(coverage.dtype).max)


def swap(clean, ood, indices):
    import torch

    assert len(clean) == len(ood) == 8
    index = torch.as_tensor(indices.copy(), dtype=torch.long, device=ood[0].device)
    assert ood[0].shape[1:] == (784, 2048)
    if not len(indices):
        return ood
    return [b.clone().index_copy_(1, index, a.index_select(1, index)) for a, b in zip(clean, ood, strict=True)]


def fixture():
    import torch

    c = np.zeros(196)
    c[[15, 16, 17, 18, 19]] = [.2, .1, .4, .3, .5]
    ix = regions(c)
    assert ix["foreground"].tolist() == WRIST[[19, 17, 18, 15]].tolist()
    assert len(set(ix["equal_context"]) & set(WRIST[np.flatnonzero(c)])) == 0
    assert np.array_equal(np.sort(np.r_[ix["foreground"], ix["remaining_wrist"]]), WRIST)
    assert regions(np.zeros(196)) is None
    mask = np.zeros((256, 256), dtype=bool)
    mask[48:96, 54:110] = True
    assert len(observed_regions(mask)["foreground"]) == 4
    assert observed_regions(np.zeros_like(mask)) is None
    old = torch.zeros(1, 784, 2048, dtype=torch.bfloat16)
    reference = torch.ones_like(old)
    for arm in ARMS:
        correction = swap([reference] * 8, [old] * 8, ix[arm])
        assert len(correction) == 8
        assert np.array_equal(torch.where(correction[-1][0, :, 0] != 0)[0].numpy(), np.sort(ix[arm]))
        assert torch.count_nonzero(old) == 0


def freeze():
    fixture()
    assert not PLAN.exists()
    old = parent.checked()
    data = read(parent.OLD_ACTIONS)
    assert len(old["pairs"]) == 40 and len(data["rows"]) == 80 and data["exact_checkpoint"] == old["checkpoint"]
    files = (Path(__file__), BASE / "DIAGNOSE_GPU.sbatch", BASE / "AUDIT_CPU.sbatch", parent.PLAN,
             Path(parent.__file__), parent.OLD_ACTIONS, parent.OLD_LOCALIZATION, Path(causal.__file__),
             Path(registration.__file__), Path(grid.__file__))
    p = dict(utc=now(), renderer=old["renderer"], checkpoint=old["checkpoint"], pairs=old["pairs"], leads=old["leads"],
             snapshot=old["snapshot"], modes=ARMS, no_training=True, no_new_rollouts=True, exposed_diagnosis_only=True,
             substitution="swap eight actual post-bridge current-wrist memories at at most four highest coverage target cells, "
                          "equally many nearest zero-overlap controls, remaining wrist, entire wrist",
             metrics="first four xyz RMS against the original same-physics clean plan; task-weighted paired interval",
             no_visible_target="report missing foreground separately; no replacement is presented as valid",
             sources={str(f): sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN, p)
    print(p["identity_sha256"], flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert p["no_training"] and p["no_new_rollouts"] and p["exposed_diagnosis_only"]
    assert all(sha(f) == h for f, h in p["sources"].items())
    return p


def memory(rt, observation, seed):
    import torch

    ctx, aux = rt.action_conditioning_pass(observation, seed)
    assert not aux["GT_future_in_condition"]
    values = [m.to(rt.model.action_model.native.dtype) for m in rt.memories(ctx, observation)]
    assert len(values) == 8 and all(m.shape == (1, 784, 2048) and torch.isfinite(m).all() for m in values)
    return values


def action(rt, observation, seed, memories):
    with (patch.object(rt, "action_conditioning_pass", return_value=(None, None)),
          patch.object(rt, "memories", return_value=memories)):
        return causal.actions(rt, observation, seed)


def restored(out, p, point, spec):
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen

    rt = screen.restore(out / "runtime", screen.checked())
    assert load(point["receipt"], rt, read(spec["checkpoint_plan"]))["step"] == 10000
    assert rt.teacher is None and point["receipt"]["sha256"] == p["checkpoint"]
    assert fingerprint(rt.model) == point["fingerprint"]
    rt.model.eval()
    return rt


def check_pair(bundle, out, parent_id, case, lead, record, p, archive):
    files = [out / suite / f"{key}.json" for suite, key in (("clean", parent_id), ("plus", case))]
    a, b = map(read, files)
    assert a["start_exact"] and b["start_exact"] and a["frozen_plan"] == b["frozen_plan"] == p["renderer"]
    assert a["case"] == a["baseline"] == b["baseline"] == parent_id and b["case"] == case
    left, right = (x["frames"][str(lead)] for x in (a, b))
    assert all(left[k] == right[k] for k in ("frame", "archive_state_hash", "exact_physics_hash", "proprio"))
    assert left["exact_physics_hash"] == record["exact_physics"] and left["frame"] == record["frame"]
    assert left["archive_state_hash"] == archive["rows"][parent_id]["state_hashes"][str(record["frame"])]
    assert left["rgb"] != right["rgb"]
    for data, stamp in zip(bundle, (left, right), strict=True):
        registration.check_arrays(data, lead, stamp)
    geometry, _ = registration.geometry(*bundle, left, right, lead, 1)
    assert geometry["mask_exact"] and geometry["camera_exact"]
    return geometry


def score(p, temporary, out, starts, archive, rt):
    from wrappers.models import CurrentObservation

    old = read(parent.OLD_ACTIONS)["rows"]
    previous_geometry = read(parent.OLD_LOCALIZATION)["rows"]
    rows, known = {}, {}
    for case, parent_id in p["pairs"].items():
        ins = starts["cases"][case]["actual"]["instruction"]
        assert ins == starts["cases"][parent_id]["actual"]["instruction"]
        files = [temporary / f"{name}.npz" for name in (parent_id, case)]
        with np.load(files[0], allow_pickle=False) as clean, np.load(files[1], allow_pickle=False) as plus:
            for lead in p["leads"]:
                key = f"{case}:{lead}"
                rec = old[key]
                geometry = check_pair((clean, plus), out, parent_id, case, lead, rec, p, archive)
                assert geometry == previous_geometry[key]["geometry"]["wrist_image"]
                observations = [CurrentObservation(*(data[f"{lead}_{name}"] for name in ("image", "wrist", "pose")), ins)
                                for data in (clean, plus)]
                seed = rec["seed"]
                if (parent_id, lead) not in known:
                    cm = memory(rt, observations[0], seed)
                    np.testing.assert_array_equal(action(rt, observations[0], seed, cm), np.asarray(rec["blocks"]["clean"]))
                    known[parent_id, lead] = cm
                cm = known[parent_id, lead]
                pm = memory(rt, observations[1], seed)
                sample = observations[1]
                native = action(rt, sample, seed, pm)
                np.testing.assert_array_equal(native, np.asarray(rec["blocks"]["ood"]))
                region = observed_regions(clean[f"{lead}_masks"][1])
                arms = dict(ood=native.tolist())
                if region is not None:
                    for mode in ARMS[1:]:
                        mixed = swap(cm, pm, region[mode])
                        arms[mode] = action(rt, sample, seed, mixed).tolist()
                rows[key] = dict(case=case, task=rec["task"], lead=lead, seed=seed,
                                 physics=rec["exact_physics"], coverage=geometry["mask_pixels"][0],
                                 regions={k: v.tolist() for k, v in region.items()} if region is not None else {},
                                 actions=arms)
        if len(rows) % 20 == 0:
            print("WRIST_MEMORY_PAIRS", len(rows), flush=True)
    return rows


def render(suite, tmp):
    p = checked()
    frozen = replay.inputs(p["snapshot"])
    with patch.multiple(replay, BASE=BASE, inputs=lambda _: frozen):
        replay.render(p["snapshot"], suite, tmp)


def run():
    import torch
    from v67_arps.utils import fingerprint
    from v259_gallery_attention import probe

    allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    seq, fixed, starts, archive = replay.inputs(p["snapshot"])
    assert seq["identity_sha256"] == p["renderer"] and fixed["matched_pairs"] == p["pairs"]
    spec = probe.checked()
    point = spec["source_checkpoint"]
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    with TemporaryDirectory(prefix="researcher_wrist_region_", dir="/tmp") as temp:
        for suite in ("clean", "plus"):
            subprocess.run([sys.executable, "-B", "-u", "-m", "v273_wrist_region_action_causality.diagnose",
                            "render", suite, temp], check=True)
        rt = restored(out, p, point, spec)
        with torch.no_grad():
            rows = score(p, Path(temp), out, starts, archive, rt)
        assert len(rows) == 80 and fingerprint(rt.model) == point["fingerprint"]
    assert not Path(temp).exists()
    receipts = {str(f): sha(f) for f in (*out.glob("clean/*.json"), *out.glob("plus/*.json"))}
    assert len(receipts) == 60
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], rows=rows, receipts=receipts,
                                       new_rollouts=0, optimizer_updates=0, no_persistent_images=True))


def paired(rows, mode, reference):
    tasks = sorted({x["task"] for x in rows})
    errors = [x["errors"][mode] for x in rows]
    delta = np.array([np.mean([r["errors"][mode] - r["errors"][reference] for r in rows if r["task"] == t])
                      for t in tasks])
    picks = np.random.default_rng(273).integers(0, len(tasks), (10_000, len(tasks)))
    return dict(median=float(np.median(errors)), difference=float(delta.mean()),
                task_ci95=np.quantile(delta[picks].mean(1), [.025, .975]).tolist(),
                lower_than_reference=sum(r["errors"][mode] < r["errors"][reference] for r in rows))


def audit(job):
    slurm_done(job)
    p = checked()
    path = BASE / f"GPU_{job}/completed.json"
    raw = read(path)
    assert raw["plan"] == p["identity_sha256"] and raw["no_persistent_images"] and raw["new_rollouts"] == raw["optimizer_updates"] == 0
    assert len(raw["receipts"]) == 60 and all(sha(f) == h for f, h in raw["receipts"].items())
    assert set(raw["rows"]) == {f"{case}:{lead}" for case in p["pairs"] for lead in p["leads"]}
    old = read(parent.OLD_ACTIONS)["rows"]
    rows = []
    for key, value in raw["rows"].items():
        ref = old[key]
        assert value["physics"] == ref["exact_physics"] and value["actions"]["ood"] == ref["blocks"]["ood"]
        r = value["regions"]
        assert bool(r) == (value["coverage"] > 0)
        if r:
            assert len(r["equal_context"]) == len(r["foreground"]) <= 4
            assert not set(r["equal_context"]) & set(r["foreground"])
            assert sorted(r["remaining_wrist"] + r["foreground"]) == r["entire_wrist"] == WRIST.tolist()
        target, recorded = (np.asarray(x) for x in (ref["blocks"]["clean"], ref["recorded"]))
        for coords in value["actions"].values():
            assert np.asarray(coords).shape == (8, 7) and np.isfinite(coords).all()
        errors = {k: causal.metrics(np.asarray(v), target, recorded)["translation"] for k, v in value["actions"].items()}
        rows.append(dict(case=value["case"], task=value["task"], lead=value["lead"], errors=errors,
                         foreground_visible=bool(r), regions=r))
    scopes = {}
    for lead in p["leads"]:
        all_scope = [r for r in rows if r["lead"] == lead]
        scope = [r for r in all_scope if r["foreground_visible"]]
        assert scope
        scopes[str(lead)] = dict(visible=len(scope), total=len(all_scope),
            metrics={arm: paired(scope, arm, "ood") for arm in ARMS},
            equal_count_foreground_vs_context=paired(scope, "foreground", "equal_context"))
    write(RESULT, dict(utc=now(), status="completed", plan=p["identity_sha256"], digest=sha(path),
                       scores=scopes, rows=rows, new_rollouts=0, optimizer_updates=0))
    print(scopes, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "audit", "render"))
    cli.add_argument("arg", nargs="?")
    cli.add_argument("tmp", nargs="?")
    a = cli.parse_args()
    if a.stage == "freeze":
        freeze()
    elif a.stage == "run":
        run()
    elif a.stage == "audit":
        audit(a.arg)
    else:
        render(a.arg, a.tmp)
