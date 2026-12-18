"""Fit frozen-reader statistics on original clean episodes and screen them."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v375_current_spatial_envelope import fit_and_screen as old, spatial

from . import condition


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
STATIC_FIT = old.BASE / "GPU_7239471/fit_completed.json"
STATIC_CLEAN = old.BASE / "GPU_7239471/clean.json"
STATIC_AUDIT = old.BASE / "verified.json"
METHODS = ("native", "static", "state_conditioned")


def freeze():
    assert not PLAN.exists()
    condition.fixture()
    earlier, report, proof = old.checked(), read(STATIC_FIT), read(STATIC_AUDIT)
    assert earlier["identity_sha256"] == proof["plan"] == report["plan"]
    assert report["plus_inputs"] == report["optimizer_updates"] == 0
    assert sha(report["artifact"]) == report["sha256"]
    assert len(earlier["groups"]) == 10 and len(earlier["validation"]) == 142
    sources = (Path(__file__), Path(condition.__file__), BASE / "GPU.sbatch", BASE / "AUDIT.sbatch",
               old.PLAN, STATIC_FIT, STATIC_CLEAN, STATIC_AUDIT, Path(report["artifact"]))
    plan = dict(utc=now(), checkpoint=earlier["checkpoint"], base_plan=earlier["identity_sha256"],
                groups=earlier["groups"], validation=earlier["validation"],
                fit_original_clean_only=True, optimizer_updates=0, new_rollouts=0,
                primary="episode-averaged radius to clean centre, common static IQR units; all 142 independent windows",
                max_clean_action_ratio=earlier["clean_maximum_action_mae_ratio"], min_centre_gain=.05,
                sources={str(p): sha(p) for p in sources})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("LOCKED_STATE_CONDITIONED_MEMORY", plan["identity_sha256"], flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in p["sources"].items())
    assert p["fit_original_clean_only"] and p["optimizer_updates"] == p["new_rollouts"] == 0
    return p


def static_bank(device):
    info = read(STATIC_FIT)
    assert sha(info["artifact"]) == info["sha256"]
    with np.load(info["artifact"], allow_pickle=False) as bank:
        fields = (bank["centres"], bank["scales"], bank["limits"])
        return {name: tuple(torch.as_tensor(x, device=device) for x in row)
                for name, row in zip(bank["instructions"], zip(*fields, strict=True), strict=True)}


def fit(rt, plan, basis):
    from v6.data import Windows
    from v273_wrist_region_action_causality import diagnose as native

    training = Windows("train")
    bank, coverage = {}, {}
    for task, group in plan["groups"].items():
        coefficients, proprio = defaultdict(list), defaultdict(list)
        name = group["instruction"]
        for ep in group["episodes"]:
            frames, poses = [], []
            for frame in ep["frames"]:
                item = training.at(dict(episode_index=ep["episode"], frame=frame, task_index=int(task), split="train"))
                obs = item["current"]
                assert item["split"] == "train" and obs.instruction == name
                seed = 375000 + ep["episode"] * 4096 + frame
                frames.append(spatial.project(native.memory(rt, obs, seed), basis))
                poses.append(obs.proprio)
            coefficients[ep["role"]].append(torch.stack(frames))
            proprio[ep["role"]].append(torch.as_tensor(np.stack(poses), device=basis.device))
        bank[name] = condition.fit(torch.cat(proprio["fit"]), torch.cat(coefficients["fit"]),
                                   torch.stack(proprio["calibrate"]), torch.stack(coefficients["calibrate"]))
        coverage[task] = {role: len(items) for role, items in coefficients.items()}
        print("STATE_CONDITIONED_FIT_TASK", task, coverage[task], flush=True)
    evidence = training.coverage_report()
    assert evidence["unique_episodes"] == 308 and evidence["unique_windows"] == 924
    return bank, coverage, evidence


def clean_screen(rt, plan, basis, bank):
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses
    from v273_wrist_region_action_causality import diagnose as native

    validation = Windows("validation")
    earlier = {r["index"]: r for r in read(STATIC_CLEAN)["rows"]}
    static = static_bank(basis.device)
    rows = []
    for i in plan["validation"]:
        item = validation.get(i)
        assert item["split"] == "validation"
        obs = item["current"]
        seed = 168000+i
        memory = native.memory(rt, obs, seed)
        coeff = spatial.project(memory, basis)
        reference = static[obs.instruction]
        old_memory, old_edits = spatial.bounded(memory, basis, reference)
        adjusted, edits, center, state_distance, support = condition.apply(memory, basis, bank[obs.instruction], obs.proprio, coeff)
        raw = native.action(rt, obs, seed, memory)
        old_action = native.action(rt, obs, seed, old_memory) if old_edits else raw
        action = native.action(rt, obs, seed, adjusted) if edits else raw
        metrics = {k: losses(rt, a, item) for k, a in zip(METHODS, (raw, old_action, action), strict=True)}
        assert old_edits == earlier[i]["edited_layer_views"]
        np.testing.assert_allclose(metrics["native"], earlier[i]["base"], atol=1e-9, rtol=2e-6)
        np.testing.assert_allclose(metrics["static"], earlier[i]["adjusted"], atol=1e-9, rtol=2e-6)
        comparison = center if support else reference[0]
        radii = [float(spatial.distance(coeff, c, reference[1]).mean()) for c in (reference[0], comparison)]
        rows.append(dict(index=i, episode=item["episode_index"], task=item["task_index"], radius=radii,
                         state_supported=support, state_distance=state_distance, edits=edits,
                         static_edits=old_edits, action_changed=not np.array_equal(action, raw), action_mae=metrics))
    assert validation.coverage_report()["unique_episodes"] == 71
    return rows


@torch.no_grad()
def run():
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, spec = checked(), gallery.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = native.restored(out, plan, spec["source_checkpoint"], spec)
    fingerprint = FrozenCheckpointFingerprint()
    before = fingerprint(rt.model)
    assert before == spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    basis = spatial.basis("cuda")
    bank, coverage, evidence = fit(rt, plan, basis)
    artifact = out / "state_conditioned_bank.npz"
    np.savez_compressed(artifact, **condition.array_dict(bank))
    receipt = dict(utc=now(), plan=plan["identity_sha256"], path=str(artifact), sha256=sha(artifact),
                   bytes=artifact.stat().st_size, coverage=coverage, original_training=evidence,
                   fit_validation_inputs=0, fit_plus_inputs=0, optimizer_updates=0)
    write(out / "fit_completed.json", receipt)
    reloaded = condition.load(artifact, "cuda")
    assert all(torch.equal(value, reloaded[name][key]) for name, row in bank.items() for key, value in row.items())
    del bank
    rows = clean_screen(rt, plan, basis, reloaded)
    assert fingerprint(rt.model) == before
    assert sha(artifact) == receipt["sha256"]
    write(out / "completed.json", dict(utc=now(), node=node["NodeList"], plan=plan["identity_sha256"],
                                      fit_sha256=receipt["sha256"], frozen=True, rows=rows,
                                      new_rollouts=0, plus_inputs=0, optimizer_updates=0))


def audit(job):
    slurm_done(job)
    plan = checked()
    out = BASE / f"GPU_{job}"
    file = out / "completed.json"
    fit_info, raw = read(out/"fit_completed.json"), read(file)
    assert fit_info["plan"] == raw["plan"] == plan["identity_sha256"]
    assert raw["frozen"] and raw["new_rollouts"] == raw["plus_inputs"] == raw["optimizer_updates"] == 0
    assert fit_info["fit_plus_inputs"] == fit_info["fit_validation_inputs"] == fit_info["optimizer_updates"] == 0
    assert raw["fit_sha256"] == fit_info["sha256"] == sha(fit_info["path"])
    assert fit_info["original_training"]["episodes"] == sorted(r["episode"] for g in plan["groups"].values() for r in g["episodes"])
    rows = raw["rows"]
    assert [r["index"] for r in rows] == plan["validation"]
    episodes = defaultdict(list)
    for r in rows:
        assert not r["action_changed"] or r["edits"] > 0 and r["state_supported"]
        episodes[r["episode"]].append(r)
    assert len(episodes) == 71 and not episodes.keys() & set(fit_info["original_training"]["episodes"])
    radii = np.array([np.mean([r["radius"] for r in group], axis=0) for group in episodes.values()])
    losses = np.array([np.mean([list(r["action_mae"].values()) for r in group], axis=0) for group in episodes.values()])
    assert radii.shape == (71, 2) and losses.shape == (71, 3, 2)
    assert np.isfinite(radii).all() and np.isfinite(losses).all()
    gain = float(1-radii[:,1].mean()/radii[:,0].mean())
    action_ratios = losses.mean(0) / losses.mean(0)[0]
    diffs = radii[:,1]-radii[:,0]
    ix = np.random.default_rng(378).integers(0, len(diffs), size=(10000, len(diffs)))
    result = dict(utc=now(), job=job, plan=plan["identity_sha256"], source_sha256=sha(file),
                  fit=fit_info["path"], fit_sha256=fit_info["sha256"], fit_bytes=fit_info["bytes"],
                  support_windows=sum(r["state_supported"] for r in rows),
                  modified_windows=sum(r["edits"]>0 for r in rows),
                  modified_actions=sum(r["action_changed"] for r in rows), static_edited=sum(r["static_edits"]>0 for r in rows),
                  average_clean_radius=radii.mean(0).tolist(), radius_gain=gain,
                  case_clustered_radius_difference=np.quantile(diffs[ix].mean(1), [.025,.975]).tolist(),
                  action_mae_ratios={k:v.tolist() for k,v in zip(METHODS, action_ratios, strict=True)},
                  passes_clean_action=bool((action_ratios[2]<=plan["max_clean_action_ratio"]).all()),
                  passes_clean_representation=bool(gain >= plan["min_centre_gain"]),
                  val_episodes=71, val_windows=142, fit_original_clean_only=True, plus_inputs=0,
                  new_rollouts=0, optimizer_updates=0)
    write(BASE/"verified.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze","run","audit"))
    parser.add_argument("args", nargs="*")
    parsed = parser.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[parsed.mode](*parsed.args)
