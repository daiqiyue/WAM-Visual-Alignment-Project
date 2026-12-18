"""Carry frozen visual registration into the native actor's future observations."""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..camera_geometry_gate.canonical_view.geometry import warp_rgb
from ..spatial_camera_registration import control, matching, screen


HERE = Path(__file__).resolve().parent
LOCK = HERE / "experiment_lock.json"
RUNS = HERE / "runs"
ARM = "scene_only"


def observed_to_nominal(matrix):
    homogeneous = np.vstack([matrix, [0., 0., 1.]])
    homogeneous[:2, 2] /= matching.WIDTH
    return np.linalg.inv(homogeneous)


def geometry_check():
    pixels = np.zeros((256, 256, 3), dtype=np.uint8)
    pixels[80, 72] = [255, 10, 5]
    move = np.array([[1., 0., 12.], [0., 1., 7.]])
    transform = observed_to_nominal(move)
    observed = warp_rgb(pixels, np.linalg.inv(transform))
    assert observed[94, 96].tolist() == [255, 10, 5]
    np.testing.assert_array_equal(warp_rgb(observed, transform)[80, 72], pixels[80, 72])


def freeze():
    geometry_check()
    main = read(control.LOCK)
    clean_path, view_path = (control.HERE / f"{name}.json" for name in ("clean", "viewpoint"))
    panel = {}
    sources = [Path(__file__), HERE / "protocol.md", HERE / "RUN.sbatch", HERE / "FOLLOWUP.sbatch",
               HERE / "REPORT.sbatch", control.LOCK, clean_path,
               view_path, Path(main["bank"]), Path(control.__file__), Path(matching.__file__),
               Path(screen.__file__), Path(warp_rgb.__code__.co_filename)]
    for group, path, expected in [("clean", clean_path, 20), ("viewpoint", view_path, 40)]:
        old = read(path)
        assert old["cases"] == expected and old["lock"] == sha(control.LOCK)
        assert old["plus_training_inputs"] == main["plus_training_inputs"] == 0
        for row in old["rows"]:
            p = Path(row["candidate"][ARM]["receipt"])
            receipt = read(p)
            assert receipt["execution"] == old["lock"] and receipt["case"] == row["case"]
            assert receipt["decision"] == row["candidate"][ARM]["decision"]
            sources.append(p)
            panel[row["case"]] = dict(group=group, task=row["task"], reference=str(p),
                                      applied=receipt["decision"]["applied"])
    clean = sorted(case for case, r in panel.items() if r["group"] == "clean")
    assert len(clean) == 20 and all(not panel[c]["applied"] for c in clean)
    by_task = [sorted(case for case, r in panel.items() if r["task"] == task and r["applied"])
               for task in range(10)]
    accepted = [items[i] for i in range(max(map(len, by_task))) for items in by_task if i < len(items)]
    assert len(panel) == 60 and len(accepted) == 31
    smoke = [clean[0], clean[-1], *accepted[:4]]
    groups = [smoke, *(accepted[4 + slot::5] for slot in range(5))]
    assert len({case for group in groups for case in group}) == 33
    write(LOCK, dict(sources={str(p): sha(p) for p in sources}, bank=main["bank"], cases=panel,
                     groups=groups, checkpoint=main["checkpoint"], plus_training_inputs=0,
                     optimizer_updates=0))


def locked():
    design = read(LOCK)
    assert design["plus_training_inputs"] == design["optimizer_updates"] == 0
    assert all(sha(Path(path)) == h for path, h in design["sources"].items())
    return design


class RegistrationTransport:
    """Share the live first-observation fit with the later native inferences."""

    def __init__(self, policy, bank, grid, project):
        self.policy = policy
        self.reg = screen.Registration(policy.ext.teacher)
        self.bank = bank
        self.library = {}
        self.original_grid = grid
        self.original_project = project
        self.original_predict = policy.runtime.predict_action
        self.reset()

    def reset(self):
        self.result = None
        self.matrix = matching.IDENTITY
        self.transform = None
        self.warped = []

    def grid(self, model, current, projection):
        assert model is self.reg.model and self.result is None
        name = current.instruction
        task = str(self.policy.names[name])
        if task not in self.library:
            self.library[task] = screen.read_bank(self.bank, task)
        fits, common = self.reg.estimate(current.image, current.wrist_image, current.proprio,
                                         self.policy.cal[name]["geometry"], self.library[task], modes=(ARM,))
        self.matrix, status = fits[ARM]
        self.result = dict(common, **status, matrix=self.matrix.tolist())
        if status["applied"]:
            self.transform = observed_to_nominal(self.matrix)
        return self.original_grid(model, current, projection)

    def project(self, points, pose, calibration, view):
        uv, visible = self.original_project(points, pose, calibration, view)
        return matching.coordinates(uv, visible, view, self.matrix)

    def predict_action(self, current, seed):
        chunk = self.policy.calls
        if self.transform is not None and chunk:
            from ..scene_retrieval_alignment.direct import array_hash

            assert self.policy.selected is not None
            donor_length = len(self.policy.selected["cmd"])
            assert 8 * (chunk + 1) > donor_length and seed == 7 + chunk
            image = np.ascontiguousarray(warp_rgb(current.image, self.transform))
            aligned = replace(current, image=image)
            assert aligned.wrist_image is current.wrist_image and aligned.proprio is current.proprio
            self.warped.append(dict(chunk=chunk, video_seed=seed, donor_length=donor_length,
                                    raw=array_hash(current.image), aligned=array_hash(image)))
            current = aligned
        return self.original_predict(current, seed)


def accepted(camera, case, identity):
    paths = list(RUNS.glob(f"GPU_*/{case['case_id']}/retrieval/verified.json"))
    if not paths:
        return None
    p, = paths
    receipt = camera.runner.checked_arm(p, case, identity)
    extra = p.with_name("continuation.json")
    assert sha(extra) == receipt["continuation"]
    return receipt, read(extra)


def checked_reference(camera, path, case):
    """Validate an archived registration receipt under its original actor name."""
    saved = read(path)
    assert path.parent.name == saved["variant"] == ARM and saved["arm"] == "retrieval"
    with TemporaryDirectory(prefix="registration-control-") as directory:
        alias = Path(directory) / "retrieval"
        alias.mkdir()
        for name in (path.name, *camera.runner.ARTIFACTS):
            (alias/name).symlink_to(path.with_name(name).resolve(strict=True))
        reference = camera.runner.checked_arm(alias/path.name, case, sha(control.LOCK))
    return dict(reference, receipt=str(path))


def reference_audit():
    from ..camera_geometry_gate import camera_closedloop as camera

    design = locked()
    previous, cases, witnesses = control.reference.get_cases()
    for cid, entry in design["cases"].items():
        old = checked_reference(camera, Path(entry["reference"]), cases[cid])
        native = camera.runner.checked_arm(Path(previous["refs"][cid]["native"]), cases[cid],
                                           sha(Path(previous["prior_lock"])))
        assert old["first"] == native["first"] == witnesses[cid] and old["decision"]["applied"] == entry["applied"]
    write(HERE/"reference_audit.json", dict(lock=sha(LOCK), cases=len(cases), verified_pose_and_action_receipts=120,
          optimizer_updates=0, policy_rollouts=0))
    print("Checked 120 historical receipts on 60 fixed cases", flush=True)


def score(camera, transport, pipe, process, case, witness, reference, native, destination, identity, checkpoint):
    policy = transport.policy
    pipe.send(("qualify", case, witness))
    assert pipe.poll(180), "Repeated reset timed out"
    signal, evidence = pipe.recv()
    assert signal == "qualified", evidence
    assert evidence["first"] == evidence["second"] == witness == reference["first"]
    policy.case, policy.dest, policy.arm_under_test = case, destination, "retrieval"
    policy.first_native = native["first_packet"]
    policy.expected_start = dict(observation={k: witness[k] for k in camera.runner.OBSERVATION},
                                 physics=case["CPU_warm_physics_sha256"], raw=case["raw_float64_sha256"])
    transport.reset()
    destination.mkdir(parents=True)
    outcome = camera.runner.old.run_trial(policy, process, pipe, dict(case=case, first=witness), destination)
    assert transport.result["applied"] == reference["decision"]["applied"]
    np.testing.assert_allclose(transport.matrix, reference["decision"]["matrix"], rtol=1e-8, atol=1e-9)
    baseline = Path(reference["receipt"]).with_name("actions.npy")
    actual = destination / "actions.npy"
    executed_warp = 0
    if transport.warped:
        first = transport.warped[0]
        assert first["raw"] != first["aligned"]
        horizon = first["donor_length"]
        before = np.load(baseline, allow_pickle=False)
        after = np.load(actual, allow_pickle=False)
        prefix = min(horizon, len(before), len(after))
        np.testing.assert_array_equal(before[:prefix], after[:prefix])
        if prefix < min(len(before), len(after)):
            executed_warp = len(after) - horizon
    else:
        prefix = outcome["steps"]
    if not executed_warp:
        assert sha(actual) == reference["assets"]["actions.npy"]
        assert outcome["success"] == reference["success"]
    extra = destination / "continuation.json"
    write(extra, dict(warped=transport.warped, warped_steps_executed=executed_warp,
                      equal_retrieval_prefix=prefix, first_fit=transport.result,
                      reference=reference["receipt"], donor=policy.selected["e"], donor_length=len(policy.selected["cmd"])))
    assets = {name: sha(destination / name) for name in camera.runner.ARTIFACTS}
    write(destination / "verified.json", dict(execution=identity, checkpoint=checkpoint,
          case=case["case_id"], arm="retrieval", choice=policy.choice, first=witness, success=outcome["success"],
          steps=outcome["steps"], reason=outcome["termination_reason"], assets=assets, continuation=sha(extra),
          first_packet=camera.runner.packet_trace(destination / "action_trace.jsonl", outcome["steps"])))
    assert accepted(camera, case, identity) is not None


def run(slot):
    import torch
    from ..camera_geometry_gate import camera_closedloop as camera
    from ..scene_visual import vision

    design = locked()
    identity = sha(LOCK)
    assert read(HERE/"reference_audit.json")["lock"] == identity
    previous, cases, witnesses = control.reference.get_cases()
    _, _, _, _, plan = camera.inputs()
    assert plan["checkpoint"] == design["checkpoint"]
    allocation = camera.runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    output = RUNS / f"GPU_{allocation['JobId']}"
    output.mkdir(parents=True)
    errors = []
    with torch.no_grad(), camera.policy_for(plan, read(camera.LOCK)["threshold"]) as policy, ExitStack() as sessions:
        transport = RegistrationTransport(policy, Path(design["bank"]), camera.runner.old.teacher_grid, vision.project)
        sessions.enter_context(patch.object(camera.runner.old, "teacher_grid", transport.grid))
        sessions.enter_context(patch.object(vision, "project", transport.project))
        sessions.enter_context(patch.object(policy.runtime, "predict_action", transport.predict_action))
        renderer = ExitStack()
        sessions.enter_context(renderer)
        connection = None
        for cid in design["groups"][slot]:
            case = cases[cid]
            if accepted(camera, case, identity):
                continue
            path = Path(design["cases"][cid]["reference"])
            ref = checked_reference(camera, path, case)
            native_path = Path(previous["refs"][cid]["native"])
            native = camera.runner.checked_arm(native_path, case, sha(Path(previous["prior_lock"])))
            assert native["first"] == ref["first"] == witnesses[cid]
            try:
                if connection is None:
                    connection = renderer.enter_context(camera.runner.renderer(output/f"renderer_{len(errors)}", policy.ext.rt.mode))
                process, pipe = connection
                score(camera, transport, pipe, process, case, witnesses[cid], ref, native, output/cid/"retrieval",
                      identity, design["checkpoint"])
                print(cid, "qualified", len(transport.warped), "warped native packets", flush=True)
            except Exception:
                errors.append(cid)
                folder = output / cid
                folder.mkdir(exist_ok=True)
                write(folder/"infrastructure_error.json", dict(scored=False, detail=traceback.format_exc()))
                renderer.close()
                connection = None
    assert not errors, errors
    write(output/"completed.json", dict(lock=identity, slot=slot, verified=len(design["groups"][slot])))


def summarize(smoke):
    from ..camera_geometry_gate import camera_closedloop as camera

    design = locked()
    identity = sha(LOCK)
    _, cases, witnesses = control.reference.get_cases()
    rows = []
    roster = design["groups"][0] if smoke else sorted(design["cases"])
    live_ids = {cid for group in design["groups"] for cid in group}
    for cid in roster:
        entry = design["cases"][cid]
        old = checked_reference(camera, Path(entry["reference"]), cases[cid])
        assert old["first"] == witnesses[cid]
        if cid in live_ids:
            candidate, details = accepted(camera, cases[cid], identity)
            assert candidate["first"] == old["first"] and details["reference"] == old["receipt"]
            assert candidate["checkpoint"] == design["checkpoint"]
            warped_count = details["warped_steps_executed"]
            if not warped_count:
                assert candidate["assets"]["actions.npy"] == old["assets"]["actions.npy"]
        else:
            assert not entry["applied"]
            candidate, warped_count = old, 0
        rows.append(dict(case=cid, task=entry["task"], group=entry["group"], baseline=int(old["success"]),
                         success=int(candidate["success"]), warped_steps=warped_count, ran=cid in live_ids,
                         action_changed=candidate["assets"]["actions.npy"] != old["assets"]["actions.npy"],
                         steps=candidate["steps"], receipt=candidate["receipt"]))
    clean = [r for r in rows if r["group"] == "clean"]
    view = [r for r in rows if r["group"] == "viewpoint"]
    if smoke:
        assert len(clean) == 2 and all(r["baseline"] == r["success"] and not r["warped_steps"] for r in clean)
        assert any(r["warped_steps"] for r in view), "Smoke trajectories missed the native handoff"
        write(HERE/"smoke_verified.json", dict(lock=identity, rows=rows, passed=True, optimizer_updates=0))
        print("Verified native handoff and matched clean parity", flush=True)
        return
    assert len(clean) == 20 and len(view) == 40
    groups = {}
    for label, subset in (("clean", clean), ("viewpoint", view)):
        groups[label] = dict(baseline=sum(r["baseline"] for r in subset),
                             candidate=sum(r["success"] for r in subset),
                             paired=camera.compare(subset, "baseline"),
                             actions_changed=sum(r["action_changed"] for r in subset),
                             entered_warp=sum(r["warped_steps"] > 0 for r in subset))
    table = HERE / "paired.csv"
    with table.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(HERE/"verified.json", dict(lock=identity, groups=groups, csv=sha(table), rows=rows,
          new_rollouts=sum(r["ran"] for r in rows), plus_training_inputs=0,
          qualifies=groups["clean"]["baseline"] == groups["clean"]["candidate"] and
          groups["viewpoint"]["candidate"] - groups["viewpoint"]["baseline"] >= 4))
    print("Registered continuation", groups, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "fixture", "audit", "smoke", "report"))
    parser.add_argument("--slot", type=int)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.slot)
    elif args.mode in ("freeze", "fixture", "audit"):
        {"freeze": freeze, "fixture": geometry_check, "audit": reference_audit}[args.mode]()
    else:
        summarize(args.mode == "smoke")
