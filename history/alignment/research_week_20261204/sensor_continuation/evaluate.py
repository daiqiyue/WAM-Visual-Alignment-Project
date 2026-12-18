"""Evaluate sensor-only continuation through the official registered renderer."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from ..camera_geometry_gate.qualify import read, sha, write
from ..registered_continuation import experiment as old
from ..residual_goal_readout import extract, oracle
from .approach import PACKET, pick

HERE = Path(__file__).resolve().parent
LOCK = HERE/"lock.json"
RUNS = HERE/"runs"
FIT = oracle.HERE/"fit_CPU_7606870"
ARM = "fixed_image_grid"


def load_heads(proof, task):
    source = proof["fit"][task]
    path = Path(source["path"])
    assert source["task"] == task and sha(path) == source["sha256"]
    models = {}
    with np.load(path, allow_pickle=False) as weights:
        for role in source["roles"]:
            key = f"role_{role['index']}_{ARM}"
            models[role["role"]] = tuple(weights[key+"_"+field] for field in ("mean", "scale", "linear"))
    return models


def probabilities(models, pose, step, grid_vector):
    time = step/520.
    x = np.r_[time, time*time, pose, grid_vector]
    return {role: float(expit((x-mean)/scale @ coefficient[:-1]+coefficient[-1]))
            for role,(mean,scale,coefficient) in models.items()}


def clean_parity(proof):
    validation = FIT/"clean_validation_predictions.json"
    assert sha(validation) == proof["predictions_sha256"]
    expected = {(row["task"],row["episode"],row["frame"],row["role"]): row["probabilities"][ARM]
                for row in read(validation)}
    for file, digest in proof["sources"].items():
        receipt = Path(file)
        assert sha(receipt) == digest
        feature_proof = read(receipt)
        task = feature_proof["task"]
        rows = read(receipt.with_name("timesteps.json"))
        models = load_heads(proof, task)
        path = receipt.with_name("descriptors.npz")
        assert sha(path) == feature_proof["assets"][str(path)]
        with np.load(path, allow_pickle=False) as data:
            features = data["fixed"]
        # Each validation role row carries the identical descriptor for its frame.
        for row, vector in zip(rows, features, strict=True):
            if row["split"] != "validation":
                continue
            role = row["role"]
            actual = probabilities({role:models[role]}, row["proprio"], row["frame"], vector)[role]
            key = task,row["episode"],row["frame"],role
            np.testing.assert_allclose(actual, expected.pop(key), atol=3e-14, rtol=0.)
    assert not expected
    return len(read(validation))


def freeze():
    clean = read(FIT/"verified.json")
    assert clean["plus_training_inputs"] == clean["policy_rollouts"] == 0
    assert clean["episodes"] == {"train":308,"validation":70}
    assert clean["lock"] == sha(extract.LOCK)
    count = clean_parity(clean)
    assert count == 1644
    comparison = old.locked()
    assert read(old.HERE/"reference_audit.json")["lock"] == sha(old.LOCK)
    data = read(oracle.TERMINAL)
    assert data["unique_training_episodes"] == 308 and data["plus_inputs"] == 0
    assert all(sha(Path(p)) == h for p,h in data["sources"].items())
    sources = [Path(__file__), HERE/"protocol.md", HERE/"approach.py", HERE/"GPU.sbatch", HERE/"VERIFY.sbatch",
               old.LOCK, Path(old.__file__), old.HERE/"reference_audit.json", oracle.TERMINAL,
               FIT/"verified.json", FIT/"clean_validation_predictions.json", extract.LOCK,
               Path(oracle.__file__), oracle.HERE/"entry.py", extract.WEEK/"scene_visual/commands.py"]
    for task in range(10):
        folder = oracle.BANK/f"task_{task}"
        identity, archive = folder/"verified.json", folder/"library.npz"
        assert read(identity)["bank"] == sha(archive)
        sources.extend([identity, archive, Path(clean["fit"][task]["path"])])
    write(LOCK, dict(sources={str(p):sha(p) for p in sources}, groups=comparison["groups"],
                     cases=comparison["cases"], checkpoint=comparison["checkpoint"], clean_prediction_parity=count,
                     step_limit=oracle.STEP_LIMIT, plus_training_inputs=0, policy_updates=0))


def locked():
    plan = read(LOCK)
    assert all(sha(Path(p)) == h for p,h in plan["sources"].items())
    assert plan["plus_training_inputs"] == plan["policy_updates"] == 0
    return plan


class Continuation:
    def __init__(self, registration):
        self.registration = registration
        self.policy = registration.policy
        self.original = self.policy.action
        self.clean = read(FIT/"verified.json")
        self.models = {}
        self.donors = {}
        self.reset()

    def reset(self):
        self.decision = None
        self.controller = None
        self.open = False
        self.issued = []

    def decide(self, current, step):
        from PIL import Image

        task = self.policy.names[current.instruction]
        if task not in self.models:
            self.models[task] = load_heads(self.clean, task)
            self.donors[task] = oracle.donor_fragments(task)
        registered = old.warp_rgb(current.image, self.registration.transform)
        images = [np.asarray(Image.fromarray(image).resize((128,128), Image.Resampling.BOX))
                  for image in (registered, current.wrist_image)]
        ext = self.policy.ext
        obs = old_observation(*images, current.proprio, current.instruction)
        grid = (self.registration.original_grid(ext.teacher, obs, ext.dino_proj) @ ext.dino_out)
        grid = grid.reshape(2,14,14,32).cpu().numpy()
        indices = extract.PATCHES
        vector = grid[:,indices[:,None],indices,:].transpose(1,2,0,3).ravel().astype(np.float16)
        pose = np.asarray(current.proprio, dtype=np.float64)
        scores = probabilities(self.models[task], pose, step, vector)
        identifiers = [r["name"] for r in self.policy.coeff[str(task)]]
        scene = dict(zip(identifiers, self.policy.target, strict=True))
        choice = pick(scores, scene, pose, self.donors[task], step)
        self.decision = dict(step=step, probabilities=scores, selected=None)
        if choice is not None:
            goal, self.controller = choice
            donor = self.controller.donor
            self.decision.update(selected=goal, donor=donor["e"], window=[donor["start"],donor["stop"]],
                                 points=self.controller.points.tolist(), approach_limit=self.controller.limit)

    def action(self, current, seed):
        step = PACKET*self.policy.calls
        if (self.decision is None and self.policy.selected is not None and self.registration.transform is not None
                and step >= len(self.policy.selected["cmd"])):
            if self.open:
                self.decide(current, step)
            else:
                self.decision = dict(step=step, selected=None, reason="previous_packet_closed")
        packet = None
        if self.controller is not None:
            begin = perf_counter()
            native = lambda: self.policy.runtime.predict_action(current, seed+self.policy.calls)
            packet, stage = self.controller.packet(current.proprio, step, native)
            if packet is not None:
                self.policy.calls += 1
                self.policy.latencies.append(perf_counter()-begin)
                self.issued.append(dict(step=step, stage=stage, emitted=packet.tolist()))
        if packet is None:
            packet = self.original(current, seed)
        self.open = bool(packet[-1,6] >= .5)
        return packet


def old_observation(*params):
    from wrappers.models import CurrentObservation

    return CurrentObservation(*params)


def trial(camera, transport, continuation, pipe, process, case, witness, reference, native, destination, plan):
    policy = transport.policy
    pipe.send(("qualify", case, witness))
    assert pipe.poll(180)
    signal, evidence = pipe.recv()
    assert signal == "qualified", evidence
    assert evidence["first"] == evidence["second"] == witness == reference["first"]
    policy.case, policy.dest, policy.arm_under_test = case, destination, "retrieval"
    policy.first_native = native["first_packet"]
    policy.expected_start = dict(observation={k:witness[k] for k in camera.runner.OBSERVATION},
                                 physics=case["CPU_warm_physics_sha256"], raw=case["raw_float64_sha256"])
    transport.reset()
    continuation.reset()
    destination.mkdir(parents=True)
    outcome = camera.runner.old.run_trial(policy, process, pipe, dict(case=case, first=witness), destination)
    assert transport.result["applied"] == reference["decision"]["applied"]
    np.testing.assert_allclose(transport.matrix, reference["decision"]["matrix"], rtol=1e-8, atol=1e-9)
    path = destination/"actions.npy"
    actual = np.load(path, allow_pickle=False)
    prefix = continuation.issued[0]["step"] if continuation.issued else len(actual)
    ref_path = Path(reference["receipt"]).with_name("actions.npy")
    baseline = np.load(ref_path, allow_pickle=False)
    assert prefix <= min(len(actual), len(baseline))
    np.testing.assert_array_equal(actual[:prefix], baseline[:prefix])
    if not continuation.issued:
        assert sha(path) == reference["assets"]["actions.npy"] and outcome["success"] == reference["success"]
    for packet in continuation.issued:
        i = packet["step"]
        count = min(PACKET, len(actual)-i)
        assert count > 0
        emitted = np.array(packet["emitted"][:count], dtype=actual.dtype)
        emitted[:,6] = np.where(emitted[:,6] >= .5,-1.,1.)
        np.testing.assert_array_equal(emitted, actual[i:i+count])
    artifacts = {name:sha(destination/name) for name in camera.runner.ARTIFACTS}
    write(destination/"verified.json", dict(case=case["case_id"], checkpoint=plan["checkpoint"], lock=sha(LOCK),
          first=witness, success=outcome["success"], steps=len(actual), reason=outcome["termination_reason"],
          reference=reference["receipt"], identical_prefix=prefix, decision=continuation.decision,
          packets=continuation.issued, assets=artifacts))
    print("Verified direct", case["case_id"], outcome["success"], prefix, len(continuation.issued), flush=True)


def run(slot):
    import torch
    from ..camera_geometry_gate import camera_closedloop as camera
    from ..scene_visual import vision

    plan = locked()
    previous, cases, witnesses = old.control.reference.get_cases()
    _,_,_,_,weights = camera.inputs()
    assert weights["checkpoint"] == plan["checkpoint"]
    allocation = camera.runner.old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    output = RUNS/f"GPU_{allocation['JobId']}"
    output.mkdir(parents=True)
    with torch.no_grad(), camera.policy_for(weights, read(camera.LOCK)["threshold"]) as policy, ExitStack() as stack:
        transport = old.RegistrationTransport(policy, Path(old.locked()["bank"]), camera.runner.old.teacher_grid, vision.project)
        controller = Continuation(transport)
        stack.enter_context(patch.object(camera.runner.old,"teacher_grid",transport.grid))
        stack.enter_context(patch.object(vision,"project",transport.project))
        stack.enter_context(patch.object(policy,"action",controller.action))
        process, pipe = stack.enter_context(camera.runner.renderer(output/"renderer",policy.ext.rt.mode))
        for name in plan["groups"][slot]:
            case = cases[name]
            ref = old.checked_reference(camera, Path(plan["cases"][name]["reference"]), case)
            native = camera.runner.checked_arm(Path(previous["refs"][name]["native"]),case,sha(Path(previous["prior_lock"])))
            assert native["first"] == ref["first"] == witnesses[name]
            trial(camera, transport, controller, pipe, process, case, witnesses[name], ref, native,
                  output/name,plan)
    write(output/"completed.json", dict(lock=sha(LOCK),slot=slot,cases=plan["groups"][slot]))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze","run"))
    cli.add_argument("slot", type=int, nargs="?")
    args = cli.parse_args()
    if args.mode == "freeze":
        freeze()
    else:
        run(args.slot)
