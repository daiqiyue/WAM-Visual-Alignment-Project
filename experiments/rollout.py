"""Development rollouts in an isolated run tree. The archived v3 final is read-only."""
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from v3.common import ROOT, write
from v3.evaluate import Policy, run_trial
from v3.formal_render import render_server
from v3.methods import MODES, freeze_identity
from wrappers.models import assert_compute_node


def protocol(name):
    return json.loads((ROOT / "protocol" / (name + ".json")).read_text())


def model(mode, seed, src, dest):
    if mode in ("native", "candidate"):
        from wrist.network import WristRuntime
        from wrist.train import load_archive, load_weights, PLAN
        rt = WristRuntime(dest)
        if src.suffix == ".gz":
            payload = load_archive(src, PLAN["checkpoints"][mode])
        else:
            payload = torch.load(src, map_location="cpu", weights_only=False)
            shared = (ROOT / "outputs/wrist/shared_parent.sha256").read_text().strip()
            assert payload["arm"] == mode and payload["parent"] == shared
        assert payload["step"] == 10000
        load_weights(rt, payload)
    else:
        if mode.startswith("svam_"):
            from v3.svam_factory import setup
        else:
            from v3.methods import setup
        rt = setup(mode, dest, seed, inference=True)
        payload = torch.load(src, map_location="cpu", weights_only=False)
        assert payload["identity"] == freeze_identity(rt) and payload["step"] == 5000
        params = {k: p for k, p in rt.model.named_parameters()
                  if p.requires_grad or k.startswith("svam_decouplers.")}
        assert set(params) == set(payload["parameters"])
        with torch.no_grad():
            for k, v in payload["parameters"].items():
                assert v.shape == params[k].shape and v.dtype == params[k].dtype
                params[k].copy_(v)
        for name in ("agra_projector", "robust_alignment_head"):
            if hasattr(rt.model, name):
                delattr(rt.model, name)
    rt.model.eval().requires_grad_(False)
    return rt


class CheckedPolicy(Policy):
    """Stop before the first action if a stored wrist development input differs."""
    def action(self, current, seed):
        if not self.calls:
            from wrist.renderer import array_hash
            state = np.load(self.dest / "initial_sim_state.npy", allow_pickle=False)
            observed = dict(image_sha256=array_hash(current.image), wrist_sha256=array_hash(current.wrist_image),
                            proprio_sha256=array_hash(current.proprio), instruction=current.instruction,
                            post_warmup_simulator_state_sha256=array_hash(state))
            write(self.dest / "start.json", observed)
            assert observed == self.expected, "Wrist start differs from the recorded development case"
        return super().action(current, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["development", "ablation", "wrist"])
    parser.add_argument("mode", choices=[*MODES, "native", "candidate"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument("--limit", type=int, help="First N cases, before grouping by simulator")
    args = parser.parse_args()
    assert_compute_node()
    assert (args.suite == "wrist") == (args.mode in ("native", "candidate"))
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    server, conditions, hook = render_server, ["native"], None
    if args.suite == "wrist":
        assert args.seed == 0
        from wrist.renderer import render_server as server
        cases = protocol("wrist_cases")
    elif args.suite == "ablation":
        assert args.mode.startswith("svam_") and args.seed == 0
        plan = protocol("svam_ablation")
        cases, conditions = plan["cases"], plan["conditions"]
    else:
        plan = protocol("development_protocol_v3")
        cases = [dict(suite=s, case_id=f"{s}_{i:03d}", spec=spec)
                 for s in ("clean", "plus") for i, spec in enumerate(plan[s])]
    if args.limit is not None:
        assert 0 < args.limit <= len(cases)
        cases = cases[:args.limit]
    label = "all" if args.limit is None else f"first{args.limit}"
    out = ROOT / "outputs/evaluation" / args.suite / args.mode / f"seed{args.seed}" / label
    out.mkdir(parents=True, exist_ok=False)
    rt = model(args.mode, args.seed, args.checkpoint, out / "model")
    if args.suite == "ablation":
        import intervention
        hook = intervention.FusionIntervention(rt, out)
        policy = intervention.Policy(rt, hook)
    else:
        policy = CheckedPolicy(rt) if args.suite == "wrist" else Policy(rt)
    ctx = multiprocessing.get_context("spawn")
    records = []
    write(out / "settings.json", dict(mode=args.mode, seed=args.seed, suite=args.suite,
          checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
          cases=[case["case_id"] for case in cases], conditions=conditions))
    for suite in ("clean", "plus"):
        selected = [c for c in cases if c["suite"] == suite]
        if not selected:
            continue
        folder = out / suite
        folder.mkdir()
        parent, child = ctx.Pipe()
        process = ctx.Process(target=server, args=(child, suite, str(folder), rt.mode))
        process.start()
        child.close()
        try:
            for case in selected:
                starts = []
                for condition in conditions:
                    dest = folder / case["case_id"] / condition
                    dest.mkdir(parents=True)
                    if hook:
                        hook.condition, hook.dest = condition, dest
                    if args.suite == "wrist":
                        policy.expected, policy.dest = case["initial"], dest
                    result = run_trial(policy, process, parent, case["spec"], dest)
                    assert result["status"] == "completed" and type(result["success"]) is bool
                    if hook:
                        starts.append(((dest / "first_input.json").read_bytes(),
                                       (dest / "initial_sim_state.npy").read_bytes()))
                        assert starts[-1] == starts[0], "Unpaired ablation start"
                    records.append(dict(case_id=case["case_id"], suite=suite, condition=condition,
                                        success=result["success"], steps=result["steps"]))
                    write(out / "progress.json", records)
        finally:
            if process.is_alive():
                parent.send(("stop",))
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join()
            parent.close()
    write(out / "completed.json", records)


if __name__ == "__main__":
    main()
