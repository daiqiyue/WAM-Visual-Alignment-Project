"""Check relative depth supervision on the existing dense action input."""

from argparse import ArgumentParser
from pathlib import Path
from itertools import zip_longest
from collections import defaultdict
import os

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v227_clean_metric_geometry import depth


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"


def features(memory, projection):
    import torch.nn.functional as F

    assert memory.shape == (1, 784, 2048)
    current = memory.reshape(2, 14, 2, 14, 2048)[0].permute(1,0,2,3).reshape(2,196,2048).float()
    reduced = F.layer_norm(current, (2048,)) @ projection
    return F.normalize(reduced - reduced.mean(dim=1, keepdim=True).detach(), dim=-1)


def auxiliary(memory, projection, view, pairs, geometry, weights, targets):
    import torch.nn.functional as F

    visual = features(memory, projection)[view]
    differences = visual[pairs[:,0]] - visual[pairs[:,1]]
    return F.smooth_l1_loss(geometry + differences @ weights, targets, beta=.05)


def permitted_support(grad, view, pair_indices):
    import torch

    direct = grad.reshape(2,14,2,14,2048).permute(0,2,1,3,4).reshape(2,2,196,2048)
    active = direct.ne(0).any(-1)
    allowed = torch.zeros_like(active)
    allowed[0,view,pair_indices.flatten()] = True
    assert bool(active.any()) and not bool((active & ~allowed).any())
    return int(active.sum())


def self_test():
    import torch
    from v204_local_foreground_alignment.extract import grids

    rng = torch.Generator().manual_seed(228)
    memory = torch.randn((1,784,2048), generator=rng, requires_grad=True)
    project = torch.randn((2048,8), generator=rng)
    assert torch.equal(features(memory,project),grids(memory,project))
    pair = torch.tensor([[0,1],[100,101]])
    for view in range(2):
        loss = auxiliary(memory,project,view,pair,torch.zeros(2),torch.ones(8),torch.ones(2))
        grad, = torch.autograd.grad(loss,memory)
        assert permitted_support(grad,view,pair) == 4
    print("METRIC_DEPTH_CPU_OK forward_exact; only selected current view tiles receive direct gradient",flush=True)


def prepare():
    from v204_local_foreground_alignment import data, fit
    from v124_future_noise_medoid import screen
    from v227_clean_metric_geometry.recovery import depth_readout as readout
    from v166_clean_object_motion_readout.probe import slurm_done

    self_test()
    assert not PLAN.exists()
    release = depth.read(readout.BASE/"submission.json")
    slurm_done(release["audit"])
    slurm_done(release["readout"])
    score_file = readout.BASE/"depth_readout_verified.json"
    score = depth.read(score_file)
    contract = depth.read(readout.CONTRACT)
    assert score["contract"] == contract["identity_sha256"] and score["original_clean_only"]
    assert score["depth_proof_sha256"] == sha(readout.BASE/"verified.json")
    labels = readout.verified_depth(contract)
    spec, proof = data.checked(), depth.read(readout.VISUAL_PROOF)
    point = screen.checked()
    assert point["checkpoint_sha256"] == spec["checkpoint_sha256"]
    train = readout.partition(spec,proof,labels,"train",0)
    held = readout.partition(spec,proof,labels,"validation",1)
    assert not set(train["episode"]) & set(held["episode"])
    example_weights = fit.weight_by_episode(train["episode"],np.ones(len(train["target"])))
    coef = readout.coefficient(readout.design(train,"visual"),train["target"],example_weights)
    # Verify that the frozen readout is the one that was independently measured.
    predicted = readout.design(held,"visual") @ coef
    expect = score["heldout"]["pooled"]["mae"]["scores"]["visual"]
    errors = abs(predicted-held["target"])
    actual = np.mean([errors[held["episode"]==e].mean() for e in np.unique(held["episode"])])
    assert abs(expect-actual) < 1e-10
    by_view = defaultdict(list)
    cursor = 0
    for spec_row in spec["rows"]["train"]:
        window = spec_row["window"]
        for view_key, pairing in spec_row["pairs"].items():
            view = int(view_key)
            depth_key = readout.frame_key(window,view)
            if depth_key not in labels:
                continue
            split, task, tiles = labels[depth_key]
            assert split == "train" and task == window["task_index"]
            rows = []
            for first, second, _ in pairing:
                tile_depth = tiles[[first,second]].astype(np.float64)
                if not np.isfinite(tile_depth).all():
                    continue
                assert train["episode"][cursor] == window["episode_index"] and train["camera"][cursor] == view
                target = float(np.log(tile_depth[0])-np.log(tile_depth[1]))
                assert abs(target - train["target"][cursor]) < 1e-12
                if abs(tile_depth[0]-tile_depth[1]) >= readout.MIN_DEPTH_DIFFERENCE:
                    rows.append(dict(pair=[first,second],target=target,
                                     geo=float(train["geometry"][cursor] @ coef[:-data.DIM]),
                                     visual=train["visual"][cursor].tolist()))
                cursor += 1
            if len(rows) >= 2:
                by_view[task,view].append(dict(window=window,view=view,rows=rows))
    assert cursor == len(train["target"])
    selected = [min(candidates,key=lambda x:digest([228,x["window"],x["view"]]))
                for _,candidates in sorted(by_view.items())]
    assert selected and {r["view"] for r in selected} == {0,1}
    inputs = (Path(__file__),BASE/"QUALIFY_CPU.sbatch",BASE/"QUALIFY_GPU.sbatch",score_file,readout.CONTRACT,
              readout.BASE/"verified.json",data.PLAN,readout.VISUAL_PROOF,screen.PLAN,Path(readout.__file__))
    plan = dict(utc=now(),original_clean_only=True,checkpoint_sha256=point["checkpoint_sha256"],step=point["step"],
                train_examples=selected,visual_weights=coef[-data.DIM:].tolist(),expected_heldout_mae=float(actual),
                compared_with_geometry=score["heldout"]["pooled"]["mae"],
                no_future_or_depth_in_policy_input=True,policy_updates=0,shared_writes=0,
                source_sha256={str(p):sha(p) for p in inputs})
    plan["identity_sha256"] = digest(plan)
    write(PLAN,plan)
    print("METRIC_DEPTH_CLEAN_GRADIENT_PLAN",len(selected),plan["identity_sha256"],flush=True)


def gradient_metrics(left,right):
    dot, a2, b2 = 0., 0., 0.
    for a,b in zip_longest(left,right):
        if a is not None:
            a = a.float()
            a2 += float(a.square().sum())
        if b is not None:
            b = b.float()
            b2 += float(b.square().sum())
        if a is not None and b is not None:
            dot += float((a*b).sum())
    assert min(a2,b2) > 0 and np.isfinite([a2,b2,dot]).all()
    return dict(native_norm=a2**.5,depth_norm=b2**.5,cosine=dot/(a2*b2)**.5)


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from v159_carried_region_alignment.qualify import actor
    from v204_local_foreground_alignment import data

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = depth.read(PLAN)
    assert plan["identity_sha256"] == digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    assert plan["original_clean_only"] and all(sha(p)==h for p,h in plan["source_sha256"].items())
    point = screen.checked()
    assert point["checkpoint_sha256"] == plan["checkpoint_sha256"]
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    runtime = screen.restore(out/"runtime",point)
    assert runtime.teacher is None
    initial = fingerprint(runtime.model)
    projection = torch.randn((2048,data.DIM),generator=torch.Generator().manual_seed(data.SEED)).cuda()/data.DIM**.5
    weights = torch.tensor(plan["visual_weights"],device="cuda")
    dataset = Windows("train")
    proof = []
    for sample in plan["train_examples"]:
        w, view, rows = (sample[k] for k in ("window","view","rows"))
        item = dataset.at(w)
        assert item["split"] == w["split"] == "train"
        seed = 176000+10000*w["episode_index"]+w["frame"]
        pairs = torch.tensor([r["pair"] for r in rows],device="cuda")
        geo, target = (torch.tensor([r[k] for r in rows],device="cuda") for k in ("geo","target"))
        runtime.model.eval()
        with torch.no_grad():
            hidden, meta = runtime.action_conditioning_pass(item["current"],seed)
            assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external","wrist"]
            mem = runtime.memories(hidden,item["current"])[0]
            assert_reader(runtime,item,seed,mem)
            grid = features(mem,projection)[view]
            diff = grid[pairs[:,0]] - grid[pairs[:,1]]
            cached = torch.tensor([r["visual"] for r in rows],device="cuda")
            cache_error = float((diff-cached).abs().max())
            assert cache_error <= 2e-4, (w,view,cache_error)
            del hidden, mem
        runtime.train_mode()
        original, mem = actor(runtime,item,seed-100000)
        target_loss = auxiliary(mem,projection,view,pairs,geo,weights,target)
        video = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
        native = torch.autograd.grad(original,[mem,*video],allow_unused=True,retain_graph=True)
        grad = torch.autograd.grad(target_loss,[mem,*video],allow_unused=True)
        record = dict(window=w,view=view,pairs=len(rows),cache_error=cache_error,
                      direct_current_tiles=permitted_support(grad[0],view,pairs),
                      depth_loss=float(target_loss.detach()),memory=gradient_metrics(native[:1],grad[:1]),
                      video_lora=gradient_metrics(native[1:],grad[1:]))
        proof.append(record)
        print("ACTION_METRIC_DEPTH_GRADIENT", record, flush=True)
        del native, grad, target_loss, original, mem
    assert fingerprint(runtime.model) == initial
    write(out/"completed.json",dict(utc=now(),job=os.environ["SLURM_JOB_ID"],node=node["NodeList"],
          plan=plan["identity_sha256"],checkpoint_sha256=point["checkpoint_sha256"],policy_updates=0,
          new_rollouts=0, shared_writes=0, original_clean_only=True,weights_unchanged=True,examples=proof))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("test","prepare","probe"))
    {"test":self_test,"prepare":prepare,"probe":run}[parser.parse_args().stage]()
