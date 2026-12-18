"""Qualify original-clean release displacement as an auxiliary native-policy target."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v276_expert_release_waypoint import readout as parent


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
BETA = .03


def pooled(memory, project):
    from torch.nn.functional import layer_norm
    from v66_arps.state import current_camera_tokens

    fields = layer_norm(current_camera_tokens(memory).float(), (2048,)) @ project
    return fields.reshape(2, 2, 7, 2, 7, 32).mean(dim=(2, 4)).reshape(2, 4, 32)


def objective(memory, project, design, readout, target):
    import torch
    from torch.nn.functional import smooth_l1_loss

    assert not any(x.requires_grad for x in (project, design, target, *readout))
    x = torch.cat((design, pooled(memory, project).flatten()))
    mean, scale, ybar, w = readout
    y = ybar + ((x - mean) / scale) @ w
    return smooth_l1_loss(y, target, beta=BETA), y


def fixture():
    import torch

    generator = torch.Generator().manual_seed(280)
    memory = torch.randn((1,784,2048), generator=generator, requires_grad=True)
    projection = torch.randn((2048,32), generator=generator) / 32**.5
    base = torch.ones(3)
    width = base.numel() + 2*4*32
    readout = torch.zeros(width), torch.ones(width), torch.zeros(3), torch.randn((width,3), generator=generator)
    y = torch.as_tensor([.02, .01, .05])
    loss, proposal = objective(memory,projection,base,readout,y)
    direct, = torch.autograd.grad(loss,memory)
    assert proposal.shape == (3,) and torch.isfinite(direct).all()
    assert torch.count_nonzero(direct[0,:392]) and not torch.count_nonzero(direct[0,392:])


def freeze():
    fixture()
    assert not PLAN.exists()
    p = parent.checked()
    job, audit = (parent.BASE/"submission.txt").read_text().splitlines()[-2:]
    for value in (job,audit):
        slurm_done(value)
    verified_path = parent.BASE/"verified.json"
    extracted = parent.BASE/f"GPU_{job}/completed.json"
    verified, obs = read(verified_path), read(extracted)
    assert verified["gate_passed"]["native"] and verified["extraction"] == sha(extracted)
    assert p["identity_sha256"] == verified["plan"] == obs["plan"] and obs["labels"] == sha(parent.LABELS)
    assert obs["optimizer_updates"] == obs["new_policy_rollouts"] == 0
    train = [r for r in obs["rows"] if r["window"]["split"] == "train"]
    validation = {r["window"]["episode_index"] for r in obs["rows"] if r["window"]["split"] == "validation"}
    epi = np.asarray([r["window"]["episode_index"] for r in train])
    assert not set(epi) & validation and len(train) == verified["train_windows"] == 470
    x = parent.features(train,"native")
    y = np.asarray([r["target_m"] for r in train])
    weights = parent.ridge(x,y,parent.weight_by_episode(epi),parent.PENALTY)
    choices = defaultdict(list)
    for r in train:
        choices[r["window"]["task_index"]].append(r)
    selected = []
    for task, candidates in sorted(choices.items()):
        candidates.sort(key=lambda r:digest([280,task,r["window"]]))
        seen = set()
        for r in candidates:
            w = r["window"]
            if w["episode_index"] in seen:
                continue
            seen.add(w["episode_index"])
            design = parent.parts(r)["proprio"]
            prediction = parent.predict(np.r_[design,np.asarray(r["native"]).ravel()][None],weights)[0]
            selected.append(dict(window=w, design=design.tolist(), pooled_native=r["native"], predicted=prediction.tolist(),
                                 true=r["target_m"]))
            if len(seen)==2:
                break
        assert len(seen)==2
    sources = (Path(__file__), BASE/"GRADIENT_GPU.sbatch", BASE/"AUDIT_CPU.sbatch", Path(parent.__file__),
               parent.PLAN,parent.LABELS,verified_path,extracted)
    plan = dict(utc=now(), original_clean_only=True, source_checkpoint=p["source_checkpoint"],
                checkpoint_plan=p["checkpoint_plan"], fit="actual expert displacement, train-only frozen ridge readout",
                frozen_readout=[a.tolist() for a in weights], train_count=len(train), probe_count=len(selected), samples=selected,
                weighting_rule="min(1, .05 / median norm ratio, .20 / p95 norm ratio)",
                beta_metres=BETA, original_actor_preserved=True, sources={str(f):sha(f) for f in sources})
    plan["identity_sha256"] = digest(plan)
    write(PLAN,plan)
    print(plan["identity_sha256"],len(selected),flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["sources"].items()) and p["original_clean_only"]
    return p


def qualify():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v157_clean_carried_regions.probe import assert_reader
    from v159_carried_region_alignment.qualify import actor
    from v228_action_metric_depth.qualify import gradient_metrics

    gpu = allocation()
    p = checked()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = screen.restore(out/"runtime",screen.checked())
    cp = p["source_checkpoint"]
    assert load(cp["receipt"],rt,read(p["checkpoint_plan"]))["step"] == 10000
    assert rt.teacher is None and fingerprint(rt.model)==cp["fingerprint"]
    project = torch.randn((2048,32),generator=torch.Generator().manual_seed(27601)).cuda()/32**.5
    tensor = lambda v: torch.as_tensor(v,device="cuda",dtype=torch.float32)
    weights = tuple(tensor(x) for x in p["frozen_readout"])
    params = [x for x in rt.e.transformer.parameters() if x.requires_grad]
    dataset = Windows("train")
    proof = []
    for i, row in enumerate(p["samples"]):
        w = row["window"]
        item = dataset.at(w)
        seed = 276000 + 2000*w["episode_index"] + w["frame"]
        design, target = tensor(row["design"]), tensor(row["true"])
        rt.model.eval()
        with torch.no_grad():
            feature,meta = rt.action_conditioning_pass(item["current"],seed)
            assert not meta["GT_future_in_condition"]
            mem = rt.memories(feature,item["current"])[0]
            assert_reader(rt,item,seed,mem)
            observed = pooled(mem,project)
            pool_error = float((observed-tensor(row["pooled_native"])).abs().max())
            assert pool_error <= 1e-5
            _, pred = objective(mem,project,design,weights,target)
            assert float((pred-tensor(row["predicted"])).abs().max()) <= 1e-5
        del mem,feature
        rt.train_mode()
        ordinary, memory = actor(rt,item,280000+i)
        loss, _ = objective(memory,project,design,weights,target)
        action_grad = torch.autograd.grad(ordinary,params,allow_unused=True,retain_graph=True)
        direct,*aux = torch.autograd.grad(loss,[memory,*params],allow_unused=True)
        assert direct is not None and not torch.count_nonzero(direct[0,392:])
        current_norm = direct[0,:392].float().norm()
        assert current_norm > 0
        info = gradient_metrics(action_grad,aux)
        proof.append(dict(window=w, exact_actual_reader=True, projected_cache_max=pool_error, future_gradient_zero=True,
                          loss=float(loss.detach()), current_memory_norm=float(current_norm), gradient=info))
        print("RELEASE_ALIGNMENT_GRADIENT",proof[-1],flush=True)
    assert fingerprint(rt.model)==cp["fingerprint"]
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],node=gpu["NodeList"],
                                   rows=proof, exact_restored_and_unchanged=True, update_count=0, new_rollouts=0))


def audit(job):
    slurm_done(job)
    p = checked()
    f = BASE/f"GPU_{job}/completed.json"
    result = read(f)
    assert result["plan"] == p["identity_sha256"] and result["exact_restored_and_unchanged"]
    assert result["update_count"] == result["new_rollouts"] == 0
    assert [r["window"] for r in result["rows"]] == [r["window"] for r in p["samples"]]
    ratios = []
    for row in result["rows"]:
        assert row["exact_actual_reader"] and row["future_gradient_zero"] and row["current_memory_norm"] > 0
        g = row["gradient"]
        assert g["native_norm"] > 0 and g["depth_norm"] > 0
        ratios.append(g["depth_norm"]/g["native_norm"])
    median, p95 = (float(np.quantile(ratios,q)) for q in (.5,.95))
    weight = min(1., .05/median, .20/p95)
    write(BASE/"verified.json",dict(utc=now(),status="completed",plan=p["identity_sha256"],source=sha(f),
                                  examples=len(ratios),gradient_median=median,gradient_p95=p95,
                                  fixed_auxiliary_weight=weight, no_new_policy_updates=True))
    print(median,p95,weight,flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","qualify","audit"))
    a.add_argument("job",nargs="?")
    args=a.parse_args()
    {"freeze":freeze,"qualify":qualify,"audit":lambda:audit(args.job)}[args.stage]()
