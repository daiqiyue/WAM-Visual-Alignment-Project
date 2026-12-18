"""Reload trained current-phase heads and check the recorded offline validation scores."""
from argparse import ArgumentParser
from collections import Counter

import numpy as np

from continue_native import HERE, filehash, read, write
from phase_visual_fit_numpy import ARMS, SEEDS, data


def verify(job,feature_job):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    trial=HERE/f"phase_visual_fit_CPU_{job}"
    encoder=HERE/f"phase_visual_features_GPU_{feature_job}"
    receipt=read(trial/"verified.json")
    pred=trial/"predictions.npz"
    ckpt=trial/"heads.pt"
    assert filehash(pred)==receipt["predictions"] and filehash(ckpt)==receipt["heads"]
    assert filehash(encoder/"verified.json")==receipt["feature_sha256"]
    assert receipt["policy_updates"]==receipt["plus_inputs"]==receipt["protected_cases_read"]==0
    rows,train,prior,vision,targets,_=data(encoder)
    assert int(train.sum())==receipt["train_rows"] and int((~train).sum())==receipt["validation_rows"]
    models=torch.load(ckpt,weights_only=True,map_location="cpu")
    cohort=[r for r in rows if r["split"]=="validation"]
    sizes=Counter(r["episode"] for r in cohort)
    weight=np.asarray([1/sizes[r["episode"]] for r in cohort])
    assert np.isclose(weight.sum(),70)
    labels=targets[~train]
    hidden=np.c_[prior[~train],vision[~train]]
    maximum_error=0.
    with np.load(pred,allow_pickle=False) as predictions,torch.no_grad():
        for arm in ARMS:
            X=prior[~train] if arm=="pose" else hidden
            stored=predictions[arm]
            assert stored.shape==(len(SEEDS),len(cohort),2)
            for i,seed in enumerate(SEEDS):
                state=models[f"{seed}/{arm}"]
                center,sd=state["normalization"]
                normalized=((X-center.numpy())/sd.numpy()).astype(np.float32)
                network=nn.Sequential(nn.Linear(normalized.shape[1],96),nn.GELU())
                phase=nn.Linear(96,2)
                network.load_state_dict(state["network"])
                phase.load_state_dict(state["phase"])
                score=phase(network(torch.from_numpy(normalized))).sigmoid().numpy()
                difference=float(np.abs(score-stored[i]).max())
                np.testing.assert_allclose(score,stored[i],rtol=1e-6,atol=2e-7)
                maximum_error=max(maximum_error,difference)
                brier=np.einsum("r,rc->c",weight,(labels-score)**2)/70
                result=receipt["metrics"][str(seed)][arm]
                np.testing.assert_allclose(brier,[result[m]["brier"] for m in ("attained","detached")],
                                           atol=1e-7,rtol=0)
    write(trial/"independent.json",dict(verified_heads=len(models),test_rows=len(cohort),episode_groups=len(sizes),
                                       maximum_abs_prediction_error=maximum_error,fitting_receipt=filehash(trial/"verified.json"),
                                       updates_per_arm=receipt["steps"],benchmark_tests_opened=0))
    report(trial,receipt)


def report(folder,receipt):
    def stat(arm,label,key):
        return np.mean([receipt["metrics"][str(seed)][arm][label][key] for seed in SEEDS])

    lines=[
        "# Independent clean phase readout",
        "",
        f"Each arm used {receipt['train_rows']:,} labeled frame-role pairs from 308 original training demonstrations. "
        f"Validation used {receipt['validation_rows']:,} frame-role pairs across 70 unchanged held-out clean "
        f"demonstrations. The table averages three train seeds after {receipt['steps']} fixed updates.",
        "",
        "| Readout | Attainment Brier ↓ | Attainment AP ↑ | Detached Brier ↓ | Detached AP ↑ |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    names=("Pose and task", "Visual phase only", "Visual with world-space location", "Visual with receiver-relative location")
    for arm,name in zip(ARMS,names,strict=True):
        values=(stat(arm,label,key) for label in ("attained","detached") for key in ("brier","average_precision"))
        lines.append("| "+name+" | "+" | ".join(f"{x:.5f}" for x in values)+" |")
    lines+=["","## Paired Brier contrasts",""]
    for comparison,value in receipt["comparisons"].items():
        tests=[]
        for label,delta,band in zip(("attained","detached"),value["average_brier_change"],value["paired_episode_intervals"],strict=True):
            tests.append(f"{label} {delta:+.5f} [{band[0]:+.5f}, {band[1]:+.5f}]")
        lines.append("- "+comparison.replace("_"," ")+" gives "+", ".join(tests)+".")
    lines+=["","Intervals resample independent held-out episodes within each task and summarize the tested split. "
            "The paired estimate averages across three seed-specific losses. The test establishes current phase and "
            "location readout behavior on original clean episodes. It provides no additional closed-loop score or evidence "
            "of transfer to unseen perturbations.",""]
    with (folder/"findings.md").open("x") as out:
        out.write("\n".join(lines))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("fit_job",type=int)
    cli.add_argument("feature_job",type=int)
    a=cli.parse_args()
    verify(a.fit_job,a.feature_job)
