"""Audit fixed-trace decisions and summarize the learned paired continuation."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from continue_native import filehash, write
from gate import ARMS, FIRST, STRIDE, HERE, pick_switch
from restart_registry import SOURCE_ARCHIVE, command_digest, read, source_tape
from run import LOCK
from causal_continue import CONTROL_LOCK


def collect(paths, plan, kind):
    payload = {}
    files = {}
    for path in paths:
        rows = path / "results.jsonl"
        files[str(rows)] = filehash(rows)
        for line in rows.read_text().splitlines():
            record = json.loads(line)
            key = record["case"]
            assert key not in payload and key in plan["cases"]
            assert record["lock"] == filehash(LOCK) and kind in record
            payload[key] = record, path
    assert payload
    return payload, files


def sampled_values(probe, case, plan):
    spec = plan["cases"][case]
    for name, arm in probe["branches"].items():
        ref = spec["registry"]["anchors"][name]
        assert arm["sha256_executed"] == ref["full_tape_sha256"]
        assert arm["steps"] == ref["observed_source_end"] and arm["success"] == ref["terminal_success"]
        assert arm["packets"] == [] and arm["execution_cut"] is None
        seen = []
        for point in arm["samples"]:
            t = point["step"]
            assert t % STRIDE == 0 and t < arm["steps"]
            assert (not seen or seen[-1] < t) and STRIDE <= point["open_age"] <= 64
            assert len(point["obs"]) == 3 and all(len(x) == 64 for x in point["obs"])
            assert set(point["probs"]) == set(ARMS)
            assert all(np.asarray(value).shape == (2,2) and np.isfinite(value).all()
                       for value in point["probs"].values())
            assert not point["measured"]["stable"] or point["measured"]["detached"]
            seen.append(t)


def ap(scores, labels, weights):
    if not labels.any() or labels.all():
        return None
    order = np.argsort(-scores, kind="stable")
    ordered_labels = labels[order]
    ordered_weights = weights[order]
    thresholds = np.r_[np.flatnonzero(scores[order][:-1] != scores[order][1:]), len(scores)-1]
    positive = np.cumsum(ordered_labels*ordered_weights)[thresholds]
    total = np.cumsum(ordered_weights)[thresholds]
    return float((np.diff(np.r_[0,positive]) / positive[-1]) @ (positive/total))


def metrics(items, plan, branch):
    samples = [row["branches"][branch]["samples"] for row in items]
    nonempty = [w for w in samples if w]
    stat = dict(cases=len(samples), cases_with_opportunity=len(nonempty), frames=sum(map(len,samples)), arms={})
    if not nonempty:
        return stat
    first = [[q for q in window if q["step"]-q["open_age"] == window[0]["step"]-window[0]["open_age"]]
             for window in nonempty]
    for arm in ARMS:
        cutoff = plan["thresholds"][arm]["threshold"]
        values, losses, first_losses = [], [], []
        positives, negative_switches = [], 0
        realized, correct, could, missed, delays = 0, 0, 0, 0, []
        timing = []
        weights = []
        for window, released in zip(nonempty, first, strict=True):
            scores = np.array([p["probs"][arm][0][1] for p in window])
            det = np.array([p["measured"]["detached"] for p in window])
            values.extend(scores)
            positives.extend(det)
            weights.extend(np.full(len(window), 1/len(window)))
            losses.append(float(np.mean((scores-det)**2)))
            first_losses.append(float(np.mean([(p["probs"][arm][0][1]-p["measured"]["detached"])**2
                                               for p in released])))
            cut = pick_switch(window, arm, cutoff)
            truth = [p["step"] for p in window if p["measured"]["stable"]]
            correct_at_cut = next((p["measured"]["stable"] for p in window if p["step"]==cut),False)
            could += bool(truth)
            realized += cut is not None
            correct += correct_at_cut
            negative_switches += cut is not None and not correct_at_cut
            missed += bool(truth) and not correct_at_cut
            if correct_at_cut:
                delays.append(cut-truth[0])
            timing.extend(p["readout_seconds"] for p in window)
        stat["arms"][arm] = dict(case_weighted_brier=float(np.mean(losses)),
                                 first_opening_case_weighted_brier=float(np.mean(first_losses)),
                                 case_weighted_ap=ap(np.asarray(values),np.asarray(positives),np.asarray(weights)),
                                 switches=realized, supported_stable_switches=correct,
                                 unsupported_switches=negative_switches,
                                 opportunities_with_stable_target=could, missed_or_incorrect=missed,
                                 median_delay_after_first_stable=None if not delays else float(np.median(delays)),
                                 median_combined_readout_ms=float(1000*np.median(timing)))
    measured = [np.mean([p["measured"]["relative_xy_error_cm"] for p in w]) for w in nonempty]
    stat["relative_location_case_weighted_error_cm"] = float(np.mean(measured))
    return stat


def interval(rows, plan):
    data = defaultdict(lambda: defaultdict(list))
    for row in rows:
        spec = plan["cases"][row["case"]]
        scope = spec["item"]["case"]["category"]
        raw = spec["registry"]["raw_start"]
        data[(spec["role_task"],scope=="Objects Layout")][raw].append(int(row["vision_success"])-int(row["pose_success"]))
    rng = np.random.default_rng(20261214)
    counts = np.zeros((10000,2))
    for strata in data.values():
        parts = np.asarray([(np.sum(seq),len(seq)) for seq in strata.values()])
        selections = rng.integers(0,len(parts),(10000,len(parts)))
        counts += parts[selections].sum(axis=1)
    return (100*np.quantile(counts[:,0]/counts[:,1],[.025,.975])).tolist()


def verify_continuation(probes, trials, plan):
    facts = []
    with ZipFile(SOURCE_ARCHIVE) as archive:
        for case, (row, path) in trials.items():
            assert filehash(LOCK)==row["lock"]
            spec = plan["cases"][case]
            fixed = row["matched_replay"]
            sampled_values(dict(branches={"original":fixed}),case,plan)
            assert row["control_lock"]==filehash(CONTROL_LOCK)
            prior_probe = probes.get(case)
            if prior_probe is not None:
                old = prior_probe[0]["branches"]["original"]
                predicted = {a:pick_switch(old["samples"],a,plan["thresholds"][a]["threshold"])
                             for a in ("pose","visual")}
                assert row["reference_probe_cuts"]==predicted
            tape = source_tape(archive,spec["item"])
            switches = {arm:pick_switch(fixed["samples"],arm,plan["thresholds"][arm]["threshold"]) for arm in ("pose","visual")}
            assert switches == row["cuts"]
            row_summary = dict(case=case, category=spec["item"]["case"]["category"], task=spec["role_task"],
                               archive_success=fixed["success"],
                               cross_allocation_gate_match=None if row["reference_probe_cuts"] is None
                               else switches==row["reference_probe_cuts"])
            actual = {}
            for arm, value in row["arms"].items():
                cut = switches[arm]
                assert value["condition"] == arm and value["branch"] == "original"
                assert value["success"] == (value["measured_terminal"]["attained"] and value["measured_terminal"]["other"])
                if value.get("reuse")=="pose":
                    assert arm=="visual" and cut==switches["pose"] and value["sha256_executed"]==row["arms"]["pose"]["sha256_executed"]
                    actions=actual["pose"]
                elif value.get("reuse")=="archive":
                    assert cut is None and value["success"]==fixed["success"] and value["sha256_executed"]==fixed["sha256_executed"]
                    actions=tape[:value["steps"]]
                else:
                    actions=np.load(path/f'{case}-{arm}.npy',allow_pickle=False)
                    assert value["reset"]["counter"]==value["reset"]["reference_cache_entries_after"]==0
                    start=value["execution_cut"]
                    if start is not None:
                        assert start==(len(tape) if cut is None else cut)
                        assert [k["step"] for k in value["packets"]]==list(range(start,len(actions),STRIDE))
                        if cut is not None:
                            assert value["actual_intervention_observation"]==value["recorded_cut_observation"]
                    assert all(k["seed"]==7+k["step"]//STRIDE for k in value["packets"])
                assert np.isfinite(actions).all() and command_digest(actions)==value["sha256_executed"]
                unchanged = len(actions) if value["execution_cut"] is None else value["execution_cut"]
                np.testing.assert_array_equal(actions[:unchanged],tape[:unchanged])
                actual[arm]=actions
                for name,x in (("success",value["success"]),("cut",cut),("steps",value["steps"]),
                               ("first_complete",value["measured_terminal"]["attained"])):
                    row_summary[f"{arm}_{name}"]=x
            a,b = actual["pose"],actual["visual"]
            extent=min(len(a),len(b))
            differences=np.flatnonzero(np.any(a[:extent]!=b[:extent],axis=1))
            first=int(differences[0]) if len(differences) else (extent if len(a)!=len(b) else None)
            cut=[v["execution_cut"] for v in row["arms"].values() if v["execution_cut"] is not None]
            assert first is None or bool(cut) and first>=min(cut)
            row_summary["first_different_action"]=first
            facts.append(row_summary)
    return facts


def buckets(rows, key):
    return {"ood":[r for r in rows if r[key]!="Clean"],
            "clean":[r for r in rows if r[key]=="Clean"],
            **{g:[r for r in rows if r[key]==g] for g in sorted({r[key] for r in rows}) if g!="Clean"}}


def summarize(cases, plan):
    accum={}
    for name,recs in buckets(cases,"category").items():
        if not recs:
            continue
        pose=sum(r["pose_success"] for r in recs)
        vis=sum(r["vision_success"] for r in recs)
        accum[name]=dict(n=len(recs),archive=sum(r["archive_success"] for r in recs),pose=pose,visual=vis,
                         same_switch=sum(r["pose_cut"]==r["vision_cut"] for r in recs),
                         cross_allocation_gate_match=sum(r["cross_allocation_gate_match"] is True for r in recs),
                         both_abstain=sum(r["pose_cut"] is None and r["vision_cut"] is None for r in recs),
                         paired_gain=sum(r["vision_success"] and not r["pose_success"] for r in recs),
                         paired_loss=sum(r["pose_success"] and not r["vision_success"] for r in recs),
                         visual_minus_pose_pp=100*(vis-pose)/len(recs),
                         conditional_interval_pp=interval(recs,plan))
    return accum


def main():
    args=ArgumentParser()
    args.add_argument("--probes",nargs="+",type=Path,required=True)
    args.add_argument("--continue-runs",nargs="*",type=Path,default=[])
    args.add_argument("--out",type=Path,required=True)
    args.add_argument("--partial",action="store_true")
    a=args.parse_args()
    plan=read(LOCK)
    control=read(CONTROL_LOCK)
    protocol=read(HERE/"causal_analysis_lock.json")
    assert protocol["control"]==filehash(CONTROL_LOCK)
    assert all(filehash(p)==h for p,h in protocol["sources"].items())
    assert all(filehash(p)==h for p,h in control["sources"].items())
    probes, files=collect(a.probes,plan,"branches")
    if not a.partial:
        assert set(probes)==set(plan["cases"])
    for name,(row,_) in probes.items():
        sampled_values(row,name,plan)
        row["category"]=plan["cases"][name]["item"]["case"]["category"]
    groups={name:{b:metrics(rows,plan,b) for b in ("original","live_goal")}
            for name,rows in buckets([r for r,_ in probes.values()],"category").items() if rows}
    report=dict(scope="exposed two-task development", cases=len(probes), partial=a.partial,
                lock=filehash(LOCK), detector=groups, sources=files, protected_cases_read=0)
    if a.continue_runs:
        trials, extra=collect(a.continue_runs,plan,"arms")
        if not a.partial:
            assert set(trials)==set(probes)
        cases=verify_continuation(probes,trials,plan)
        report.update(continuation=summarize(cases,plan), case_results=cases)
        report["sources"].update(extra)
        with a.out.with_suffix(".csv").open("x",newline="") as stream:
            table=csv.DictWriter(stream,cases[0]);table.writeheader();table.writerows(cases)
    write(a.out,report)
    print(report.get("continuation", {k:v["original"] for k,v in groups.items()}))


if __name__=="__main__":
    main()
