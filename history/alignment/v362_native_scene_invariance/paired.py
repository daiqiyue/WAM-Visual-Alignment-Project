"""Compare direct outcomes while holding the clean query sequence fixed."""

import sys

from v33.common import digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import evaluate

from .prepare import ARMS, BASE, checked


def run(*jobs):
    assert len(jobs)==2
    p = checked()
    grid,sources,cfg = {},{},{}
    for arm,job in zip(ARMS,jobs,strict=True):
        slurm_done(job)
        folder=BASE/arm
        config_path=folder/"plan.json"
        settings=read(config_path)
        assert settings["design"]==p["identity_sha256"] and settings["scene_reference"]==arm
        assert settings["identity_sha256"]==digest({k:v for k,v in settings.items() if k!="identity_sha256"})
        cfg[arm] = settings
        file=folder/"development/paired.json"
        report=read(file)
        assert report["clean_training_only"] and report["fixed_development_subset"] and not report["teacher_in_policy"]
        assert all(sha(f)==h for f,h in report["sources"].items())
        result=report["rows"]
        train=read(folder/"verified.json")
        assert train["actual_updates"]==5000 and train["complete_restore"] and train["plan"]==settings["identity_sha256"]
        assert all(r["checkpoint_sha256"]==train["point"]["receipt"]["sha256"] for r in result[evaluate.ARM])
        grid[arm]=[dict(r,arm=arm) for r in result[evaluate.ARM]]
        for ref in ("matched_native","v184"):
            assert ref not in grid or grid[ref]==result[ref]
            grid[ref]=result[ref]
        sources.update({str(f):sha(f) for f in (file,config_path,folder/"verified.json")})
    a,b=cfg.values()
    assert all(a[k]==b[k] for k in ("schedule","checkpoint","cases","protocol","frozen_bank"))
    for rows in grid.values():
        assert [r["case_id"] for r in rows]==a["cases"]
        assert all(x[k]==y[k] for x,y in zip(rows,grid[ARMS[0]],strict=True) for k in evaluate.IDENTITY)
    metrics={}
    for label,count in evaluate.BY_CATEGORY.items():
        blocks={name:[r for r in rows if r["category"]==label or (label=="OOD" and r["suite"]=="plus")]
                for name,rows in grid.items()}
        assert all(len(v)==count for v in blocks.values())
        candidate=blocks["cross_scene"]
        contrasts={}
        for ref in ("same_scene","matched_native","v184"):
            selection=candidate+blocks[ref]
            contrasts[ref]=dict(**paired(selection,ref,"cross_scene"),
                                task_cluster_95pp=cluster_interval(selection,ref,"cross_scene"))
        metrics[label]=dict(cases=count,successes={k:sum(r["success"] for r in v) for k,v in blocks.items()},
                            cross_scene_contrasts=contrasts)
    file=BASE/"paired_development.json"
    assert not file.exists()
    write(file,dict(utc=now(),metrics=metrics,rows=grid,sources=sources,new_scored_rollouts=0,
                    original_clean_training_only=True,teacher_outside_execution=True))
    print({k:v["successes"] for k,v in metrics.items()},flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
