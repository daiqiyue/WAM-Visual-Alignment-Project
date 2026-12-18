"""Complete the teacher-by-video-gradient-cap comparison."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import train
from v333_dinov3_spatial_edges import experiment as dino3
from v335_spatial_video_gradient_cap import experiment as capped


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
OUT=BASE/"development"


def prepare():
    v2=train.checked()
    variants=[]
    for path in (dino3.PLAN,capped.PLAN):
        spec=read(path)
        assert spec["identity_sha256"]==digest({k:v for k,v in spec.items() if k!="identity_sha256"})
        assert all(sha(f)==h for f,h in spec["sources"].items())
        assert spec["matched_dinov2_plan"]==v2["identity_sha256"]
        for key in ("checkpoint","schedule","calibration","coefficient","cases","validation_indices","protocol"):
            assert spec[key]==v2[key]
        variants.append(spec)
    teacher,cap=variants
    assert teacher["teacher"]=="DINOv3 ViT-B/16" and cap["video_lora_max_aux_fraction"]==.25
    files=(Path(__file__),dino3.PLAN,capped.PLAN,Path(dino3.__file__),Path(capped.__file__),
           *(BASE/f for f in ("GPU.sbatch","CPU.sbatch","DEVELOPMENT_GPU.sbatch","DEVELOPMENT_CPU.sbatch")))
    p={k:v for k,v in cap.items() if k not in ("identity_sha256","utc","sources","stage","intervention")}
    paths={k:v for k,v in {**cap["sources"],**teacher["sources"]}.items() if Path(k).parent!=train.DINO}
    paths.update({str(f):sha(f) for f in files})
    p.update(utc=now(),teacher=teacher["teacher"],stage=teacher["stage"],sources=paths,
             matched_dinov3_plan=teacher["identity_sha256"],matched_dinov2_capped_plan=cap["identity_sha256"],
             intervention="Matched DINOv3 teacher and video-only auxiliary gradient cap at one quarter of native norm")
    p["identity_sha256"]=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)


def run(stage,args):
    with (patch.multiple(capped,BASE=BASE,PLAN=PLAN,OUT=OUT),
          patch.object(train,"teacher_model",dino3.teacher)):
        capped.run(stage,args)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("prepare","smoke","full","audit","milestones","archive","dispatch","score"))
    cli.add_argument("args",nargs="*")
    a=cli.parse_args()
    prepare() if a.stage=="prepare" else run(a.stage,a.args)
