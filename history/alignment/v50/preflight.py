"""CPU admission/source/storage checks only; no policy or teacher model execution."""
import ast
import json
import os
from pathlib import Path
from v34 import safe_storage
from .common import ROOT,BASE,plan,now,sha,write

def main():
    assert os.environ.get('SLURM_JOB_ID') and not os.environ.get('CUDA_VISIBLE_DEVICES','')
    identity=plan();decision=json.loads((BASE/'qualification_admission.json').read_text())
    assert decision['status']=='admit_qualification_only' and decision['plan_sha256']==identity['identity_sha256']
    assert decision['actual_teacher_diagnostic_reviewed'] and not decision['main_training_admitted']
    manifests=[json.loads((ROOT/'alignment/dinov3_asset_manifest.json').read_text())['assets'],json.loads((ROOT/'alignment/v6/evidence/theia_assets.json').read_text())]
    records=[]
    for rows in manifests:
        for row in rows:
            if not row['file'].endswith('.safetensors'):continue
            path=Path(row['local_path']);expected=row.get('actual_sha256',row.get('sha256'))
            assert sha(path)==expected
            records.append(dict(path=str(path),bytes=path.stat().st_size,sha256=expected))
    assert len(records)==2
    module=ast.parse((BASE/'teachers.py').read_text())
    forbidden=[]
    for node in ast.walk(module):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ['save','write_text','write_bytes','mkdir','replace']:
            forbidden.append(node.func.attr)
    assert not forbidden,'Teacher feature files must never be written'
    split=json.loads((ROOT/'dataset_split_v3.json').read_text())
    train={e['episode_index'] for e in split['episodes'] if e['split']=='train' and e['length']>=9}
    val={e['episode_index'] for e in split['episodes'] if e['split']=='validation' and e['length']>=9}
    assert len(train)==308 and len(val)==71 and not train&val
    prefix=[json.loads(s) for s in Path(identity['control_prefix']).read_text().splitlines()]
    assert [r['step'] for r in prefix]==list(range(1,17))
    safe_storage.BASE=BASE;used=safe_storage.storage_check(2_000_000_000)
    forecast=json.loads((ROOT/'alignment/storage_forecast_20261116/result.json').read_text())
    reserved=forecast['forecast_upper_bytes']+1_000_000_000+2_000_000_000
    assert reserved<400_000_000_000
    write(BASE/'preflight_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=identity['identity_sha256'],
        assets=records,clean_train_episodes=308,independent_validation_episodes=71,no_teacher_feature_file_writes_in_AST=True,
        current_storage=used,conservative_forecast_with_v49_and_v50_reserves_bytes=reserved,new_GPU_compute=0,new_rollouts=0,main_training_not_admitted=True))
    print(json.dumps(dict(status='completed',assets=len(records),forecast_bytes=reserved)))

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'preflight_failure.json',dict(status='failed_CPU_admission_no_training_started',utc=now(),error=traceback.format_exc()))
        raise
