"""Narrow, audited correction for an old validation-file schema.

The old v184 file has 142 action MAE rows, not action-FM rows. Use the already
measured, pretraining common-C0 FM reference only after exact old-MAE parity.
No model, data, teacher, noise, ridge, or measurement target changes.
"""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

from absolute_kv_teacher_feasibility import probe

HERE=Path(__file__).resolve().parent
COMMON=probe.PRIOR/'training/reference_control/GPU_7287300_attempt_0/validation_10000.json'
OTHER=probe.PRIOR/'training/reference_and_KV/GPU_7287301_attempt_0/validation_10000.json'


def reference_check(p):
    old=probe.read(p['common_validation']);current=probe.read(COMMON);other=probe.read(OTHER)
    assert set(old)=={'action','motion','action_mae','first_four','clean_correspondence_accuracy','clean_episode_macro_px'}
    assert current==other and len(old['action'])==len(current['windows'])==142
    selected=[r for r in p['samples'] if r['spec']['split']=='validation']
    assert len(selected)==142
    for original,row,sample in zip(old['action'],current['windows'],selected,strict=True):
        spec=sample['spec'];key=f"episode{spec['episode_index']}:frame{spec['frame']}"
        assert original['key']==row['key']==key
        assert original['mae']==row['mae'] and original['first_four']==row['first_four']
        assert row['index']==sample['index'] and row['episode']==spec['episode_index']
        assert isinstance(row['action_fm'],float)
    assert old['action_mae']==current['action_mae'] and old['first_four']==current['first_four']
    assert probe.sha(p['common_validation'])==p['common_validation_sha256']
    return dict(old_source=p['common_validation'],old_sha256=probe.sha(p['common_validation']),
      old_recorded_metrics='142 per-window MAE and first-four error; action FM unavailable in that old file',
      actual_FM_reference=str(COMMON),actual_FM_reference_sha256=probe.sha(COMMON),
      independently_equal_common_reference=str(OTHER),other_sha256=probe.sha(OTHER),
      all142_keys_episodes_specs_old_MAE_first_four_exact=True,
      FM_scope='Same v18410000 full state before current paired training. These FM values were actually measured in the current common-initialization validation; never invented or read from old MAE.',
      model_or_teacher_or_sample_or_seed_or_metric_changed=False)


def prepare():
    assert not (HERE/'contract.json').exists()
    p=probe.checked();proof=reference_check(p)
    state=subprocess.check_output(['sacct','-X','-n','-P','-j','7293657',
        '-o','JobIDRaw,State,ExitCode,ElapsedRaw'],text=True)
    assert '7293657|FAILED|1:0|332' in state
    assert not (probe.BASE/'GPU_COMPLETED.json').exists() and not probe.ASSETS.exists()
    assert not (probe.BASE/'GPU_7293657/progress.jsonl').exists()
    (HERE/'original_failure').mkdir()
    for name in ('probe.py','fit.py','plan.json','gpu-7293657.log','submissions.json'):
        shutil.copyfile(probe.BASE/name,HERE/'original_failure'/name)
    (HERE/'original_failure/sacct.txt').write_text(state)
    probe.write(HERE/'CPU_reference_check.json',proof)
    sources=[Path(__file__),HERE/'GPU.sbatch',HERE/'CPU_reference_check.json',
       probe.BASE/'plan.json',probe.BASE/'probe.py',probe.BASE/'fit.py',COMMON,OTHER,
       Path(p['common_validation'])]
    contract=dict(utc=datetime.now(timezone.utc).isoformat(),old_GPU='7293657',failed_GPU_seconds=332,
      phase='after model restore/physical fixture, before any mean records',retained_policy_updates=0,
      new_rollouts=0,Shared_assets_written=0,original_plan=p['identity_sha256'],
      change='Only validation JSON reference schema adapter. Keep original files and 110 science sources immutable.',
      reference=proof,sources={str(f.relative_to(probe.ROOT)):probe.sha(f) for f in sources})
    contract['identity_sha256']=probe.digest(contract);probe.write(HERE/'contract.json',contract)
    print('ABSOLUTE_KV_REFERENCE_SCHEMA_CPU_VERIFIED',contract['identity_sha256'],flush=True)


def run():
    contract=probe.read(HERE/'contract.json')
    assert contract['identity_sha256']==probe.digest({k:v for k,v in contract.items() if k!='identity_sha256'})
    assert all(probe.sha(probe.ROOT/name)==h for name,h in contract['sources'].items())
    p=probe.checked();assert p['identity_sha256']==contract['original_plan']
    assert reference_check(p)==contract['reference']
    original_read=probe.read;original_write=probe.write
    old=Path(p['common_validation']).resolve()

    def schema(path):
        if Path(path).resolve()==old:
            assert probe.sha(path)==contract['reference']['old_sha256']
            assert probe.sha(COMMON)==contract['reference']['actual_FM_reference_sha256']
            return original_read(COMMON)
        return original_read(path)

    def provenance(path,value):
        if Path(path).name=='completed.json' and value.get('status')=='completed_frozen_clean_means_extraction':
            value=dict(value,reference_schema_recovery=contract['identity_sha256'],
                       action_FM_reference=contract['reference'],original_old_file_did_not_record_FM=True)
        return original_write(path,value)

    probe.write(HERE/('GPU_source_'+os.environ['SLURM_JOB_ID']+'.json'),dict(
       recovery_contract=contract['identity_sha256'],original_plan=p['identity_sha256'],
       validation_reference_correction=contract['reference']))
    with patch.object(probe,'read',schema),patch.object(probe,'write',provenance):
        probe.run()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','run'))
    {'prepare':prepare,'run':run}[parser.parse_args().stage]()
