"""Check the locked zero-update GPU result and summarize the measured gradients."""

from argparse import ArgumentParser
from math import isfinite
from statistics import median
import subprocess

from v33.common import now, sha, write

from .probe import BASE, checked, read


def audit(job):
    state = subprocess.check_output(
        ['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'], text=True
    )
    assert f'{job}|COMPLETED|0:0' in state.splitlines()
    plan = checked()
    path = BASE/f'GPU_{job}/completed.json'
    result = read(path)
    assert result['plan']==plan['identity_sha256'] and result['job']==job
    assert result['weights_unchanged'] and result['physical_action_parity']
    assert result['optimizer_updates']==result['new_rollouts']==result['plus_inputs']==0
    assert len(result['rows'])==len(plan['samples'])==10
    all_readers = []
    for ordinal,(row,sample) in enumerate(zip(result['rows'],plan['samples'],strict=True)):
        spec = sample['spec']
        assert (row['index'],row['task'],row['episode'],row['frame'])==(
            sample['index'],spec['task_index'],spec['episode_index'],spec['frame']
        )
        assert spec['split']=='train' and len(row['clip'])==4 and max(row['clip'])==row['frame']
        assert row['actual_action_fm_exact']
        assert all(isfinite(row[k]) and row[k]>0 for k in ('action_fm','joint_loss','bridge_gradient'))
        if ordinal in plan['full_video_gradient_ordinals']:
            assert isfinite(row['video_lora_gradient']) and row['video_lora_gradient']>0
        else:
            assert row['video_lora_gradient'] is None
        assert [r['reader'] for r in row['readers']]==plan['readers']
        for reader in row['readers']:
            assert all(isfinite(x) for x in reader.values())
            assert min(reader['action'],reader['alignment'],reader['ratio'])>0
            assert abs(reader['cosine'])<=1+1e-5 and reader['alignment_future']==0
            all_readers.append(reader)
    keys = ('action','alignment','ratio','cosine','action_future')
    summary = {key:dict(min=min(r[key] for r in all_readers),median=median(r[key] for r in all_readers),
                        max=max(r[key] for r in all_readers)) for key in keys}
    ratios = {reader:median(r['ratio'] for r in all_readers if r['reader']==reader) for reader in plan['readers']}
    output = BASE/'verified.json'
    assert not output.exists()
    write(output,dict(utc=now(),job=job,source=str(path),source_sha256=sha(path),plan=plan['identity_sha256'],
                      training_windows=len(result['rows']),action_reader_comparisons=len(all_readers),
                      video_lora_checks=len(plan['full_video_gradient_ordinals']),summary=summary,
                      median_ratio_by_reader=ratios,opposing_gradient_directions=sum(r['cosine']<0 for r in all_readers),
                      raw_gradients_without_loss_weights=True,optimizer_updates=0,new_rollouts=0,plus_inputs=0))
    print('PAIRED_VISUAL_TRAIN_GRAPH_VERIFIED',summary,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('job')
    audit(parser.parse_args().job)
