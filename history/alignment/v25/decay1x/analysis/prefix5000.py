"""CPU-only full retained input/coverage comparison, never load or update a model."""
import json
import os
from pathlib import Path
from datetime import datetime,timezone
from v25.decay1x.common import ROOT,HERE as BASE,read,sha
from v25.decay1x.evaluation.common import admitted_model


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SLURM_JOB_ID')
    model=admitted_model();new=Path(model['checkpoint']).parent
    paths={'decay':new,
           'background_aug':ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_aug/seed0',
           'uniform_memory':ROOT/'alignment/v21/outputs/optical_background5000_attempt0/native_official_memory/seed0',
           'DANN_fixed0p1':ROOT/'alignment/v25/outputs/adversarial5000_attempt0/domain_adversarial/seed0'}
    values={key:[json.loads(s) for s in (path/'updates.jsonl').read_text().splitlines()] for key,path in paths.items()}
    for rows in values.values():assert [r['step'] for r in rows]==list(range(1,5001))
    for key,rows in values.items():
        for a,b in zip(values['decay'],rows):
            assert all(a[field]==b[field] for field in ['step','sample','task_index','episode_index','augmentation']), (key,a['step'])
            assert (a['video_loss'] is None)==(b['video_loss'] is None)
    references={key:read(path/'validation_05000.json') for key,path in paths.items()}
    for d in references.values():
        assert d['windows']==20 and d['episodes']==10
        assert [(r['sample'],r['task_index']) for r in d['samples']]==[(r['sample'],r['task_index']) for r in references['decay']['samples']]
    fields=['mean_action_loss','mean_background_action_loss','mean_official_optical_action_loss','mean_video_loss']
    contrasts=[dict(reference=key,metric=field,decay=references['decay'][field],reference_value=d[field],
                    relative_percent=100*(references['decay'][field]/d[field]-1))
               for key,d in references.items() if key!='decay' for field in fields]
    rows=values['decay'];metadata=[r['augmentation'] for r in rows]
    result=dict(state='completed_actual5000_input_and_endpoint_CPU_audit',passed=True,
        CPU_job=os.environ['SLURM_JOB_ID'],checked_UTC=datetime.now(timezone.utc).isoformat(),
        checkpoint_sha256=model['sha256'],retained_updates=5000,training_seed=0,
        compared_input_fields=['step','sample','task_index','episode_index','augmentation','video_loss_availability'],
        all5000_inputs_exact_against=list(paths)[1:],
        training_episode_coverage=len({(r['task_index'],r['episode_index']) for r in rows}),
        training_window_coverage=len({r['sample'] for r in rows}),
        background_updates=sum(m['branch']=='native_support_surface_background' for m in metadata),
        optical_updates=sum(m['branch']!='native_support_surface_background' for m in metadata),
        endpoint_common_contrasts=contrasts,
        input_files_sha256={str(path/name):sha(path/name) for path in paths.values() for name in ['updates.jsonl','validation_05000.json']},
        source_code_sha256=sha(Path(__file__)),new_GPU_jobs=0,new_training_updates=0,new_rollouts=0,
        limits='Same retained data, augmentation metadata and video availability, not an all-parameter parity claim between trained methods. Correlated windows are not independent control trials. Offline losses do not prove OOD benefit.',
        formal_or_reserved=False,goal_achieved=False)
    with (Path(__file__).parent/'evidence/full5000_input_audit.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='input_files_sha256'},indent=2),flush=True)


if __name__=='__main__':main()
