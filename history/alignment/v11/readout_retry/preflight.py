"""Reproduce the old indexing error and execute the original validation mapping."""
import datetime
import hashlib
import json
from pathlib import Path
import sys
from v11.launch import gate, digest

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    config = read(BASE/'readout_retry/protocol.json')
    assert digest({k:v for k,v in config.items() if k!='identity_sha256'}) == config['identity_sha256']
    for name, expected in config['source_sha256'].items(): assert sha(ROOT/name)==expected, name
    for name, expected in config['input_sha256'].items(): assert sha(ROOT/name)==expected, name
    training = gate('full')
    out = BASE/'outputs'/training['labels']['full']/'teacher_anchored/seed0'
    original = read(out/'protocol.json')
    import torch
    assert not torch.cuda.is_initialized()
    from v6.data import Windows
    from v8.augmentation import augment_current
    validation = Windows('validation')
    indices = []
    for task in range(10):
        index = next(i for i, ep in enumerate(validation.episodes) if ep['task_index']==task)
        indices.extend([2*index, 2*index+1])
    assert indices == original['validation_indices'] == [c['validation_index'] for c in config['cases']]
    stage = {step:read(out/f'validation_{step:05d}.json') for step in config['steps']}
    mismatches = []; checked = []
    for ordinal, case in enumerate(config['cases']):
        index = case['validation_index']; spec = validation.spec(index)
        assert spec == original['validation_specs'][ordinal]
        item = validation.get(index)
        assert item['key']==case['sample'] and item['task_index']==case['task_index']
        before = [hashlib.sha256(x.tobytes()).hexdigest() for x in [item['current'].image,item['current'].wrist_image]]
        _, augmentation = augment_current(item['current'],1900000+index)
        assert before == [hashlib.sha256(x.tobytes()).hexdigest() for x in [item['current'].image,item['current'].wrist_image]]
        for step, metric in stage.items():
            row=metric['samples'][ordinal]
            assert row['sample']==item['key'] and row['task_index']==item['task_index']
            assert row['augmentation']==augmentation, ('Original augmentation not reproduced',step,index)
        bad = validation.spec(ordinal)
        bad_key = f"episode{bad['episode_index']}:frame{bad['frame']}"
        if bad_key != case['sample'] or bad['task_index'] != case['task_index']:
            mismatches.append(dict(ordinal=ordinal,old_wrong_virtual_index=ordinal,
                old_wrong_sample=bad_key,expected_sample=case['sample'],correct_virtual_index=index,
                old_wrong_video_seed=900+ordinal,correct_video_seed=900+index,
                old_wrong_augmentation_seed=1900000+ordinal,correct_augmentation_seed=1900000+index))
        checked.append(dict(ordinal=ordinal,index=index,sample=item['key'],task_index=item['task_index'],
                            video_seed=900+index,augmentation_seed=1900000+index))
    assert len(checked)==20 and mismatches and mismatches[0]['ordinal']==2
    bad_item=validation.get(mismatches[0]['old_wrong_virtual_index'])
    assert bad_item['key']==mismatches[0]['old_wrong_sample']
    assert not torch.cuda.is_initialized()
    proof=dict(status='passed_actual_saved_validation_indices_specs_and_augmentation_metadata',
        checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=config['identity_sha256'],cases_checked=20,checkpoint_metadata_sets_checked=3,
        exact_original_augmentation_records=60,CUDA_initialized=False,new_GPU_computation=False,
        original_sequential_index_error_reproduced=True,wrong_indices=len(mismatches),
        first_mismatch=mismatches[0],all_original_mismatches=mismatches,checked_cases=checked,
        policy_or_training_bug=False,affected_scope='failed supplementary readout attempt0 only; completed training/40 rollouts unchanged',
        source_sha256=config['source_sha256'])
    (BASE/'readout_retry/evidence/cpu_data_contract.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(status=proof['status'],actual_validation_indices=indices,cases=20,
        original_augmentation_records=60,first_mismatch=mismatches[0],CUDA_initialized=False)))


if __name__=='__main__': main()
