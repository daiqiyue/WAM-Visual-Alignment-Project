"""Lock checkpoint choices using fixed held-out action losses, never OOD results."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
MODES=['continued_baseline','frozen_video_baseline','svam_cosmos','svam_structure_control','robustwam_cosmos','agra_cosmos']


def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def read_selection_lock(path):
    value=json.loads(Path(path).read_text());body={k:v for k,v in value.items() if k!='identity_sha256'}
    assert value['identity_sha256']==identity(body),'Selection lock was modified'
    protocol=json.loads((ROOT/'alignment/formal_protocol.json').read_text())
    assert value['formal_protocol_identity']==protocol['identity_sha256']
    assert protocol['identity_sha256']==identity({k:v for k,v in protocol.items() if k!='identity_sha256'})
    assert value['C0']==json.loads((ROOT/'alignment/configs/C0.json').read_text())['identity_sha256']
    for file,digest in value.get('inference_source_sha256',{}).items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest,'Frozen inference code changed: '+file
    return value


def verify_selected_checkpoint(path,mode,seed):
    value=read_selection_lock(path);row=next(r for r in value['selected'] if r['mode']==mode and r['seed']==seed)
    source=ROOT/row['source'];checkpoint=source/'latest.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==row['checkpoint_sha256'],'Selected checkpoint changed'
    assert json.loads((source/'status.json').read_text())['status']=='completed'
    return source


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='alignment/checkpoint_selection.json');args=p.parse_args()
    dest=ROOT/args.output
    assert not dest.exists(),'Immutable selection already exists; do not reselect after formal tests'
    protocol=json.loads((ROOT/'alignment/formal_protocol.json').read_text())
    assert not list((ROOT/'alignment/outputs/evaluation').glob('*/seed*/formal_v2/*/status.json')),'Formal evaluation already started'
    candidates=[];selected=[];sample_keys=None
    for mode in MODES:
        totals={}
        for label in protocol['checkpoint_candidates']:
            losses=[]
            for seed in protocol['training_seeds']:
                source=ROOT/'alignment/outputs'/mode/f'seed{seed}'/label
                status=json.loads((source/'status.json').read_text());assert status['status']=='completed',str(source)
                # Historical seed0 100-step training validation was unpaired;
                # the later evaluator recomputed it with fixed seed900.
                val=source/'validation.json'
                if seed==0 and label=='v2_optimization100':
                    val=ROOT/'alignment/outputs/evaluation'/mode/label/'clean/post_training_validation.json'
                validation=json.loads(val.read_text());keys=[r['sample'] for r in validation['samples']]
                if sample_keys is None:sample_keys=keys
                assert keys==sample_keys,'Validation window mismatch'
                loss=validation['mean_action_loss'];assert 0<=loss<1e6
                losses.append(loss)
                candidates.append({'mode':mode,'seed':seed,'label':label,'validation_action_loss':loss,'source':str(source.relative_to(ROOT)),'validation_source':str(val.relative_to(ROOT))})
            totals[label]=sum(losses)/len(losses)
        chosen=min(protocol['checkpoint_candidates'],key=lambda label:totals[label])
        for row in candidates:
            if row['mode']==mode and row['label']==chosen:
                checkpoint=ROOT/row['source']/'latest.pt'
                selected.append({**row,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'checkpoint_bytes':checkpoint.stat().st_size,'selection_mean_across_seeds':totals[chosen]})
    inference=[ROOT/'alignment/scripts'/n for n in ['evaluate_clean.py','evaluate_plus.py','train_svam.py','train_baseline.py','stage_robot.py','simulator_logging.py']]
    inference+=list((ROOT/'alignment/src').glob('*.py'))+[ROOT/'phase1/scripts/run_diagnostic.py',ROOT/'phase1/wrappers/models.py',ROOT/'alignment/recording_policy.json']
    value={'created_UTC':datetime.now(timezone.utc).isoformat(),'C0':json.loads((ROOT/'alignment/configs/C0.json').read_text())['identity_sha256'],
           'formal_protocol_identity':protocol['identity_sha256'],'criterion':'lowest mean fixed seed900 action FM loss across training seeds; tie favors earlier candidate',
           'inference_source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inference},
           'no_formal_ood_read':True,'validation_sample_keys':sample_keys,'candidates':candidates,'selected':selected}
    value['identity_sha256']=identity(value);dest.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({'identity':value['identity_sha256'],'selected':[{k:r[k] for k in ['mode','seed','label','validation_action_loss']} for r in selected]},indent=2))


if __name__=='__main__':main()
