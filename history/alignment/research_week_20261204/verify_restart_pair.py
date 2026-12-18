"""Check paired recovery receipts against executed clean windows and on-disk weights."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent/'teacher_mean_alignment'
def read(path):
    return json.loads(Path(path).read_bytes())
def sha(path):
    with Path(path).open('rb') as stream:
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
        return h.hexdigest()

def audit(task_offset, teacher_offset):
    results={}
    for arm,offset in [('mean_task',task_offset),('mean_teacher',teacher_offset)]:
        marker=STUDY/(arm+'_resume.json')
        m=read(marker)
        assert m['end_update_offset']==offset and m['arm']==arm
        p=read(STUDY/'training_plans'/f'{arm}.json')
        assert p['identity_sha256']==m['plan']
        assert m['history'][-1]==m['segment'] and m['next_update_probe']['discarded']
        segment_path=Path(m['segment']['path'])
        assert sha(segment_path)==m['segment']['sha256']
        s=read(segment_path)
        assert s['end_update_offset']==offset and s['hot_restore_and_physical_action_exact'] and s['cold_previous_boundary_exact']
        assert s['coverage']['split']=='train' and s['coverage']['unique_windows']==offset and s['coverage']['unique_episodes']==308
        assert s['full_state_sha256']==m['full_state_sha256'] and s['bundle']['recovery']==m['checkpoint']
        checkpoint=Path(m['checkpoint']['path'])
        assert m['checkpoint']['exact_training_resume_available'] and checkpoint.stat().st_size==m['checkpoint']['bytes']
        assert sha(checkpoint)==m['checkpoint']['sha256']
        assert sha(s['updates_path'])==s['updates_sha256']
        n=s['begin_update_offset']
        with Path(s['updates_path']).open() as stream:
            for row in map(json.loads,stream):
                sp=p['schedule'][n];assert sp['window']['split']=='train'
                assert row['key']==sp['reference']['key'] and row['step']==10000+n+1
                assert (row['video'] is not None)==sp['future_video_all_valid']
                n+=1
        assert n==offset and s['retained_main_updates']==offset-s['begin_update_offset']
        after=segment_path.parent.parent/('GPU_'+m['job']+'_attempt_'+str(m['next_attempt']))
        proof=after/'cold_next_update_verified.json'
        v=read(proof)
        assert v['step']==10000+offset+1 and v['full_state_and_loss_record_exact']
        with (after/'updates.jsonl').open() as f: first=json.loads(f.readline())
        # The persistent trace appends wall time after checking exact optimizer state.
        step_seconds=first.pop('update_seconds')
        assert step_seconds>0
        assert first==m['next_update_probe']['record'] and first['key']==p['schedule'][offset]['reference']['key']
        assert read(marker)==m
        results[arm]=dict(new_updates=offset,global_step=10000+offset,episodes=308,
                          exact_first_update=first,checkpoint_sha256=m['checkpoint']['sha256'],
                          rolling_checkpoint_path_at_readback=str(checkpoint),full_state_sha256=m['full_state_sha256'],
                          next_full_state_sha256=m['next_update_probe']['full_state_sha256'],
                          source_segment=str(segment_path),segment_sha256=sha(segment_path),trace_sha256=s['updates_sha256'],
                          cold_receipt=str(proof),cold_receipt_sha256=sha(proof),per_task=s['coverage']['per_task'],
                          capacity=s['bundle']['capacity'])
    out=HERE/f'cold_after_20000_{task_offset}_{teacher_offset}.json'
    with out.open('x') as f:json.dump(dict(baseline_final_audit=read(STUDY/'mean_none_TRAINING_VERIFIED.json'),paired_restart=results),f,indent=2)
    print([(k,v['exact_first_update']['step']) for k,v in results.items()])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--task-offset',type=int,default=16000)
    parser.add_argument('--teacher-offset',type=int,default=14000)
    args=parser.parse_args()
    audit(args.task_offset,args.teacher_offset)
