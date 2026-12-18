"""Pin an actual rolling checkpoint before replacement, verify it on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path

BASE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['augmentation_only','memory_consistency'],required=True)
    parser.add_argument('--pin-only',action='store_true',help='Create the immutable link without importing torch; verify its payload on a CPU node later')
    args=parser.parse_args()
    out=BASE/'outputs/full_data2000_attempt0'/args.mode/'seed0'
    state=json.loads((out/'status.json').read_text())
    assert (out/'validation_01000.json').exists()
    source=(out/'latest.pt').resolve();target=source.with_name('step_01000_validation_locked.pt')
    if not target.exists():
        assert 1000<=state['updates_completed']<1250,'Only capture the actual1000-step save window'
        assert source.stat().st_mtime_ns>(out/'validation_01000.json').stat().st_mtime_ns, \
            'Midpoint validation exists but the following checkpoint save is not committed yet'
        os.link(source,target)
    alias=out/target.name
    if alias.is_symlink():assert alias.resolve()==target
    else:assert not alias.exists();alias.symlink_to(target)
    if args.pin_only:
        result=dict(status='pinned',mode=args.mode,path=str(alias),shared_path=str(target),
                    payload_verification='separate CPU step',new_GPU_computation=False)
        (BASE/f'evidence/midpoint_pin_{args.mode}.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result));return
    # CPU remapping does not execute a model or CUDA operation.
    import torch
    torch.set_num_threads(1)
    payload=torch.load(target,map_location='cpu',weights_only=False)
    assert payload['step']==1000 and payload['initialization']['mode']==args.mode
    assert payload['initialization']['seed']==0
    result=dict(status='completed_CPU_verified',mode=args.mode,step=payload['step'],
        path=str(alias),shared_path=str(target),bytes=target.stat().st_size,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        validation_source=str(out/'validation_01000.json'),
        new_rollouts=0,new_GPU_computation=False,checkpoint_selection='still locked final2000; midpoint kept for diagnostics only')
    (BASE/f'evidence/midpoint_checkpoint_{args.mode}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
