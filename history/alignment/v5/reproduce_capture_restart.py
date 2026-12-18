"""Minimal CPU reproduction of the actual collector's restart flag error."""
from .common import *
import ast,tempfile,types
def main():
 tree=ast.parse((BASE/'closedloop.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FusionIntervention');namespace={};exec(compile(ast.Module(body=[cls],type_ignores=[]),'locked_v5_collector_AST','exec'),namespace)
 fake_fusion=types.SimpleNamespace(forward=lambda:None,output=types.SimpleNamespace(register_forward_hook=lambda fn:None));runtime=types.SimpleNamespace(model=types.SimpleNamespace(svam_fusion=fake_fusion));temp=Path(tempfile.mkdtemp(prefix='v5_capture_repro_',dir='/tmp'));path=temp/'bounded_fusion_tensors.pt';path.write_bytes(b'first native sample');first=sha(path);collector=namespace['FusionIntervention'](runtime,temp);assert path.exists() and collector.saved_tensor is False
 # The actual saved-tensor branch uses torch.save(..., same_path), which
 # overwrites an existing file. File bytes suffice to expose the naming error.
 if not collector.saved_tensor:path.write_bytes(b'first pending native sample on resume')
 second=sha(path);assert first!=second
 result={'status':'reproduced','created_UTC':utc(),'constructor_extracted_from_actual_locked_source':True,'source_sha256':sha(BASE/'closedloop.py'),'existing_capture_before_restart':True,'restart_saved_tensor_flag':collector.saved_tensor,'existing_file_overwritten_by_same_path_write':True,'GPU_or_model_forward_used':False,'affected_actual_artifact':'svam_cosmos first smoke raw/residual bounded tensor overwritten by first pending native capture at resume','unaffected':['all120 rollout outcomes/actions/videos/reset and RNG traces','all40 native fusion_precision.json records','all model checkpoints and v3/v4 evidence','policy inference computation and precision'],'fix':'On restart initialize saved_tensor from destination existence; include case/condition in tensor metadata; use immutable per-capture identifiers or no-overwrite writes. Apply in a new source namespace, not locked v5.'};write(BASE/'evidence/capture_restart_minimal_reproduction.json',result);print('Actual constructor restart overwrite bug reproduced without model execution')
if __name__=='__main__':main()
