from .common import *
import torch
def main():
 torch.set_num_threads(4);verify();results=[]
 for mode in ['svam_cosmos','svam_structure_control']:
  root=BASE/'outputs/closedloop'/mode;paths=[root/'bounded_fusion_tensors.pt']
  if mode=='svam_cosmos':paths.insert(0,root/'smoke_evidence/bounded_fusion_tensors.pt')
  retained=root/'retained_before_infra_resume/task00_clean_native_fusion_tensors.pt'
  if retained.exists():paths.append(retained)
  for path in paths:
   saved=torch.load(path,map_location='cpu',weights_only=False);raw=saved['raw'].float();res=saved['true_residual'].float();actual=saved['actual_FP32_fused'];expected=raw+res;assert torch.equal(actual,expected),'CPU arithmetic does not reproduce saved FP32 add';before=raw.bfloat16().float();after=actual.bfloat16().float();effective=after-before;changed=after!=before;FP32changed=actual!=raw;observed=float(changed.float().mean());assert abs(observed-saved['metrics']['native_head_cast_changed_fraction'])<1e-6
   matches=[]
   for q in root.glob('*/*/native/fusion_precision.json'):
    if json.loads(q.read_text())==saved['metrics']:matches.append(str(q.relative_to(ROOT)))
   assert matches,'Bounded tensor case not found in real native metrics';a=raw.reshape(1,2,14,28,2048);r=res.reshape_as(a);e=effective.reshape_as(a);ch=changed.reshape_as(a);groups={}
   for ti,time in enumerate(['current','future']):
    for vi,view in enumerate(['external','wrist']):
     sl=(slice(None),ti,slice(None),slice(14*vi,14*(vi+1)),slice(None));groups[time+'_'+view]={'changed_fraction_at_native_head_cast':float(ch[sl].float().mean()),'raw_RMS':float(a[sl].square().mean().sqrt()),'true_residual_RMS':float(r[sl].square().mean().sqrt()),'effective_delta_RMS':float(e[sl].square().mean().sqrt())}
   results.append({'mode':mode,'tensor':str(path.relative_to(ROOT)),'tensor_sha256':sha(path),'matching_real_native_case_metrics':matches,'FP32_add_CPU_equals_saved_GPU':True,'head_cast_changed_elements':int(changed.sum()),'elements':changed.numel(),'head_cast_changed_fraction':observed,'FP32_changed_elements_lost_at_head_cast':int((FP32changed&~changed).sum()),'true_residual_RMS':float(res.square().mean().sqrt()),'effective_delta_RMS':float(effective.square().mean().sqrt()),'quantization_error_RMS':float((effective-res).square().mean().sqrt()),'effective_delta_cosine_to_true_residual':float(torch.nn.functional.cosine_similarity(effective.flatten(),res.flatten(),dim=0)),'token_groups':groups,'scope':'whole learned fusion versus raw video; not attribution to predicted-future branch; no alternate precision policy was executed'})
 write(BASE/'evidence/precision_CPU_reproduction.json',{'status':'completed','created_UTC':utc(),'checks':results,'unique_tensor_payloads':len({r['tensor_sha256'] for r in results}),'provenance_correction':'evidence/capture_restart_fix_plan.md: smoke_evidence is a late duplicate of task01_clean; original task00 raw tensor unavailable, all original per-case statistics/actions/videos preserved','model_forwards':0,'GPU_use':0});verify();print('Saved FP32 addition and native BF16 representability reproduced on CPU',len(results),'checks; unique payloads',len({r['tensor_sha256'] for r in results}))
if __name__=='__main__':main()
