"""Audit/report completed clean trials while formal Plus remains incomplete."""
from .common import *
from .report import csv_write
import statistics

def main():
 config=json.loads((ROOT/'formal_config_v3.json').read_text());protocol=json.loads((ROOT/'final_protocol_v3.json').read_text());gate=json.loads((ROOT/'formal_training_complete_v3.json').read_text())
 rows=[];cases=[];provenance=[];source_hashes={}
 for mode in config['methods']+['C0_reference']:
  for seed in ([0] if mode=='C0_reference' else config['training_seeds']):
   folder=BASE/'outputs/formal_evaluation'/mode/f'seed{seed}/attempt0';status=json.loads((folder/'status.json').read_text());contract=status['contract']
   assert contract['formal_config']==config['identity_sha256'] and contract['protocol_identity']==protocol['identity_sha256']
   for name,expected in contract['sources'].items():
    if name not in source_hashes:source_hashes[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    assert source_hashes[name]==expected
   if mode!='C0_reference':assert contract['checkpoint_sha256']==next(x['sha256'] for x in gate['models'] if x['mode']==mode and x['training_seed']==seed)
   clean=[r for r in status['results'] if r['suite_v3']=='clean'];assert len(clean)==60
   for i,(result,spec) in enumerate(zip(clean,protocol['clean'])):
    assert result['status']=='completed' and type(result['success']) is bool and result['reset_and_all_chunk_seeds_verified']
    assert (result['base_task_name'],result['init_state_id'])==(spec['base_task_name'],spec['init_state_id'])
    trial=folder/'clean'/f'case{i:03d}';reset=json.loads((trial/'reset.json').read_text());assert reset['counter']==reset['action_chunk_index']==reset['reference_cache_entries_after']==0 and reset['RNG_seed']==7
    trace=[json.loads(x) for x in (trial/'action_trace.jsonl').read_text().splitlines()];assert len(trace)==(result['steps']+7)//8
    assert all(x['chunk']==j and x['counter_before']==j and x['video_seed']==7+j and x['action_seed']==8+j and x['all_finite'] and x['shape']==[8,7] for j,x in enumerate(trace))
    assert (trial/'initial_sim_state.npy').exists()
    cases.append({'method':mode,'training_seed':seed if mode!='C0_reference' else '', 'base_task_name':spec['base_task_name'],'init_state_id':spec['init_state_id'],'split':'new_clean50' if spec['init_state_id']>=2 else 'exposed_paired_clean10','success':int(result['success']),'steps':result['steps'],'termination_reason':result['termination_reason'],'reset_and_trace_audited':True})
    provenance.append({'method':mode,'seed':seed,'clean_index':i,'files':{n:hashlib.sha256((trial/n).read_bytes()).hexdigest() for n in ['metadata.json','reset.json','action_trace.jsonl','initial_sim_state.npy']}})
   new=[r for r in clean if r['init_state_id']>=2];paired=[r for r in clean if r['init_state_id']==0];assert len(new)==50 and len(paired)==10
   rows.append({'method':mode,'training_seed':seed if mode!='C0_reference' else '', 'new_clean_successes':sum(r['success'] for r in new),'new_clean_episodes':50,'new_clean_rate':statistics.mean(r['success'] for r in new),'paired_clean_successes':sum(r['success'] for r in paired),'paired_clean_episodes':10,'Plus_success_rate':'','scope':'completed formal clean only; all89 Plus per model incomplete; no OOD conclusion'})
 summaries=[]
 for mode in config['methods']+['C0_reference']:
  own=[r for r in rows if r['method']==mode];summaries.append({'method':mode,'training_seeds':len(own),'new_clean_successes_by_seed':','.join(str(r['new_clean_successes']) for r in own),'new_clean_episodes_per_seed':50,'new_clean_mean_rate':statistics.mean(r['new_clean_rate'] for r in own),'new_clean_sample_SD':statistics.stdev(r['new_clean_rate'] for r in own) if len(own)>1 else '', 'paired_clean_successes_by_seed':','.join(str(r['paired_clean_successes']) for r in own),'Plus_success_rate':'','scope':own[0]['scope']})
 csv_write(ROOT/'formal_clean_only_by_case_v3.csv',cases);csv_write(ROOT/'formal_clean_only_by_seed_v3.csv',rows);csv_write(ROOT/'formal_clean_only_statistics_v3.csv',summaries)
 manifest=BASE/'evidence/before_asset_recovery_clean_manifest.json'
 if manifest.exists():assert json.loads(manifest.read_text())['trials']==provenance,'Previously complete clean evidence changed'
 else:write(manifest,{'created_UTC':utc(),'complete_clean_episodes':len(cases),'trials':provenance})
 write(BASE/'evidence/formal_clean_integrity.json',{'checked_UTC':utc(),'status':'passed','complete_clean_episodes':len(cases),'complete_new_initialization_episodes':sum(r['split']=='new_clean50' for r in cases),'all_trial_reset_chunk_seeds_audited':True,'checkpoint_and_source_contracts_match':True,'clean_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'Plus_not_imputed':True,'not_a_complete_formal_evaluation':True})
 print('Audited actual clean episodes:',len(cases));print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
