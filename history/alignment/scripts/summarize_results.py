"""Generate review tables from completed evidence; pending cells stay empty."""
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[2]


def read(path):return json.loads(path.read_text()) if path.exists() else {}


def main():
    rows=[]
    modes=['released','C0_interface','C0_lora_interface','continued_baseline','frozen_video_baseline','svam_structure_control','svam_cosmos','robustwam_cosmos','agra_cosmos']
    specifications=[(protocol,mode,seed) for protocol in ['v1','v2_optimization100','v2_pilot1000'] for mode in modes for seed in ([0] if protocol=='v1' or mode in ['released','C0_interface','C0_lora_interface'] else [0,1,2])]
    for protocol,mode,seed in specifications:
        if protocol=='v1' and mode in ['C0_lora_interface','robustwam_cosmos','agra_cosmos']:continue
        if protocol!='v1' and mode in ['released','C0_interface']:continue
        if protocol=='v2_pilot1000' and mode=='C0_lora_interface':continue
        training=ROOT/'alignment/outputs'/mode/f'seed{seed}'
        if protocol=='v1' and mode in ['continued_baseline','frozen_video_baseline']:training=training/'optimization100'
        elif protocol!='v1':training=training/protocol
        evaluation=ROOT/'alignment/outputs/evaluation'/mode
        if protocol!='v1' and mode!='C0_lora_interface':evaluation=evaluation/protocol
        train=read(training/'status.json');clean=read(evaluation/'clean/status.json');dev=read(evaluation/'plus_dev/status.json')
        fixed_validation=read(evaluation/'clean/post_training_validation.json') if seed==0 and protocol!='v2_pilot1000' else read(training/'validation.json')
        if seed!=0:clean={};dev={}
        audit=read(training/'method_parameter_audit.json') or read(training/'action_parameter_audit.json') or read(training/'parameter_audit.json')
        row={'protocol':protocol,'method':mode,'seed':seed,'training_status':train.get('status','not_applicable' if mode in ['released','C0_interface','C0_lora_interface'] else 'not_run'),
             'updates':train.get('updates_completed',train.get('action_updates',0 if mode in ['released','C0_interface','C0_lora_interface'] else '')),'checkpoint_bytes':train.get('checkpoint_bytes',''),
             'validation_loss_seed900':fixed_validation.get('mean_action_loss',''),
             'trainable_parameters':audit.get('trainable',audit.get('trainable_parameters','')),
             'clean_status':clean.get('status','not_run'),'clean_successes':clean.get('successes','') if clean.get('status')=='completed' else '',
             'clean_completed':clean.get('completed',''),'clean_planned':clean.get('planned',''),
             'dev_status':dev.get('status','not_run'),'dev_successes':dev.get('successes','') if dev.get('status')=='completed' else '',
             'dev_completed':dev.get('completed',''),'dev_planned':dev.get('planned',''),
             'dev_scope':f"predeclared first {dev.get('planned','')} Long dev variants; not full Long",
             'formal_OOD_successes':'','formal_OOD_completed':'',
             'online_current_teachers':mode.startswith('svam_')}
        for category,short in [('Light Conditions','light'),('Background Textures','background'),('Sensor Noise','noise')]:
            result=[r for r in dev.get('results',[]) if r.get('category')==category and r.get('status')=='completed']
            row[f'dev_{short}_successes']=sum(int(r['success']) for r in result) if result else ''
            row[f'dev_{short}_completed']=len(result) if result else ''
        update_file=training/('action_updates.jsonl' if mode.startswith('svam_') else 'updates.jsonl')
        if update_file.exists():
            updates={}
            for line in update_file.read_text().splitlines():
                r=json.loads(line);updates[r['step']]=r
            values=list(updates.values())
            row['recorded_update_seconds']=sum(r['seconds'] for r in values)
            row['median_update_seconds']=statistics.median(r['seconds'] for r in values)
            row['update_peak_allocated_bytes']=max(r.get('peak_allocated_bytes',0) for r in values)
        rows.append(row)
    from summarize_formal import summarize
    formal_lines=summarize()
    if (ROOT/'alignment/formal_results.csv').exists():
        with (ROOT/'alignment/formal_results.csv').open() as f:formal=list(csv.DictReader(f))
        for result in formal:
            seed=int(result['training_seed'] or 0)
            original=next((r for r in rows if r['method']==result['method'] and r['seed']==seed and r['protocol']==result['checkpoint_label']),{})
            rows.append({**original,'protocol':'formal_v2','method':result['method'],'seed':seed,
                         'training_status':original.get('training_status','not_applicable' if result['checkpoint_label']=='C0' else 'not_run'),
                         'updates':original.get('updates',0 if result['checkpoint_label']=='C0' else ''),
                         'action_training_budget':1000 if result['training_seed']!='' else 0,
                         'clean_status':result['clean_status'],'clean_successes':result['clean_successes'],'clean_completed':result['clean_completed'],
                         'clean_planned':result['clean_planned'],'formal_OOD_status':result['plus_status'],
                         'formal_OOD_successes':result['plus_successes'],'formal_OOD_completed':result['plus_completed'],
                         'formal_clean_scope':result['clean_scope'],'formal_ood_scope':result['plus_scope'],
                         'selected_checkpoint':result['checkpoint_label']})
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/'alignment/results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    with (ROOT/'alignment/runs.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    from write_report import write_report
    write_report(rows,formal_lines)
    print('Wrote',len(rows),'training/evaluation evidence rows; formal results are completed-only')


if __name__=='__main__':main()
