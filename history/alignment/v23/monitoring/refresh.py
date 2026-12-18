"""Read only our ledgers/sacct and completed artifacts; never submit a job."""
import datetime
import json
from pathlib import Path
import subprocess
from v23.common import HERE, ROOT, MODE, read, sha

def main():
    jobs={}
    def collect(value,trail):
        if isinstance(value,dict):
            for k,v in value.items():
                if isinstance(v,str) and v.isdigit() and (k.startswith(('GPU','CPU')) or trail.endswith('/jobs')):jobs[trail+'/'+k]=v
                elif isinstance(v,dict):collect(v,trail+'/'+k)
    for name in ['smoke_jobs.json','full_jobs.json','evaluation/queue.json','evaluation/jobs.json',
                 'validation71/queue.json','validation71/jobs.json','analysis/queue.json',
                 'analysis/control_jobs.json','analysis/validation_jobs.json','monitoring/final_curves_submission.json',
                 'diagnostics/history_matrix/job.json','monitoring/curves_submission_500.json',
                 'monitoring/curves_submission_1000.json','diagnostics/gradient_contract/jobs.json',
                 'diagnostics/gradient_contract/plots/jobs.json','monitoring/curves_submission_2000.json',
                 'diagnostics/gradient_contract/memory_energy/jobs.json','monitoring/curves_submission_3500.json',
                 'monitoring/validation142_layout_revision1/job.json']:
        p=HERE/name
        if p.exists():collect(read(p),name)
    ids=sorted(set(jobs.values()));states={}
    if ids:
        raw=subprocess.check_output(['sacct','-n','-P','-j',','.join(ids),'--format=JobID,State,ElapsedRaw,ExitCode'],text=True)
        for line in raw.splitlines():
            f=line.split('|')
            if f[0] in ids:states[f[0]]=dict(state=f[1],elapsed_seconds=int(f[2]),exit_code=f[3])
    plan=read(HERE/'plan.json') if (HERE/'plan.json').exists() else None
    admissions={}
    for name in ['CPU_qualification.json','smoke_admission.json','full_admission.json']:
        p=HERE/name
        if p.exists():
            d=read(p);admissions[name]=bool(d['passed'] and states.get(d['CPU_job'],{}).get('state')=='COMPLETED')
    phases={}
    if plan:
        for phase,label in plan['labels'].items():
            directory=HERE/'outputs'/label/MODE/'seed0';p=directory/'status.json'
            if p.exists():
                d=read(p);updates=directory/'updates.jsonl';text=updates.read_text() if updates.exists() else ''
                lines=text.splitlines() if text.endswith('\n') else text.splitlines()[:-1]
                phases[phase]=dict(status=d['status'],GPU_job=d['job_id'],actual_logged_updates=len(lines),
                    planned_updates=plan['updates'][phase],resume_test=d.get('resume_test'),
                    native_inference_exact=d.get('inference_exact_repeat'),error=d.get('error'))
    state='CPU_preflight_running_or_queued'
    if admissions.get('CPU_qualification.json'):state='smoke_running_or_queued'
    if admissions.get('smoke_admission.json'):state='smoke_completed_admitted_full_not_submitted'
    if (HERE/'full_jobs.json').exists():state='full5000_running_or_queued'
    if admissions.get('full_admission.json'):state='full5000_completed_admitted_development_not_run'
    result_path=HERE/'evaluation/summary.json'
    result=read(result_path) if result_path.exists() else None
    result_completed=bool(result and states.get(result['CPU_job'],{}).get('state')=='COMPLETED')
    val_path=HERE/'validation71/admission.json'
    validation=read(val_path) if val_path.exists() else None
    val_completed=bool(validation and validation['passed'] and states.get(validation['CPU_job'],{}).get('state')=='COMPLETED')
    history_path=HERE/'diagnostics/history_matrix/summary.json'
    history=read(history_path) if history_path.exists() else None
    history_completed=bool(history and states.get(history['CPU_job'],{}).get('state')=='COMPLETED' and
        (HERE/'diagnostics/history_matrix/AI_image_review.json').exists())
    milestone_path=HERE/'monitoring/milestone00500.json'
    milestone=read(milestone_path) if milestone_path.exists() else None
    curve_path=HERE/'monitoring/curves_CPU_6928972/summary.json'
    curve=read(curve_path) if curve_path.exists() else None
    curve_completed=bool(curve and states.get(curve['CPU_job'],{}).get('state')=='COMPLETED' and
        (curve_path.parent/'AI_image_review.json').exists())
    newer_curve_path=HERE/'monitoring/curves_CPU_6929491/summary.json'
    newer_curve=read(newer_curve_path) if newer_curve_path.exists() else None
    newer_curve_completed=bool(newer_curve and states.get(newer_curve['CPU_job'],{}).get('state')=='COMPLETED' and
        (newer_curve_path.parent/'AI_image_review.json').exists())
    curve2000_path=HERE/'monitoring/curves_CPU_6930198/summary.json'
    curve2000=read(curve2000_path) if curve2000_path.exists() else None
    curve2000_completed=bool(curve2000 and states.get(curve2000['CPU_job'],{}).get('state')=='COMPLETED' and
        (curve2000_path.parent/'AI_image_review.json').exists())
    curve3500_path=HERE/'monitoring/curves_CPU_6930915/summary.json'
    curve3500=read(curve3500_path) if curve3500_path.exists() else None
    curve3500_completed=bool(curve3500 and states.get(curve3500['CPU_job'],{}).get('state')=='COMPLETED' and
        (curve3500_path.parent/'AI_image_review.json').exists())
    final_curve_path=HERE/'monitoring/curves_CPU_6928518/summary.json'
    final_curve=read(final_curve_path) if final_curve_path.exists() else None
    final_curve_completed=bool(final_curve and final_curve['equal_step_validation_budget']==5000 and
        states.get(final_curve['CPU_job'],{}).get('state')=='COMPLETED' and
        (final_curve_path.parent/'AI_image_review.json').exists())
    energy_path=HERE/'diagnostics/gradient_contract/memory_energy/historical_result.json'
    energy=read(energy_path) if energy_path.exists() else None
    energy_completed=bool(energy and states.get(energy['CPU_job'],{}).get('state')=='COMPLETED' and
        (energy_path.parent/'AI_historical_image_review.json').exists())
    combined_energy_path=HERE/'diagnostics/gradient_contract/memory_energy/combined_result.json'
    combined_energy=read(combined_energy_path) if combined_energy_path.exists() else None
    combined_energy_completed=bool(combined_energy and states.get(combined_energy['CPU_job'],{}).get('state')=='COMPLETED' and
        (combined_energy_path.parent/'AI_combined_image_review.json').exists())
    control_plot_path=HERE/'analysis/control_plots.json'
    control_plot=read(control_plot_path) if control_plot_path.exists() else None
    control_plots_completed=bool(control_plot and states.get(control_plot['CPU_job'],{}).get('state')=='COMPLETED' and
        (HERE/'analysis/AI_control_plot_review.json').exists() and result_completed and
        control_plot['source_summary_sha256']==sha(result_path))
    layout_path=HERE/'monitoring/validation142_layout_revision1/completed.json'
    layout=read(layout_path) if layout_path.exists() else None
    corrected_validation_plots_completed=bool(layout and layout['passed'] and layout['every_endpoint_and_contrast_CSV_byte_exact'] and
        states.get(layout['CPU_job'],{}).get('state')=='COMPLETED' and (layout_path.parent/'AI_image_review.json').exists())
    frame_path=HERE/'analysis/AI_frame_review.json'
    frame=read(frame_path) if frame_path.exists() else None
    all40_frames_completed=bool(frame and frame['reviewed_cases']==40 and frame['all40_image_hashes_exact'] and
        states.get(frame['CPU_extraction'],{}).get('state')=='COMPLETED' and result_completed and
        frame['source_control_summary_sha256']==sha(result_path) and
        frame['source_video_manifest_sha256']==sha(HERE/'analysis/videos_summary.json'))
    gradient={}
    for phase in ['historical','balanced']:
        directory=HERE/'diagnostics/gradient_contract/outputs'/phase/'attempt0'
        status_path=directory/'status.json'
        if status_path.exists():
            value=read(status_path)
            gradient[phase]=dict(state=value['state'],producer_state=value['state'],GPU_job=value['GPU_job'],windows_completed=value['windows_completed'],
                models_completed=value['models_completed'],optimizer_updates=value['optimizer_updates'],new_rollouts=value['new_rollouts'])
            admission_path=directory/'admission.json'
            if admission_path.exists():
                proof=read(admission_path)
                gradient[phase]['CPU_admitted']=bool(proof['passed'] and states.get(proof['CPU_job'],{}).get('state')=='COMPLETED')
                gradient[phase]['actual_completed_GPU_seconds']=proof['allocated_GPU_seconds']
                if gradient[phase]['CPU_admitted']:
                    gradient[phase]['state']='completed_CPU_admitted_readonly_gradient_diagnostic'
            if phase=='historical':
                plots_path=HERE/'diagnostics/gradient_contract/plots/historical_plots.json'
                review_path=HERE/'diagnostics/gradient_contract/plots/AI_historical_image_review.json'
                if plots_path.exists():
                    plot=read(plots_path)
                    gradient[phase]['plots_CPU_completed_and_AI_viewed']=bool(review_path.exists() and states.get(plot['CPU_job'],{}).get('state')=='COMPLETED')
                    gradient[phase]['findings']=str(HERE/'diagnostics/gradient_contract/historical_findings.md')
            elif phase=='balanced':
                plots_path=HERE/'diagnostics/gradient_contract/plots/combined_plots.json'
                review_path=HERE/'diagnostics/gradient_contract/plots/AI_combined_image_review.json'
                if plots_path.exists():
                    plot=read(plots_path)
                    gradient[phase]['combined_plots_CPU_completed_and_AI_viewed']=bool(review_path.exists() and states.get(plot['CPU_job'],{}).get('state')=='COMPLETED')
                    gradient[phase]['combined_findings']=str(HERE/'diagnostics/gradient_contract/combined_findings.md')
    if (HERE/'evaluation/jobs.json').exists():state='development40_submitted_not_completed'
    if result_completed:state='development40_completed_strict_CPU_admitted'
    if (result_completed and val_completed and final_curve_completed and control_plots_completed and corrected_validation_plots_completed and
        all40_frames_completed and combined_energy_completed and gradient.get('balanced',{}).get('CPU_admitted') and
        gradient.get('balanced',{}).get('combined_plots_CPU_completed_and_AI_viewed') and
        (HERE/'completed_findings.md').exists() and not result['replication_priority']):
        state='completed_v23_negative_all_required_evidence_reviewed'
    if any(v['state'] in ['FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','DEPENDENCY'] for v in states.values()):state='failure_requires_inspection_preserve_all_artifacts'
    result=dict(state=state,checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=jobs,
        observed_own_jobs=states,admissions=admissions,training_phases=phases,
        plan_sha256=plan['identity_sha256'] if plan else None,
        method='Only normalize gradient importance separately by two latent times',
        previous_v22='completed; clean10/10, OOD20/30; vs uniform23/30 negative; no expansion',
        checkpoint_and_assets='Shared course storage; code/small logs/reports personal',
        GPU_hours_soft_cap=None,actual_Slurm_limits_required=True,
        development40_completed_CPU_admitted=result_completed,
        control_plots_CPU_completed_and_AI_viewed=control_plots_completed,
        corrected142_plots_CPU_completed_and_AI_viewed=corrected_validation_plots_completed,
        all40_unfiltered_contact_sheets_CPU_completed_and_AI_viewed=all40_frames_completed,
        new_success_rate=[r for r in result['summary'] if r['setting']=='balanced_memory'] if result_completed else None,
        validation142_completed_CPU_admitted=val_completed,
        historical360_CPU_diagnostic_completed_and_AI_viewed=history_completed,
        historical360_report=str(HERE/'diagnostics/history_matrix/report.md') if history_completed else None,
        actual500_validation_and_coverage=str(milestone_path) if milestone else None,
        actual_partial500_curve_CPU_completed_and_AI_viewed=curve_completed,
        partial500_curve_report=str(HERE/'monitoring/learning_progress_snapshot_00500.md') if curve_completed else None,
        actual1000_validation_and_coverage=str(HERE/'monitoring/milestone01000.json') if (HERE/'monitoring/milestone01000.json').exists() else None,
        actual_partial1000_curve_CPU_completed_and_AI_viewed=newer_curve_completed,
        partial1000_curve_report=str(HERE/'monitoring/learning_progress_snapshot_01000.md') if newer_curve_completed else None,
        actual2000_validation_and_all_qualified_window_coverage=str(HERE/'monitoring/milestone02000.json') if (HERE/'monitoring/milestone02000.json').exists() else None,
        actual_partial2000_curve_CPU_completed_and_AI_viewed=curve2000_completed,
        partial2000_curve_report=str(HERE/'monitoring/learning_progress_snapshot_02000.md') if curve2000_completed else None,
        actual2500_validation_and_prefix_audit=str(HERE/'monitoring/milestone02500.json') if (HERE/'monitoring/milestone02500.json').exists() else None,
        actual3500_validation_and_prefix_audit=str(HERE/'monitoring/milestone03500.json') if (HERE/'monitoring/milestone03500.json').exists() else None,
        actual_partial3500_curve_CPU_completed_and_AI_viewed=curve3500_completed,
        partial3500_curve_report=str(HERE/'monitoring/learning_progress_snapshot_03500.md') if curve3500_completed else None,
        actual5000_validation_and_full_prefix_audit=str(HERE/'monitoring/milestone05000.json') if (HERE/'monitoring/milestone05000.json').exists() else None,
        actual_complete5000_curve_CPU_completed_and_AI_viewed=final_curve_completed,
        complete5000_training_report=str(HERE/'training5000_findings.md') if admissions.get('full_admission.json') else None,
        latest_learning_progress=str(HERE/'learning_progress.md'),
        historical_memory_energy_CPU_derivation_completed_and_AI_viewed=energy_completed,
        historical_memory_energy_limits='Post-hoc concatenated actor-memory squared-gradient fraction; not parameter updates or future information',
        combined_memory_energy_CPU_completed_and_AI_viewed=combined_energy_completed,
        combined_readonly_gradient_findings=str(HERE/'diagnostics/gradient_contract/combined_findings.md') if combined_energy_completed else None,
        readonly_gradient_diagnostics=gradient,
        formal_or_reserved_used=False,goal_achieved=False)
    (HERE/'current_state.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
