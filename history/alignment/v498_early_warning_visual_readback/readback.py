"""Join early alarms with existing same-state action diagnostics."""

from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ALARM=ROOT/'v496_early_approach_envelope/verified.json'
COVERAGE=ROOT/'v491_control_coverage_update/verified.json'
IDEAL=ROOT/'v479_action_key_value/verified.json'
SPECTRUM=ROOT/'v481_clean_value_alignment/verified.json'
ATLAS=ROOT/'v418_two_view_clean_atlas/verified.json'


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def pose_summary(experiments):
    fields=('xyz_rms','rotation_rms','gripper_disagreement')
    return {'states':len(experiments), 'arms':{arm:dict(
        xyz_rms=mean(row[arm]['xyz_rms'] for row in experiments),
        rotation_rms=mean(row[arm]['rotation_rms'] for row in experiments),
        gripper_disagreement=sum(row[arm]['gripper_disagreement'] for row in experiments),
        xyz_improved_without_worsening_other_commands=sum(
            row[arm][fields[0]]<row['native'][fields[0]] and all(row[arm][field]<=row['native'][field]
            for field in fields[1:]) for row in experiments)) for arm in experiments[0]}}


def controls(plan, reference):
    left=plan[:4]
    right=reference[:4]
    assert len(plan)==len(reference)==8 and all(len(a)==7 for a in left+right)
    rms=lambda start,stop: math.sqrt(mean((a[i]-b[i])**2 for a,b in zip(left,right,strict=True) for i in range(start,stop)))
    return dict(xyz_rms=rms(0,3),rotation_rms=rms(3,6),gripper_disagreement=sum(a[6]!=b[6] for a,b in zip(left,right,strict=True)))


def main():
    inputs={str(p):sha(p) for p in (Path(__file__),ALARM,COVERAGE,IDEAL,SPECTRUM,ATLAS)}
    alarm,coverage,ideal,spectrum,atlas=map(read,(ALARM,COVERAGE,IDEAL,SPECTRUM,ATLAS))
    for packet in (ideal,spectrum,atlas):
        for path,h in packet['sources'].items():
            assert sha(path)==h
            inputs[path]=h
    assert ideal['privileged_diagnostic'] and ideal['optimizer_updates']==ideal['new_scored_rollouts']==0
    assert spectrum['optimizer_updates']==spectrum['scored_rollouts']==atlas['optimizer_updates']==atlas['scored_rollouts']==0
    residual=set(coverage['background_including_category_only']['never_solved'])
    early={cid for cid in residual if alarm['rows'][cid]['first_warning'] is not None and alarm['rows'][cid]['first_warning']<=64}
    delayed=residual-early
    assert len(early)==11 and len(delayed)==12
    assert all(alarm['rows'][cid]['common'] and not alarm['rows'][cid]['native_success'] for cid in residual)
    ideal_rows={(r['case'],r['lead']):r['metrics'] for r in ideal['rows'].values()}
    spectra={(r['case'],r['lead']):r['metrics'] for r in spectrum['states'].values()}
    assert set(ideal_rows)==set(spectra) and len(ideal_rows)==80
    for key in ideal_rows:
        assert ideal_rows[key]['native']==spectra[key]['native'],key
    atlas_rows=atlas['rows']
    if isinstance(atlas_rows,dict):
        atlas_rows=atlas_rows.values()
    rgb={(r['case'],r['step']):{arm:controls(q,r['actions']['matched_clean'])
         for arm,q in r['actions'].items() if arm!='matched_clean'} for r in atlas_rows}
    assert len(rgb)==48
    result={}
    rows={}
    for label,roster in (('alarm_by_64',early),('other_common_failures',delayed)):
        result[label]={'cases':len(roster),'key_value':{},'rgb_atlas':{}}
        for lead in (32,16):
            data=[]
            for cid in sorted(roster):
                base=ideal_rows[cid,lead]
                normal=spectra[cid,lead]
                packet={**{arm:base[arm] for arm in ('native','keys','values','keys_and_values')},
                        **{f'clean_spectrum_{arm}':normal[arm] for arm in ('keys_only','values_only','both')}}
                data.append(packet)
                rows[f'{cid}:lead{lead}']=dict(case=cid,stratum=label,metrics=packet)
            result[label]['key_value'][str(lead)]=pose_summary(data)
        for step in (64,192):
            assert all((cid,step) in rgb for cid in roster)
            data=[rgb[cid,step] for cid in sorted(roster)]
            result[label]['rgb_atlas'][str(step)]=pose_summary(data)
            result[label]['rgb_atlas'][str(step)]['native_xyz_median']=median(p['native']['xyz_rms'] for p in data)
            rows.update({f'{cid}:step{step}':dict(case=cid,stratum=label,metrics=rgb[cid,step]) for cid in sorted(roster)})
    output=HERE/'verified.json'
    with output.open('x') as f:
        json.dump(dict(inputs=inputs,summary=result,rows=rows,formal_holdout_accessed=False,new_policy_updates=0,
              scope='Pairing is within each archived physical state. The fixed step-64 and pregrasp states need not be the same; '
                    'different alarm strata are descriptive. Ideal clean images are privileged and no new trajectories are scored.'),f,indent=2)
        f.write('\n')
    for label,stats in result.items():
        print(label,stats['cases'])
        for table in ('key_value','rgb_atlas'):
            for time,body in stats[table].items():
                print(table,time,{arm:(round(v['xyz_rms'],5),round(v['rotation_rms'],5),v['gripper_disagreement'],
                            v['xyz_improved_without_worsening_other_commands']) for arm,v in body['arms'].items()})


if __name__=='__main__':
    main()
