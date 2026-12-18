"""Bind verified50k endpoints to the predeclared40 exposed development cases."""
import json
import subprocess
from v33.common import ROOT, digest, now, sha, write
from v39.runtime import ARMS
from .train import BASE, continuation_plan


def main():
    identity=continuation_plan();path=BASE/'evaluation_plan.json';assert not path.exists()
    cases=json.loads((BASE/'case_protocol.json').read_text())
    assert cases['identity_sha256']==digest({k:v for k,v in cases.items() if k!='identity_sha256'})
    assert cases['case_list_sha256']==digest(cases['cases']) and len(cases['cases'])==40
    deployment=json.loads((ROOT/'alignment/v39/deployment_probe_result.json').read_text())
    assert deployment['status']=='completed' and deployment['actual_projector_retained'] and deployment['teacher_absent']
    models={};ids=set();initial=set();coverage=set()
    for arm in ARMS:
        p=BASE/f'{arm}_50000_continuation_verified.json';proof=json.loads(p.read_text())
        assert proof['status']=='completed' and proof['target']==50000
        for key in ['parameters_optimizer_RNG_exact','native_sampler_exact','teacher_absent_from_action_input','projector_retained','source_validation_exact']:assert proof[key]
        assert sha(proof['checkpoint'])==proof['checkpoint_sha256']
        assert proof['train_episodes']==308 and proof['validation_windows']==142
        initial.add((proof['initial_actor_sha256'],proof['initial_projector_sha256']));coverage.add(proof['train_windows'])
        ids.update(map(str,[proof['training_job'],proof['CPU_job']]))
        models[arm]=dict(checkpoint=proof['checkpoint'],sha256=proof['checkpoint_sha256'],step=50000,
            teacher_loss_weight=.1 if arm=='semantic_theia' else 0.,projector_retained=True,
            initialization='own independent originalC0/freshPactor lineage; extension restores alloptimizer/RNG state')
    assert len(initial)==len(coverage)==1
    raw=subprocess.check_output(['sacct','-j',','.join(sorted(ids)),'-n','-P','--format=JobIDRaw,State,ExitCode'],text=True,timeout=45)
    states={p[0]:p[1:3] for line in raw.splitlines() if (p:=line.split('|'))[0] in ids}
    assert set(states)==ids and all(s==['COMPLETED','0:0'] for s in states.values())
    value=dict(created_utc=now(),cases=cases['cases'],case_list_sha256=cases['case_list_sha256'],models=models,
        sources=identity['sources'],continuation_plan_sha256=identity['identity_sha256'],case_protocol_sha256=cases['identity_sha256'],
        gates_scheduler=states,maximum_new_rollouts=80,shards_per_arm=4,trials_per_shard=10,
        checkpoint_selection='prelocked50000 endpoint before inspecting own20kOODoutcomes; no favorable checkpoint/case selection',
        scope='one seed exposed LIBERO10/Long visualdevelopment subset; notfull/unseen LIBERO-Plus or v3final',
        future_labels_at_inference=False,shared_storage_cap_bytes=400000000000,
        interpretation='Within the same action-visible768P structure and50k budget only Theia H8cosine.1 differs. Teacher loss only, P retained. RGB+2 representative compressedfuture group. New50k scores cannot be called an alignment-only comparison with20k/warmhead results.')
    value['identity_sha256']=digest(value);write(path,value)

if __name__=='__main__':main()
