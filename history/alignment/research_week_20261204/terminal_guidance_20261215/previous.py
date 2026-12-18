from joint import *
check()
names=['all_pairs.csv','all_trials.csv','all_checks.json','effects.csv','counts.csv','protocol.md','frozen.json']+[f'actions_{tag}.bin'for tag in ['pilot',*map(str,range(12))]]
assert sha(PRE/'reference.npz')==hh('reference.npz')and sha(PRE/'calibration.json')==hh('calibration.json')
confirm(PRE/'all_checks.json')
for name in names:put('third_'+name,(PRE/name).read_bytes())
put('previous.json',dict(job=job(),files=keys([PRE/k for k in names]+['third_'+n for n in names]+['calibration.json','reference.npz','previous.py'])))
print('PASS previous')
