from pathlib import Path
arm='scratch_baseline'
mode='multilayer_baseline'
expected=Path('outputs/through20016_attempt0')/arm/'seed0'
actual=Path('outputs/through20016_attempt0')/mode/'seed0'
assert expected != actual
print('Incorrect finalarchive path:', expected, 'actual core output:',actual)
