from transfer import *
F=Path(__file__).resolve().parent
P0=F.parent/'phase_policy_20261215'
PRE=old.J/'contact_flow_20261215'
assert F==old.J/'terminal_guidance_20261215'
def put(k,z):save(F/k,z)
def load0(n):return read(F/n)
def hh(n):return sha(F/n)
def data(n):return rows(F/n)
def table(n,r):write(F/n,r)
def db(n):return npget(F/n)
def keys(ns):return {str(F/k):hh(k)for k in ns}
def confirm(n):
    obj=load0(n);valid(obj)
    return obj
