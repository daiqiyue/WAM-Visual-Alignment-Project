"""Independent repair of source/serialization aliases; original failure preserved."""
from v33.common import ROOT,write
from v48.alias_loader_v2 import install,inspect_header,regression
from v48 import preflight
BASE=ROOT/'alignment/v48/alias_v2'

def main():
    install();write(BASE/'alias_regression.json',regression())
    preflight.BASE=BASE;preflight.inspect_header=inspect_header;preflight.main()
if __name__=='__main__':main()
