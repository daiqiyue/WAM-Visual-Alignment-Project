"""Explicit S-VAM strategy for shared training/testing/evaluation executables."""
from .common import *
import importlib
from .svam_factory import setup,Decouplers

def main():
 task=sys.argv.pop(1)
 assert task in ['train','tests_correctness','evaluate','distill','fit_decouplers']
 module=importlib.import_module('v3.'+task)
 if task in ['train','tests_correctness','evaluate']:module.setup=setup
 else:module.Decouplers=Decouplers
 module.main()
if __name__=='__main__':main()
