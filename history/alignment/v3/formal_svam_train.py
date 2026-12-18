"""Use the frozen normalized S-VAM factory in the formal output namespace."""
from . import formal_train
from .svam_factory import setup
formal_train.setup=setup
if __name__=='__main__':formal_train.main()
