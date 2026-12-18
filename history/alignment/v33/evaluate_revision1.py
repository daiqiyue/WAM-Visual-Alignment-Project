"""Strict restore of cross-view revision 1 using the frozen evaluator."""
from . import evaluate, train, train_revision1


class Runtime(train_revision1.Runtime):
    def __init__(self, out, mode, seed=0, inference=False):
        train_revision1.METHOD = train.METHOD
        train_revision1.PLAN = train.PLAN
        super().__init__(out, mode, seed, inference=inference)


if __name__ == '__main__':
    train.Runtime = Runtime
    evaluate.main()
