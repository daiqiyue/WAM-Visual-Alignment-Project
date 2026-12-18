"""Use the exact frozen v14 policy; replace only the plan binding callback."""
from .common import execution_view


def run(mode,resume=False):
    from v14.evaluation import evaluator as legacy
    legacy.selected_plan = lambda: execution_view(required_mode=mode)
    legacy.run(mode,resume=resume)
