"""Exercise the production gzip writer and strict loader with nonzero CPU optimizer state."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def exercise(original, converted):
    import torch
    from v6.checkpoint import rng
    from v34.verify_training import same_values
    from v84_head_fit.checkpoint import cpu_copy
    from v92_checkpoint_io.checkpoint import load, save

    assert not torch.cuda.is_available()
    model = torch.nn.Linear(3, 2)
    runtime = SimpleNamespace(model=model, initialization={"geometry_schema_test": True})
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    model(torch.ones(3)).square().sum().backward()
    opt.step()
    expected = cpu_copy(model.state_dict()), cpu_copy(opt.state_dict()), cpu_copy(rng())
    with TemporaryDirectory(prefix="cosmos_geometry_save_") as directory:
        base = Path(directory)
        try:
            save(base / "unsupported.pt.gz", runtime, opt, 12500, {}, original)
        except KeyError as error:
            assert error.args == ("sources",)
        else:
            raise AssertionError("Original checkpoint schema mismatch was not reproduced")
        assert not any(base.iterdir())

        receipt = save(base / "converted.pt.gz", runtime, opt, 12500, {"split": "train"}, converted)
        with torch.no_grad():
            model.weight.add_(1)
            opt.state[model.weight]["exp_avg"].zero_()
        torch.rand(3)
        state = load(receipt, runtime, converted, opt)
        assert state["step"] == 12500 and state["plan_sha256"] == original["identity_sha256"]
        assert same_values(expected, (model.state_dict(), opt.state_dict(), rng()))
        assert state["exact_training_resume_available"]
        print("STRICT_GZIP_TRAIN_AND_INFERENCE_CHECKPOINT", original["identity_sha256"], flush=True)
        assert load(receipt, runtime, converted)["step"] == 12500
