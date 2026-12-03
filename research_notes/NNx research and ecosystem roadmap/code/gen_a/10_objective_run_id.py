"""10 - Cross-cutting check: does an objective's configuration enter NNx's content-addressed run id?

Two runs with the same model/train config but different objectives (flow matching with velocity vs x prediction).
NNRun.state() hashes model, train, trainer, salt and transforms (src/nnx/nn/params/nn_run.py:925-940), not the objective.
"""
import contextlib, io, os
os.environ.setdefault("NNX_TQDM_DISABLE", "1")
import torch, torch.nn as nn
torch.set_num_threads(1)
from torch.utils.data import DataLoader, TensorDataset
from nnx import (NNModel, NNModelParams, NNTrainParams, NNOptimParams, Losses, Objective, ObjectiveResult, LossTerm,
                 NNEvaluationDataPoint)


class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.f = nn.Linear(3, 2)

    def forward(self, x, t):
        return self.f(torch.cat([x, t[:, None]], 1))


class FM(Objective):  # minimal flow-matching objective; `prediction` changes the loss
    def __init__(self, prediction):
        super().__init__(); self.prediction = prediction

    def __call__(self, ctx):
        x1 = ctx.batch[0]; x0 = torch.randn_like(x1); t = torch.rand(len(x1)); tt = t[:, None]
        xt = tt * x1 + (1 - tt) * x0
        out = ctx.model.net(xt, t)
        err = (out - (x1 - x0)) if self.prediction == "v" else (out - x1)
        term = LossTerm("mse", err.pow(2).sum(), err.numel())
        return ObjectiveResult((term,), NNEvaluationDataPoint(loss=term.value))


def run(prediction, **kw):
    torch.manual_seed(0)
    m = NNModel(module=Net(), params=NNModelParams(loss=Losses.MEAN_SQUARED_ERROR))
    params = NNTrainParams(n_epochs=1, seed=0, train_loader=DataLoader(TensorDataset(torch.randn(64, 2), torch.zeros(64)), batch_size=32),
                           optim=NNOptimParams.builder().adam(max_lr=1e-3).build(), save_phase_checkpoints=False,
                           overwrite_existing=kw.pop("overwrite", True))
    with contextlib.redirect_stdout(io.StringIO()):
        return m.train(params=params, objective=FM(prediction), **kw)


a, b = run("v"), run("x")
print(f"velocity objective run id {a.id}\nx-pred   objective run id {b.id}\nsame id: {a.id == b.id} (the second run overwrote the first)")
try:
    run("x", overwrite=False)
except FileExistsError as e:
    print(f"without overwrite_existing: FileExistsError: {str(e)[:110]}")
print(f"workaround salt='pred=x': run id {run('x', salt='pred=x').id}")
