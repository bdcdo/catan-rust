from concurrent.futures import ThreadPoolExecutor
from math import prod
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("mlx.core", reason="the mlx extra is not installed")

from catan_train import actions as A
from catan_train import ctnn
from catan_train import features as F
from catan_train.mlx_eval import MlxEvaluator
from catan_train.model import BoardGNN, ModelConfig

FIXTURES = Path(__file__).parents[2] / "crates/catan-nn/tests/fixtures"
# What `catan-nn` is held to against PyTorch.
TOLERANCE = 1e-5


def _floats(name):
    return np.fromfile(FIXTURES / name, "<f4")


def test_matches_the_outputs_catan_nn_is_held_to():
    evaluate = MlxEvaluator(FIXTURES / "gnn.ctnn")
    policy, value, aux = evaluate(_floats("gnn.input.f32")[None])
    got = np.concatenate([policy[0], value[0], aux[0]])
    np.testing.assert_allclose(got, _floats("gnn.output.f32"), rtol=0, atol=TOLERANCE)


def test_matches_torch_on_batches_of_changing_size(tmp_path):
    torch.manual_seed(1)
    model = BoardGNN(ModelConfig(width=32, layers=3)).eval()
    ctnn.export_ctnn(model, tmp_path / "m.ctnn")
    evaluate = MlxEvaluator(tmp_path / "m.ctnn")
    shapes = [F.CATAN_OBS.shapes()[kind] for kind in F.OBS_KEYS[:4]]
    for batch in (5, 1, 17, 5):
        # Mostly zeros, like a real observation.
        flat = torch.rand(batch, evaluate.flat_dim)
        flat = torch.where(flat < 0.2, flat * 5, 0.0)
        parts = flat.split([prod(s) for s in shapes], 1)
        with torch.no_grad():
            want = model(
                *(p.reshape(batch, *s) for p, s in zip(parts, shapes)),
                torch.ones(batch, A.ACTION_SPACE, dtype=torch.bool),
            )
        got = evaluate(flat.numpy())
        for a, b in zip(got, (want.logits, want.value_logits, want.aux)):
            assert a.dtype == np.float32
            np.testing.assert_allclose(a, b.numpy(), rtol=0, atol=TOLERANCE)


def test_takes_any_view_from_any_thread():
    evaluate = MlxEvaluator(FIXTURES / "gnn.ctnn")
    flat = np.random.default_rng(0).random((3, evaluate.flat_dim), dtype=np.float32)
    want = evaluate(flat)
    with ThreadPoolExecutor(1) as pool:
        got = pool.submit(evaluate, np.asfortranarray(flat)[::-1]).result()
    for a, b in zip(got, want):
        np.testing.assert_allclose(a[::-1], b, rtol=0, atol=TOLERANCE)


def test_a_wrong_width_is_refused():
    evaluate = MlxEvaluator(FIXTURES / "gnn.ctnn")
    with pytest.raises(ValueError, match="expected"):
        evaluate(np.zeros((2, evaluate.flat_dim + 1), np.float32))
