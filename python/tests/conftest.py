import numpy as np
import pytest
import torch

from catan_train import data as D
from catan_train import features as F
from catan_train.env import MockCatanEnv
from catan_train.model import BoardGNN, ModelConfig
from catan_train.policy import BuildFirstPolicy


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture(scope="session")
def records():
    """Decisions from a few teacher games on the mock env."""
    return D.generate(MockCatanEnv(4, max_turns=80), BuildFirstPolicy(), games=4, seed=0)


@pytest.fixture
def small_model():
    return BoardGNN(ModelConfig.for_spec(F.MOCK_OBS, width=16, layers=2))


@pytest.fixture
def full_model():
    return BoardGNN(ModelConfig.for_spec(F.MOCK_OBS))
