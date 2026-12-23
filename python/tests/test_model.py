import numpy as np
import pytest
import torch

from catan_train import actions as A
from catan_train import features as F
from catan_train.imitation import ImitationConfig, imitation_loss
from catan_train.model import BoardGNN, n_params
from catan_train.policy import NetworkPolicy, sample_rows


def test_default_model_has_the_specified_size():
    assert 450_000 <= n_params(BoardGNN()) <= 550_000


def test_default_model_reads_catan_obs_widths():
    obs = F.Obs.zeros(2, F.CATAN_OBS)
    obs.mask[:, 0] = True
    assert BoardGNN().forward_obs(obs).logits.shape == (2, A.ACTION_SPACE)


def test_another_observation_schema_is_refused(records):
    with pytest.raises(ValueError, match="schema"):
        BoardGNN().forward_obs(records[np.arange(2)].obs)


def test_output_shapes(records, full_model):
    batch = records[np.arange(8)]
    out = full_model.forward_obs(batch.obs)
    assert out.logits.shape == (8, A.ACTION_SPACE)
    assert out.value_logits.shape == (8, 4)
    assert out.placement_logits.shape == (8, 4, 4)
    assert out.vps.shape == (8, 4)
    torch.testing.assert_close(out.win_probs().sum(-1), torch.ones(8))


def test_illegal_actions_have_zero_probability(records, small_model):
    out = small_model.forward_obs(records.obs)
    probs = out.log_probs().exp()
    mask = torch.from_numpy(records.obs.mask)
    assert (probs[~mask] == 0).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones(len(records)))
    greedy = NetworkPolicy(small_model, greedy=True).act(records.obs, np.random.default_rng(0))
    assert records.obs.mask[np.arange(len(records)), greedy].all()


def test_sampling_never_picks_a_zero_weight():
    weights = np.array([[0, 1, 0, 3, 0]] * 2000, dtype=float)
    picks = sample_rows(weights, np.random.default_rng(0))
    assert set(picks) == {1, 3}


def test_a_row_without_legal_actions_is_an_error(records, small_model):
    obs = records[np.arange(2)].obs
    obs.mask[1] = False
    with pytest.raises(ValueError):
        small_model.forward_obs(obs)


def test_illegal_logits_receive_no_gradient(records, small_model):
    obs = records[np.arange(4)].obs
    out = small_model.forward_obs(obs)
    out.logits.retain_grad()
    chosen = torch.from_numpy(records.action[:4])
    (-out.log_probs().gather(1, chosen[:, None]).mean()).backward()
    mask = torch.from_numpy(obs.mask)
    assert (out.logits.grad[~mask] == 0).all()
    assert out.logits.grad[mask].abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in small_model.parameters() if p.grad is not None)


@pytest.mark.parametrize("k", range(12))
def test_outputs_are_d6_equivariant(records, small_model, k):
    small_model.double()
    batch = records[np.arange(0, len(records), 7)]
    image = batch.augment(np.full(len(batch), k))
    image.validate()
    assert k == 0 or not np.array_equal(image.obs.vertex, batch.obs.vertex)
    obs = [
        [torch.from_numpy(a).double() if a.dtype != bool else torch.from_numpy(a) for a in o]
        for o in (batch.obs.arrays().values(), image.obs.arrays().values())
    ]
    out, moved = small_model(*obs[0]), small_model(*obs[1])
    torch.testing.assert_close(moved.logits[:, A.ACTION_PERM[k]], out.logits)
    torch.testing.assert_close(moved.value_logits, out.value_logits)
    torch.testing.assert_close(moved.vps, out.vps)


def test_gradients_are_invariant_under_d6(records, small_model):
    """Equivariance in training terms: augmenting a batch changes no gradient."""
    batch = records[np.arange(32)]
    image = batch.augment(np.arange(32) % 12)
    grads = []
    for b in (batch, image):
        small_model.zero_grad()
        imitation_loss(small_model, b, ImitationConfig())[0].backward()
        grads.append(torch.cat([p.grad.flatten() for p in small_model.parameters()]))
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-6)
