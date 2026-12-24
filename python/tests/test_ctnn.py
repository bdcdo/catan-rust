import importlib.util
import os
import struct
import zlib
from pathlib import Path

import pytest
import torch

from catan_train import ctnn
from catan_train.model import BoardGNN, ModelConfig, n_params

TOOLS = Path(os.environ.get("CATAN_NN_TOOLS", Path(__file__).parents[2] / "crates/catan-nn/tools"))


def test_round_trip_is_bit_exact(tmp_path):
    model = BoardGNN()
    ctnn.export_ctnn(model, tmp_path / "m.ctnn")
    loaded = ctnn.load_ctnn(tmp_path / "m.ctnn")
    assert loaded.config == model.config
    for (name, a), (other, b) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert name == other
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_header_follows_the_format(tmp_path):
    model = BoardGNN()
    ctnn.export_ctnn(model, tmp_path / "m.ctnn")
    blob = (tmp_path / "m.ctnn").read_bytes()
    fields = struct.unpack_from("<4s11IQII", blob)
    n = n_params(model)
    assert fields[:13] == (b"CTNN", 1, 2, 1, 19, 25, 6, 190, 72, 6, 296, 20, n)
    assert len(blob) == 64 + 4 * n and fields[14] == 0
    assert fields[13] == zlib.crc32(blob[:56] + blob[64:])


def test_payload_order_covers_every_parameter_once(small_model):
    seen = [id(t) for m in small_model.ordered_modules() for t in (m.weight, m.bias)]
    assert sorted(seen) == sorted(id(p) for p in small_model.parameters())


def _flip(b: bytes, i: int) -> bytes:
    return b[:i] + bytes([b[i] ^ 1]) + b[i + 1 :]


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda b: b[:-4],
        lambda b: b"XXXX" + b[4:],
        lambda b: _flip(b, 32),  # width
        lambda b: _flip(b, 200),  # a weight
        lambda b: b"",
    ],
    ids=["short", "magic", "header", "payload", "empty"],
)
def test_damaged_files_are_rejected(tmp_path, small_model, corrupt):
    path = tmp_path / "m.ctnn"
    ctnn.export_ctnn(small_model, path)
    path.write_bytes(corrupt(path.read_bytes()))
    with pytest.raises(ctnn.CtnnError):
        ctnn.load_ctnn(path)


def test_an_absurd_depth_is_refused_before_building(tmp_path, small_model):
    path = tmp_path / "m.ctnn"
    ctnn.export_ctnn(small_model, path)
    blob = bytearray(path.read_bytes())
    struct.pack_into("<I", blob, 36, 4_000_000_000)
    struct.pack_into("<I", blob, 56, zlib.crc32(blob[:56] + blob[64:]))
    path.write_bytes(bytes(blob))
    with pytest.raises(ctnn.CtnnError, match="depth"):
        ctnn.load_ctnn(path)


@pytest.mark.skipif(
    not (TOOLS / "ctnn_reference.py").exists(), reason="catan-nn reference not in this tree"
)
def test_matches_the_catan_nn_reference(tmp_path):
    spec = importlib.util.spec_from_file_location("ctnn_reference", TOOLS / "ctnn_reference.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)

    config = ModelConfig(width=16, layers=2)
    ours = BoardGNN(config).eval()
    theirs = ref.BoardGNN((19, 25, 6, 190), width=16, layers=2, aux_dim=20, obs_schema=1).eval()
    theirs.load_state_dict(ours.state_dict())

    ctnn.export_ctnn(ours, tmp_path / "ours.ctnn")
    ref.export(theirs, tmp_path / "theirs.ctnn")
    assert (tmp_path / "ours.ctnn").read_bytes() == (tmp_path / "theirs.ctnn").read_bytes()

    inputs = [
        torch.randn(2, 19, 19),
        torch.randn(2, 54, 25),
        torch.randn(2, 72, 6),
        torch.randn(2, 190),
    ]
    with torch.no_grad():
        out = ours(*inputs, torch.ones(2, 296, dtype=torch.bool))
        policy, value, aux = theirs(*inputs)
    torch.testing.assert_close(out.logits, policy)
    torch.testing.assert_close(out.value_logits, value)
    torch.testing.assert_close(out.aux, aux)


def test_loading_leaves_the_random_stream_alone(small_model, tmp_path):
    ctnn.export_ctnn(small_model, tmp_path / "m.ctnn")
    state = torch.get_rng_state()
    ctnn.load_ctnn(tmp_path / "m.ctnn")
    assert torch.equal(torch.get_rng_state(), state)
