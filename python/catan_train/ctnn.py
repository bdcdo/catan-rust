"""Read and write ``.ctnn`` v1 weight files.

The specification is ``crates/catan-nn/FORMAT.md`` (issue #31); ``catan-nn``
rejects any other layout. Only the BoardGNN architecture is handled here.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import torch

from . import actions as A
from .model import BoardGNN, ModelConfig, n_params

MAGIC = b"CTNN"
FORMAT_VERSION = 1
ARCH_BOARD_GNN = 2

# magic, version, arch, schema, f_hex, f_vertex, f_edge, f_global, width,
# layers, action space, aux width, parameter count; then CRC-32 and a zero.
_HEAD = struct.Struct("<4s11IQ")
_TAIL = struct.Struct("<II")
HEADER_SIZE = _HEAD.size + _TAIL.size
assert HEADER_SIZE == 64


class CtnnError(ValueError):
    pass


def _tensors(model: BoardGNN):
    for module in model.ordered_modules():
        yield module.weight
        yield module.bias


def export_ctnn(model: BoardGNN, path: str | Path) -> None:
    payload = b"".join(
        t.detach().cpu().to(torch.float32).contiguous().numpy().astype("<f4").tobytes()
        for t in _tensors(model)
    )
    c = model.config
    head = _HEAD.pack(
        MAGIC,
        FORMAT_VERSION,
        ARCH_BOARD_GNN,
        c.obs_schema,
        c.f_hex,
        c.f_vertex,
        c.f_edge,
        c.f_global,
        c.width,
        c.layers,
        A.ACTION_SPACE,
        c.aux_dim,
        len(payload) // 4,
    )
    crc = zlib.crc32(payload, zlib.crc32(head))
    Path(path).write_bytes(head + _TAIL.pack(crc, 0) + payload)


def load_ctnn(path: str | Path) -> BoardGNN:
    """Verify a file and rebuild its model."""
    blob = Path(path).read_bytes()
    if len(blob) < HEADER_SIZE:
        raise CtnnError("truncated file")
    head, payload = blob[: _HEAD.size], blob[HEADER_SIZE:]
    magic, version, arch, schema, fh, fv, fe, fg, width, layers, actions, aux, count = _HEAD.unpack(
        head
    )
    crc, reserved = _TAIL.unpack_from(blob, _HEAD.size)
    if magic != MAGIC:
        raise CtnnError("not a .ctnn file")
    if version != FORMAT_VERSION or arch != ARCH_BOARD_GNN or reserved != 0:
        raise CtnnError(f"unsupported version {version} or architecture {arch}")
    # A header can ask for billions of layers; refuse before building them.
    if width > 4096 or layers > 64:
        raise CtnnError(f"implausible width {width} or depth {layers}")
    if actions != A.ACTION_SPACE or aux < 1:
        raise CtnnError(f"unsupported action space {actions} or aux width {aux}")
    if len(payload) != 4 * count:
        raise CtnnError("length does not match the parameter count")
    if zlib.crc32(payload, zlib.crc32(head)) != crc:
        raise CtnnError("checksum mismatch")

    config = ModelConfig(width, layers, fh, fv, fe, fg, schema, aux)
    # Check the size on the meta device before allocating what the header asks for.
    with torch.device("meta"):
        expected = n_params(BoardGNN(config))
    if expected != count:
        raise CtnnError(f"{count} parameters, the dimensions imply {expected}")
    values = np.frombuffer(payload, "<f4").astype(np.float32)
    if not np.isfinite(values).all():
        raise CtnnError("non-finite weight")

    # Loading weights must not move the caller's random stream.
    with torch.random.fork_rng(devices=[]):
        model = BoardGNN(config)
    pos = 0
    with torch.no_grad():
        for t in _tensors(model):
            t.copy_(torch.from_numpy(values[pos : pos + t.numel()]).view_as(t))
            pos += t.numel()
    return model
