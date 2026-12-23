import re
from pathlib import Path

import numpy as np
import pytest

from catan_train import actions as A
from catan_train import topology as topo

GOLDEN = Path(__file__).parents[2] / "crates/catan-core/tests/topology_golden.rs"


@pytest.mark.skipif(not GOLDEN.exists(), reason="engine sources not present")
def test_numbering_matches_the_engine_snapshot():
    src = GOLDEN.read_text()
    hexes = re.search(r"GOLDEN_HEX_INTERSECTIONS.*?= \[(.*?)\];", src, re.DOTALL)[1]
    masks = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", hexes)]
    assert masks == [sum(1 << v for v in vs) for vs in topo.HEX_VERTICES]
    ends = re.search(r"GOLDEN_EDGE_ENDS.*?= \[(.*?)\];", src, re.DOTALL)[1]
    pairs = [(int(a), int(b)) for a, b in re.findall(r"\(\s*(\d+),\s*(\d+)\)", ends)]
    assert pairs == topo.EDGE_ENDS


def test_symmetry_indices_match_the_engine():
    # The values pinned in crates/catan-core/tests/symmetry.rs: k = 1 rotates
    # and k = 6 mirrors, in the same direction on both sides.
    assert topo.HEX_PERM[1][0] == 7
    assert topo.HEX_PERM[6][0] == 2


def test_incidence_counts():
    assert topo.incidence_vertex_hex().sum() == 19 * 6
    assert topo.incidence_vertex_edge().sum() == 72 * 2
    assert topo.incidence_edge_hex().sum() == 19 * 6


@pytest.mark.parametrize("perm", ["HEX_PERM", "VERTEX_PERM", "EDGE_PERM"])
def test_symmetries_form_a_group_of_order_twelve(perm):
    p = getattr(topo, perm)
    n = p.shape[1]
    elements = {tuple(row) for row in p}
    assert len(elements) == 12
    assert tuple(range(n)) in elements
    for a in p:
        assert sorted(a) == list(range(n))
        for b in p:
            assert tuple(a[b]) in elements


@pytest.mark.parametrize("k", range(12))
def test_symmetries_preserve_incidence(k):
    hp, vp, ep = topo.HEX_PERM[k], topo.VERTEX_PERM[k], topo.EDGE_PERM[k]
    for matrix, rows, cols in (
        (topo.incidence_vertex_hex(), vp, hp),
        (topo.incidence_vertex_edge(), vp, ep),
        (topo.incidence_edge_hex(), ep, hp),
    ):
        image = np.zeros_like(matrix)
        image[np.ix_(rows, cols)] = matrix
        np.testing.assert_array_equal(image, matrix)
    assert sorted(A.ACTION_PERM[k]) == list(range(A.ACTION_SPACE))
