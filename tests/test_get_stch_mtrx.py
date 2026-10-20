import networkx as nx
import numpy as np
import pytest

from resource_transfer.graph_utils import get_stochastic_weight_matrix


@pytest.mark.parametrize("alpha", [0.2, 0.5, 0.8])
def test_alpha_sums_equals_one(alpha):
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (0, 2), (1, 2)])

    W = get_stochastic_weight_matrix(G, alpha)

    np.testing.assert_allclose(
        W.sum(axis=1),
        1.0
    )

@pytest.mark.parametrize("alpha", [0.2, 0.5, 0.8])
def test_alpha_sums_equals_one_self_edges(alpha):
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (0, 2), (1, 2), (0,0), (3,3)])

    W = get_stochastic_weight_matrix(G, alpha)

    np.testing.assert_allclose(
        W.sum(axis=1),
        1.0
    )

@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_self_edges_only(alpha):
    G = nx.DiGraph()
    G.add_edges_from([(0,0),(1,1),(2,2)])

    W = get_stochastic_weight_matrix(G, alpha)

    np.testing.assert_allclose(
        W.sum(axis=1),
        1.0
    )
    np.testing.assert_allclose(
        np.diag(W),
        1.0
    )

def test_no_edges(): #expected behavior is that it will automatically assign self edges
    G = nx.DiGraph()
    G.add_nodes_from([1, 2, 3, 4])

    W = get_stochastic_weight_matrix(G, 0.5)

    np.testing.assert_allclose(
        W.sum(axis=1),
        1.0
    )
    np.testing.assert_allclose(
        np.diag(W),
        1.0
    )

@pytest.mark.parametrize("alpha", [-1, -0.1, 1.1, 2])
def test_invalid_alpha_raises_error(alpha):
    G = nx.DiGraph()
    G.add_edge(0, 1)

    with pytest.raises(ValueError):
        get_stochastic_weight_matrix(G, alpha)

#Are weights distributed equally among outgoing neighbors?

@pytest.mark.parametrize("alpha", [0.2, 0.5, 0.8])
def test_node_retains_wealth(alpha):
    G = nx.DiGraph()
    G.add_edges_from([
        (0, 1), (0, 2), (1, 2),
        (0, 0), (3, 3)
    ])

    W = get_stochastic_weight_matrix(G, alpha)


    assert W[0, 0] == pytest.approx(1 - alpha)
    assert W[1, 1] == pytest.approx(1 - alpha)

    assert W[2, 2] == pytest.approx(1.0)
    assert W[3, 3] == pytest.approx(1.0)

@pytest.mark.parametrize("alpha", [0.2, 0.5, 0.8])
def test_weight_distribution(alpha):
    G = nx.DiGraph()
    G.add_edges_from([
        (0, 1), (0, 2), (0, 3),
        (1, 0), (1,2), (3,2)
    ])

    W = get_stochastic_weight_matrix(G, alpha)


    assert W[0, 1] == pytest.approx(alpha/3)
    assert W[0, 2] == pytest.approx(alpha/3)
    assert W[0, 3] == pytest.approx(alpha/3)

    assert W[1, 2] == pytest.approx(alpha/2)
    assert W[1, 0] == pytest.approx(alpha/2)
    assert W[1,3] == pytest.approx(0)

    assert W[3, 2] == pytest.approx(alpha)
