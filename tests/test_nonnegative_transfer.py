import networkx as nx
import numpy as np
import pytest

from resource_transfer.models.nonnegative_transfer import run_nonnegative_transfer_graph


def test_clip_negative_balances():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (0, 2), (1, 2)])

    starting = np.array([1,1,1])
    added = np.array([0,0,0])
    subtracted = np.array([2,0,0])
    results = run_nonnegative_transfer_graph(G, starting, added, subtracted, 0.5)
    assert results["final_total"] >= 0


def test_negative_balance_does_not_transfer():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (0, 2), (1, 2)])

    starting = np.array([1.0, 1.0, 1.0])
    added = np.zeros(3)
    subtracted = np.array([2.0, 0.0, 0.0])

    results = run_nonnegative_transfer_graph(
        G, starting, added, subtracted, 0.5
    )

    np.testing.assert_allclose(
        results["final_values"],
        [0.0, 0.0, 2.0],
        atol=1e-5
    )


def test_all_negative_balances_produce_zero():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 0)])

    starting = np.array([1.0, 1.0])
    added = np.zeros(2)
    subtracted = np.array([2.0, 3.0])

    results = run_nonnegative_transfer_graph(
        G, starting, added, subtracted, 0.5
    )

    np.testing.assert_allclose(
        results["final_values"],
        [0.0, 0.0],
        atol=1e-6
    )

def test_zero_does_not_transfer():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1)])

    starting = np.array([0.0, 1.0])
    added = np.zeros(2)
    subtracted = np.zeros(2)

    results = run_nonnegative_transfer_graph(
        G, starting, added, subtracted, 0.5
    )

    np.testing.assert_allclose(
        results["final_values"],
        [0.0, 1.0],
        atol=1e-6
    )

def test_no_resource_exchange():
    G = nx.DiGraph()
    G.add_edges_from([(0, 0), (2, 2), (1, 1)])

    starting = np.array([1,1,1])
    added = np.array([0,0,0])
    subtracted = np.array([0,0,0])
    results = run_nonnegative_transfer_graph(G, starting, added, subtracted, 0)

    assert results["final_total"] == pytest.approx(3)
    assert np.isclose(results["eigens"]["spectral_radius"], 1.0)
    np.testing.assert_allclose(
        results["final_values"],
        starting
    )

def test_two_nodes_equalize_resources():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 0)])

    starting = np.array([10.0, 0.0])
    added = np.array([0.0, 0.0])
    subtracted = np.array([0.0, 0.0])

    results = run_nonnegative_transfer_graph(
        G, starting, added, subtracted, 0.5
    )

    np.testing.assert_allclose(
        results["final_values"],
        [5.0, 5.0],
        atol=1e-6
    )