import networkx as nx
import numpy as np
import pytest

from resource_transfer.models.simplest import run_simplest_graph


@pytest.mark.parametrize("alpha", [0.2, 0.5, 1]) #ensure nothing leaves the system if there is no added or subtracted resources
def test_nothing_leaves_system(alpha):
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (0, 2), (1, 2)])

    starting = np.array([1,1,1])
    added = np.array([0,0,0])
    subtracted = np.array([0,0,0])
    results = run_simplest_graph(G, starting, added, subtracted, alpha)
    assert results["final_total"] == pytest.approx(3)
    assert np.isclose(results["eigens"]["spectral_radius"], 1.0)

def test_no_resource_exchange():
    G = nx.DiGraph()
    G.add_edges_from([(0, 0), (2, 2), (1, 1)])

    starting = np.array([1,1,1])
    added = np.array([0,0,0])
    subtracted = np.array([0,0,0])
    results = run_simplest_graph(G, starting, added, subtracted, 0)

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

    results = run_simplest_graph(
        G, starting, added, subtracted, 0.5
    )

    np.testing.assert_allclose(
        results["final_values"],
        [5.0, 5.0],
        atol=1e-6
    )

def test_added_resources_increase_total():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 0)])

    starting = np.array([10.0, 0.0])
    added = np.array([1.0, 0.0])
    subtracted = np.array([0.0, 0.0])

    results = run_simplest_graph(
        G, starting, added, subtracted, 0.5,
        max_iterations=5
    )

    assert results["final_total"] == pytest.approx(15.0)
    assert results["net_external_flow"] == pytest.approx(1.0)
    assert results["converged"] is False

def test_subtracted_resources_decrease_total():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 0)])

    starting = np.array([10.0, 0.0])
    added = np.array([0.0, 0.0])
    subtracted = np.array([1.0, 0.0])

    results = run_simplest_graph(
        G, starting, added, subtracted, 0.5,
        max_iterations=5
    )

    assert results["final_total"] == pytest.approx(5.0)
    assert results["net_external_flow"] == pytest.approx(-1.0)
    assert results["converged"] is False