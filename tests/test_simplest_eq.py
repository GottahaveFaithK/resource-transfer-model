import networkx as nx
import numpy as np
import pytest

from resource_transfer.equation import run_simplest_graph
from resource_transfer.graph_utils import get_stochastic_weight_matrix


@pytest.mark.parametrize("alpha", [0.2, 0.5, 1]) #ensure nothing leaves the system if there is no added or subtracted resources
def test_nothing_leaves_system(alpha):
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (0, 2), (1, 2)])

    starting = np.array([1,1,1])
    added = np.array([0,0,0])
    subtracted = np.array([0,0,0])
    results = run_simplest_graph(G, starting, added, subtracted, alpha)
    assert results["final_total"] == pytest.approx(3)

