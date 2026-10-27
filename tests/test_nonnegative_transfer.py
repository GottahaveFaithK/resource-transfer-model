import networkx as nx
import numpy as np
import pytest

from resource_transfer.models.nonnegative_transfer import run_nonnegative_transfer_graph


def test_negatives_dont_transfer():
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (0, 2), (1, 2)])

    starting = np.array([1,1,1])
    added = np.array([0,0,0])
    subtracted = np.array([-1,0,0])
    results = run_nonnegative_transfer_graph(G, starting, added, subtracted, 0.5)
    assert results["final_total"] >= 0