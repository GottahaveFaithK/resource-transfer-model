import numpy as np


def get_stochastic_weight_matrix(G, alpha: float) -> np.ndarray: 

    """
    Take a graph and alpha value and return a stochastic weight matrix. It automatically assigns self edges if the
    graph does not have them.

    Parameters
    ----------
    G : DiGraph
        The directed graph.
    alpha : float
        The percentage of resources distributed to other nodes. Ex: 0.8 means a node retains 20% and distributes 80%.

    Returns
    -------
    numpy.ndarray
        A stochastic weight matrix.
    """

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    nodes = G.number_of_nodes()
    node_to_index = {}

    for i, node in enumerate(G.nodes()):
        node_to_index[node] = i

    matrix = [[0 for _ in range(nodes)] for _ in range(nodes)]

    for node in G:
        i = node_to_index[node]
        degree = G.out_degree(node)
        if G.has_edge(node, node):
            degree = G.out_degree(node) - 1 #handle if it has a self loop

        matrix[i][i] = 1 - alpha

        if degree == 0:
            matrix[i][i] = 1.0 #edge case of node not having any neighbors
            continue

        for neighbor in G.successors(node):
            j = node_to_index[neighbor]
            if j == i:
                continue
            matrix[i][j] = alpha / degree


    matrix = np.array(matrix)
    return matrix
