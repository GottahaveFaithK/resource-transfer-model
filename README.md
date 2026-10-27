# Resource Transfer Model

A python library for simulating the transfer of resources between nodes. This provides tools for constructing stochastic weight matrices to model resource transfer, iterating resource distributions, and analyzing the eigenvalues of transfer matrices. 

## Assumptions and Limitations

The current implementation has the following assumptions and limitations:

- Graph structure: The graph is directed, and resource transfers follow outgoing edges.

- Resource distribution: The transfer fraction is controlled by (\alpha) and is distributed equally among eligible outgoing neighbors.

- External flows: Resource additions and task demands are applied at each iteration.

- Resource constraints: The model does not currently enforce a nonnegative resource balance.

- Convergence: Convergence is not guaranteed for every graph, transfer matrix, and choice of external flows. The simulation reports whether its stopping criterion was met.

- Node ordering: Input vectors must follow the node ordering used to construct the transfer matrix.

- The values in the subtracted_values vector must be positive rather than negative, or else they will be added into the system.

## Installation
### Install from GitHub

Install the package directly from the repository:

```python -m pip install "git+https://github.com/GottahaveFaithK/resource-transfer-model.git"```

The package requires NumPy and NetworkX, which are installed automatically.

### Installing Updates

To install new changes pushed to the github repository, run 

```python -m pip install --upgrade --force-reinstall "git+https://github.com/GottahaveFaithK/resource-transfer-model.git"``` 

to update it to the latest code

## Avaliable Functions
- **check_eigens**: given a weight matrix return the information on the eigenvalues.
- **get_stochastic_weight_matrix**: given a directed graph and alpha value return a stochastic weight matrix
- **run_simplest**: runs the simulation, also calls check_eigens and returns that information as part of the results dictionary
- **run_simplest_graph**: takes a graph and an alpha value, and runs get_stochastic_weight_matrix before calling run_simplest
- **run_nonnegative_transfer**: runs the simulation and calls check_eigens. It prevents negative values from being transfered, but does not preserve negative values across iterations.
- **run_nonnegative_transfer_graph**: takes a graph and an alpha value, and runs get_stochastic_weight_matrix before calling run_nonnegative_transfer

See docstrings for more information on the parameters and return values of each function.

## Future Plans
I intend to add a version of the model that prevents nodes with a negative value from transfering resources and subtracts (and possibly adds) resources before doing the resource transfer. 

If you have any suggestions of models or functionality that may better fit our data/use case, or tests that should be added, let me know.
