import numpy as np

from resource_transfer.check_eigens import check_eigens


def test_eigenvalue_behavior_decaying_persistent():
    matrix = np.array([
        [1.0, 0.0],
        [0.0, 0.5]
    ])

    result = check_eigens(matrix)

    assert np.allclose(
        np.sort(result["eigenvalues"]),
        [0.5, 1.0]
    )
    assert np.isclose(result["spectral_radius"], 1.0)
    assert sorted(result["eigenvalue_behavior"]) == [
        "Decaying",
        "Persistent"
    ]

    assert sorted(result["eigenvalue_oscillating"]) == [
        False,
        False
    ]

def test_eigenvalue_oscillating_persistent():
    matrix = np.array([
        [1.0, 0.0],
        [0.0, -1.0]
    ])

    result = check_eigens(matrix)

    assert np.isclose(result["spectral_radius"], 1.0)
    assert sorted(result["eigenvalue_behavior"]) == [
        "Persistent",
        "Persistent"
    ]

    assert sorted(result["eigenvalue_oscillating"]) == [
        False,
        True
    ]


def test_eigenvalue_growth():
    matrix = np.array([
        [1.0, 0.0],
        [0.0, 1.2]
    ])

    result = check_eigens(matrix)

    assert result["spectral_radius"] > 1
    assert sorted(result["eigenvalue_behavior"]) == [
        "Growing",
        "Persistent"
    ]

    assert sorted(result["eigenvalue_oscillating"]) == [
        False,
        False
    ]

def test_eigenvalue_oscillating_growth():
    matrix = np.array([
        [-1.0, 0.0],
        [0.0, 1.2]
    ])

    result = check_eigens(matrix)

    assert result["spectral_radius"] > 1
    assert sorted(result["eigenvalue_behavior"]) == [
        "Growing",
        "Persistent"
    ]

    assert sorted(result["eigenvalue_oscillating"]) == [
        False,
        True
    ]


def test_eigenvalue_oscillating_decay():
    matrix = np.array([
        [0.5, 0.0],
        [0.0, -0.5]
    ])

    result = check_eigens(matrix)

    assert result["spectral_radius"] < 1
    assert sorted(result["eigenvalue_behavior"]) == [
        "Decaying",
        "Decaying"
    ]

    assert sorted(result["eigenvalue_oscillating"]) == [
        False,
        True
    ]
