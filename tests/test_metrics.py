import numpy as np

from cllearn.metrics import compute_metrics, fill_accuracy_matrix


def test_metrics_on_known_matrix():
    matrix = np.array(
        [
            [0.90, np.nan, np.nan],
            [0.80, 0.85, np.nan],
            [0.70, 0.80, 0.90],
        ]
    )
    result = compute_metrics(matrix)
    assert np.isclose(result["ACC"], 0.80)
    assert np.isclose(result["BWT"], -0.125)
    assert np.isclose(result["Forgetting"], 0.125)


def test_single_task_metrics():
    result = compute_metrics(np.array([[0.75]]))
    assert np.isclose(result["ACC"], 0.75)
    assert result["BWT"] == 0.0
    assert result["Forgetting"] == 0.0


def test_fill_accuracy_matrix():
    matrix = fill_accuracy_matrix([[0.9], [0.8, 0.85]], num_tasks=3)
    assert matrix.shape == (3, 3)
    assert np.isnan(matrix[2, 2])
    assert np.isclose(matrix[1, 0], 0.8)
