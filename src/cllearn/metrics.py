"""Class-incremental learning metrics.

``acc_matrix[i, j]`` is the accuracy on task ``j`` after the model has been
trained through task ``i``.  Entries with ``j > i`` are unseen and should be
``NaN``.
"""
from __future__ import annotations

import numpy as np


def compute_metrics(acc_matrix: np.ndarray) -> dict[str, float]:
    matrix = np.asarray(acc_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"acc_matrix must be square, got shape {matrix.shape}")

    num_tasks = matrix.shape[0]
    last = matrix[num_tasks - 1, :num_tasks]
    if np.isnan(last).any():
        raise ValueError("The last row of acc_matrix must be fully evaluated")

    acc = float(np.mean(last))
    if num_tasks == 1:
        return {"ACC": acc, "BWT": 0.0, "Forgetting": 0.0}

    bwt_terms = []
    forgetting_terms = []
    for task_id in range(num_tasks - 1):
        diagonal = matrix[task_id, task_id]
        final = matrix[num_tasks - 1, task_id]
        if np.isnan(diagonal) or np.isnan(final):
            raise ValueError(f"Missing accuracy for task {task_id}")
        bwt_terms.append(final - diagonal)
        best_after_learning = np.nanmax(matrix[task_id:, task_id])
        forgetting_terms.append(best_after_learning - final)

    return {
        "ACC": acc,
        "BWT": float(np.mean(bwt_terms)),
        "Forgetting": float(np.mean(forgetting_terms)),
    }


def fill_accuracy_matrix(rows: list[list[float]], num_tasks: int) -> np.ndarray:
    """Build a NaN-padded accuracy matrix from per-task evaluation rows."""
    matrix = np.full((num_tasks, num_tasks), np.nan, dtype=float)
    for i, row in enumerate(rows):
        if len(row) != i + 1:
            raise ValueError(
                f"Row {i} should contain {i + 1} accuracies, got {len(row)}"
            )
        matrix[i, : i + 1] = row
    return matrix
