"""Training weights for course-quality coreset evaluation."""
from __future__ import annotations
import numpy as np

def balanced_class_weights(y_full_train: np.ndarray) -> dict[int, float]:
    labels, counts = np.unique(y_full_train, return_counts=True)
    total = len(y_full_train)
    return {int(label): total / (len(labels) * count) for label, count in zip(labels, counts)}

def effective_sample_weights(selected_y: np.ndarray, method_weights: np.ndarray, class_weights: dict[int, float] | None) -> np.ndarray:
    method_weights = np.asarray(method_weights, dtype=np.float64)
    if method_weights.shape != np.asarray(selected_y).shape:
        raise ValueError('Method weights are not aligned with selected_y')
    multipliers = np.ones(len(selected_y), dtype=np.float64)
    if class_weights:
        multipliers = np.asarray([class_weights[int(label)] for label in selected_y])
    result = method_weights * multipliers
    if np.any(result < 0) or not np.all(np.isfinite(result)) or result.sum() <= 0:
        raise ValueError('Invalid effective sample weights')
    return result * (len(result) / result.sum())

def sample_weight_diagnostics(weights: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError('Weights must be a nonempty one-dimensional vector')
    return {'count': int(len(values)), 'min': float(values.min()), 'max': float(values.max()), 'mean': float(values.mean()), 'sum': float(values.sum()), 'zero_count': int(np.count_nonzero(values == 0))}
