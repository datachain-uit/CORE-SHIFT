"""Methods contracts for course-quality coreset evaluation."""
from __future__ import annotations
import numpy as np

class BudgetInfeasibleError(RuntimeError):
    pass

def exact_budget_size(n_samples: int, budget_ratio: float) -> int:
    if n_samples <= 0 or not 0 < budget_ratio <= 1:
        raise ValueError('Invalid n_samples or budget_ratio')
    return max(1, int(round(n_samples * float(budget_ratio))))

def validate_exact_selection(indices: np.ndarray, n_samples: int, expected: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) != expected:
        raise ValueError(f'The selected row count is {len(indices)}, requires exactly {expected}')
    if len(np.unique(indices)) != len(indices):
        raise ValueError('Selection contains duplicate rows')
    if indices.size and (indices.min() < 0 or indices.max() >= n_samples):
        raise ValueError('Selection contains indices outside the training set')
    return indices
