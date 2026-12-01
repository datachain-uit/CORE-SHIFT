"""Methods base for course-quality coreset evaluation."""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from .result import SelectionResult

class BaseSelector(ABC):
    method_id: str

    def __init__(self, seed: int=11):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    @abstractmethod
    def select(self, X_train: np.ndarray, y_train: np.ndarray, budget_ratio: float, **kwargs) -> SelectionResult:
        raise NotImplementedError

    @staticmethod
    def validate_input(X_train: np.ndarray, y_train: np.ndarray, budget_ratio: float) -> None:
        if X_train.ndim != 2 or y_train.ndim != 1 or len(X_train) != len(y_train):
            raise ValueError('X_train must be two-dimensional with an aligned one-dimensional y_train')
        if not 0 < budget_ratio <= 1:
            raise ValueError('budget_ratio must be in (0,1]')
