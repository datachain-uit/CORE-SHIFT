"""Training learners for course-quality coreset evaluation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

@dataclass(frozen=True)
class LearnerSpec:
    learner_id: str
    display_name: str
    role: str
    mandatory: bool
    supports_weight: bool
LEARNER_SPECS = {spec.learner_id: spec for spec in [LearnerSpec('lr', 'Logistic/Softmax Regression', 'linear sanity', True, True), LearnerSpec('xgb', 'XGBoost', 'confirmatory primary', True, True)]}
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {'xgb': {'max_depth': 6, 'learning_rate': 0.05, 'min_child_weight': 1, 'subsample': 0.8, 'colsample_bytree': 0.8, 'n_estimators': 1000, 'tree_method': 'hist', 'device': 'cpu'}, 'lr': {'solver': 'newton-cholesky', 'C': 0.1, 'tol': 0.0001, 'max_iter': 1000, 'standardize': True}}

def build_learner(learner_id: str, *, seed: int=42, n_classes: int | None=None, input_dim: int | None=None, params: dict[str, Any] | None=None, max_threads: int=4):
    if learner_id not in LEARNER_SPECS:
        raise KeyError(f'Unknown learner: {learner_id}')
    merged = {**DEFAULT_PARAMS.get(learner_id, {}), **(params or {})}
    if learner_id == 'lr':
        standardize = bool(merged.pop('standardize', False))
        if standardize:
            return StandardizedLogisticRegression(seed=seed, params=merged)
        return LogisticRegression(random_state=seed, **merged)
    if learner_id == 'xgb':
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise RuntimeError('Install xgboost to run XGBoost') from error
        return XGBClassifier(random_state=seed, n_jobs=max_threads, eval_metric='mlogloss', **merged)
    raise RuntimeError(f'{learner_id} is unavailable in this experiment')

class StandardizedLogisticRegression:

    def __init__(self, *, seed: int, params: dict[str, Any]) -> None:
        self.seed = seed
        self.params = dict(params)

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None=None) -> 'StandardizedLogisticRegression':
        self.scaler_ = StandardScaler()
        transformed = self.scaler_.fit_transform(np.asarray(X))
        self.model_ = LogisticRegression(random_state=self.seed, **self.params)
        self.model_.fit(transformed, y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        self.n_iter_ = self.model_.n_iter_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(self.scaler_.transform(np.asarray(X)))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(self.scaler_.transform(np.asarray(X)))
