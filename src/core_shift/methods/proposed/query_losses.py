"""Methods proposed query losses for course-quality coreset evaluation."""
from __future__ import annotations
from typing import Iterable
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

def make_oof_query_losses(X: np.ndarray, y: np.ndarray, learner_ids: Iterable[str], *, seed: int, folds: int=5, max_threads: int=4) -> tuple[np.ndarray, dict]:
    X = np.asarray(X)
    y = np.asarray(y, dtype=np.int64)
    labels, counts = np.unique(y, return_counts=True)
    n_splits = min(int(folds), int(counts.min()))
    if n_splits < 2:
        raise ValueError('Insufficient samples per class for out-of-fold query losses')
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    columns = []
    used = []
    for learner_id in learner_ids:
        prototype = _query_learner(learner_id, seed, max_threads)
        probability = np.zeros((len(y), len(labels)), dtype=np.float64)
        for train_idx, hold_idx in splitter.split(X, y):
            model = clone(prototype)
            model.fit(X[train_idx], y[train_idx])
            fold_prob = model.predict_proba(X[hold_idx])
            aligned = np.zeros((len(hold_idx), len(labels)), dtype=np.float64)
            for column, label in enumerate(model.classes_):
                aligned[:, int(np.flatnonzero(labels == label)[0])] = fold_prob[:, column]
            probability[hold_idx] = aligned
        true_columns = np.searchsorted(labels, y)
        loss = -np.log(np.clip(probability[np.arange(len(y)), true_columns], 1e-12, 1.0))
        columns.append(loss)
        used.append(learner_id)
    raw = np.column_stack(columns)
    mean = raw.mean(axis=0)
    scale = raw.std(axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = (raw - mean) / scale
    return (standardized.astype(np.float32), {'query_learners': used, 'oof_folds': n_splits, 'loss': 'negative log probability of true label', 'mean': mean.tolist(), 'scale': scale.tolist()})

def _query_learner(learner_id: str, seed: int, max_threads: int):
    if learner_id == 'lr':
        return LogisticRegression(max_iter=1500, solver='lbfgs', random_state=seed)
    if learner_id == 'rf':
        return RandomForestClassifier(n_estimators=200, max_features='sqrt', random_state=seed, n_jobs=max_threads)
    if learner_id == 'xgb':
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise RuntimeError('The query portfolio requires xgboost') from error
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=max_threads, eval_metric='mlogloss')
    raise KeyError(f'Unknown query learner: {learner_id}')
