"""Training course metrics for course-quality coreset evaluation."""
from __future__ import annotations
from typing import Any, Literal
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from ..data.labels import CLASSES, quality_class
PRIVATE_PREDICTION_COLUMNS = {'run_id', 'course_id', 'course_root_id', 'learner_id', 'phase', 'q_true', 'y_true', 'y_pred', 'p_E', 'p_G', 'p_A'}

def validate_private_predictions(frame: pd.DataFrame) -> dict[str, Any]:
    missing = sorted(PRIVATE_PREDICTION_COLUMNS - set(frame.columns))
    if missing:
        raise KeyError(f'Prediction schema is missing columns: {missing}')
    probabilities = frame[['p_E', 'p_G', 'p_A']].to_numpy(dtype=float)
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0) or (not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-06)):
        raise ValueError('Invalid E/G/A probabilities')
    if not set(frame['phase'].unique()) <= {'P1', 'P2', 'P3', 'P4'}:
        raise ValueError('Phase is outside P1-P4')
    if frame.duplicated(['run_id', 'course_id', 'learner_id', 'phase']).any():
        raise ValueError('Duplicate enrollment-phase prediction in the same run')
    _normalize_class_labels(frame['y_true'].to_numpy(), 'y_true')
    _normalize_class_labels(frame['y_pred'].to_numpy(), 'y_pred')
    return {'schema_version': 1, 'rows': int(len(frame)), 'run_ids': int(frame['run_id'].nunique()), 'row_level_visibility': 'private_only'}

def class_prevalence(labels: np.ndarray | pd.Series, weights: np.ndarray | pd.Series | None=None) -> dict[str, float]:
    normalized = _normalize_class_labels(np.asarray(labels), 'labels')
    if weights is None:
        values = np.ones(len(normalized), dtype=np.float64)
    else:
        values = np.asarray(weights, dtype=np.float64)
        if values.shape != normalized.shape:
            raise ValueError('Weights are not aligned with labels')
        if np.any(values < 0) or not np.all(np.isfinite(values)) or values.sum() <= 0:
            raise ValueError('Invalid prior weights')
    total = float(values.sum())
    return {label: float(values[normalized == label].sum() / total) for label in CLASSES}

def prior_correct_probabilities(probabilities: np.ndarray, source_prior: dict[str, float], target_prior: dict[str, float]) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(CLASSES):
        raise ValueError('Probabilities must have three E/G/A columns')
    if not np.all(np.isfinite(values)) or np.any(values < 0) or (not np.allclose(values.sum(axis=1), 1.0, atol=1e-06)):
        raise ValueError('Invalid input probabilities')
    source = _validated_prior(source_prior, 'source_prior')
    target = _validated_prior(target_prior, 'target_prior')
    if np.any((source == 0) & (target > 0)):
        raise ValueError('Source prior is zero for a class with positive target prior')
    ratio = np.divide(target, source, out=np.zeros_like(target), where=source > 0)
    corrected = values * ratio
    normalizer = corrected.sum(axis=1, keepdims=True)
    if np.any(normalizer <= 0) or not np.all(np.isfinite(normalizer)):
        raise ValueError('Prior correction produced probabilities that cannot be normalized')
    return corrected / normalizer

def prior_correct_predictions(predictions: pd.DataFrame, source_prior: dict[str, float], target_prior_by_phase: dict[str, dict[str, float]]) -> pd.DataFrame:
    validate_private_predictions(predictions)
    missing = sorted(set(('P1', 'P2', 'P3', 'P4')) - set(target_prior_by_phase))
    if missing:
        raise KeyError(f'Missing target prior for phase: {missing}')
    corrected = predictions.copy()
    labels = np.asarray(CLASSES, dtype=object)
    for phase in ('P1', 'P2', 'P3', 'P4'):
        mask = corrected['phase'].to_numpy() == phase
        if not np.any(mask):
            raise ValueError(f'Missing predictions for phase {phase}')
        probabilities = prior_correct_probabilities(corrected.loc[mask, ['p_E', 'p_G', 'p_A']].to_numpy(dtype=float), source_prior, target_prior_by_phase[phase])
        corrected.loc[mask, ['p_E', 'p_G', 'p_A']] = probabilities
        corrected.loc[mask, 'y_pred'] = labels[probabilities.argmax(axis=1)]
    return corrected

def class_conditional_means(train_enrollments: pd.DataFrame, *, q_col: str='q', y_col: str='y') -> dict[str, float]:
    means = train_enrollments.groupby(y_col)[q_col].mean().reindex(CLASSES)
    if means.isna().any():
        raise ValueError('Each class must have training enrollments')
    values = {label: float(means[label]) for label in CLASSES}
    if not values['E'] < values['G'] < values['A']:
        raise ValueError('Class means must satisfy mu_E < mu_G < mu_A')
    return values

def course_truth(enrollments: pd.DataFrame, *, course_col: str='course_id') -> pd.DataFrame:
    truth = enrollments.groupby(course_col)['q'].agg(Q_true='mean', n_learners='size')
    truth['Y_true'] = quality_class(truth['Q_true'].to_numpy())
    return truth

def course_estimates(predictions: pd.DataFrame, mu: dict[str, float], *, mode: Literal['pcc', 'cc']='pcc', course_col: str='course_id') -> pd.DataFrame:
    probabilities = predictions[['p_E', 'p_G', 'p_A']].to_numpy(dtype=float)
    if mode == 'cc':
        probabilities = np.eye(len(CLASSES))[probabilities.argmax(axis=1)]
    elif mode != 'pcc':
        raise ValueError(f'Invalid mode: {mode}')
    columns = [f'pihat_{label}' for label in CLASSES]
    prevalence = pd.DataFrame(probabilities, index=predictions[course_col].to_numpy(), columns=columns).groupby(level=0).mean()
    mu_vector = np.asarray([mu[label] for label in CLASSES], dtype=float)
    prevalence['Q_hat'] = prevalence[columns].to_numpy() @ mu_vector
    prevalence['Y_hat'] = quality_class(prevalence['Q_hat'].to_numpy())
    return prevalence

def course_level_endpoints(predictions: pd.DataFrame, mu: dict[str, float], *, n_min: int, mode: Literal['pcc', 'cc']='pcc') -> dict[str, Any]:
    validate_private_predictions(predictions)
    if n_min <= 0:
        raise ValueError('n_min must be positive and fixed before evaluation')
    per_phase: dict[str, dict[str, Any]] = {}
    for phase in ('P1', 'P2', 'P3', 'P4'):
        frame = predictions[predictions['phase'] == phase]
        if frame.empty:
            raise ValueError(f'Missing predictions for phase {phase}')
        y_true = _normalize_class_labels(frame['y_true'].to_numpy(), 'y_true')
        y_pred = _normalize_class_labels(frame['y_pred'].to_numpy(), 'y_pred')
        ul = float(f1_score(y_true, y_pred, labels=CLASSES, average='macro', zero_division=0))
        enrollment_truth = frame[['course_id', 'learner_id', 'q_true', 'y_true']].rename(columns={'q_true': 'q', 'y_true': 'y'})
        truth = course_truth(enrollment_truth)
        estimate = course_estimates(frame, mu, mode=mode)
        joined = truth.join(estimate, how='inner')
        eligible = joined[joined['n_learners'] >= n_min].copy()
        if eligible.empty:
            ec = None
            signed_error = None
            course_macro_f1 = None
        else:
            errors = eligible['Q_hat'] - eligible['Q_true']
            ec = float(errors.abs().mean())
            signed_error = float(errors.mean())
            course_macro_f1 = float(f1_score(eligible['Y_true'], eligible['Y_hat'], labels=CLASSES, average='macro', zero_division=0))
        per_phase[phase] = {'ul_macro_f1': ul, 'ec_mae_pcc' if mode == 'pcc' else 'ec_mae_cc': ec, 'signed_course_error': signed_error, 'course_macro_f1_sensitivity': course_macro_f1, 'eligible_courses': int(len(eligible)), 'all_courses': int(len(joined))}
    ec_key = 'ec_mae_pcc' if mode == 'pcc' else 'ec_mae_cc'
    ec_values = [row[ec_key] for row in per_phase.values() if row[ec_key] is not None]
    return {'schema_version': 1, 'mode': mode, 'n_min': int(n_min), 'per_phase': per_phase, 'ul_mean_p1_p4': float(np.mean([row['ul_macro_f1'] for row in per_phase.values()])), 'ul_p1_secondary': per_phase['P1']['ul_macro_f1'], 'ec_mean_p1_p4': float(np.mean(ec_values)) if len(ec_values) == 4 else None, 'ec_missing_phase_count': int(4 - len(ec_values))}

def _normalize_class_labels(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f'{name} must be a one-dimensional vector')
    if len(array) == 0:
        raise ValueError(f'{name} must not be empty')
    if np.issubdtype(array.dtype, np.number):
        numeric = array.astype(np.float64)
        if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.floor(numeric)):
            raise ValueError(f'{name} contains a noninteger class code')
        integer = numeric.astype(np.int64)
        if not set(np.unique(integer)) <= set(range(len(CLASSES))):
            raise ValueError(f'{name} contains a class code outside 0/1/2')
        return np.asarray(CLASSES, dtype=object)[integer]
    text = array.astype(str)
    unknown = sorted(set(text) - set(CLASSES))
    if unknown:
        raise ValueError(f'{name} contains a label outside E/G/A: {unknown}')
    return text.astype(object)

def _validated_prior(prior: dict[str, float], name: str) -> np.ndarray:
    if set(prior) != set(CLASSES):
        raise KeyError(f'{name} must contain exactly E/G/A')
    values = np.asarray([prior[label] for label in CLASSES], dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f'{name} is invalid')
    if not np.isclose(values.sum(), 1.0, atol=1e-08):
        raise ValueError(f'{name} must sum to 1')
    return values
