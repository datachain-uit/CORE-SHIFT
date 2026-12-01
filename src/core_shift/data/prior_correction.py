"""Data prior correction for course-quality coreset evaluation."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import log_loss
PHASES = ('P1', 'P2', 'P3', 'P4')
LABELS = [0, 1, 2]

def _prior(y, w) -> np.ndarray:
    y = np.asarray(y)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    mass = np.array([w[y == k].sum() for k in LABELS], float)
    return mass / mass.sum() if mass.sum() > 0 else np.full(3, np.nan)

def phase_source_priors(y, phase, weights=None) -> dict:
    y, phase = (np.asarray(y), np.asarray(phase))
    w = None if weights is None else np.asarray(weights, float)
    by_phase = {ph: _prior(y[phase == ph], None if w is None else w[phase == ph]) for ph in PHASES}
    return {'global': _prior(y, w), 'by_phase': by_phase}

def _ok(p) -> bool:
    p = np.asarray(p, float)
    return bool(p.shape == (3,) and np.isfinite(p).all() and (p > 0).all())

def _correct(proba, source, target):
    q = np.asarray(proba, float) * (np.asarray(target, float) / np.asarray(source, float))
    return q / q.sum(axis=1, keepdims=True)

def _ul_corrected(proba_by_phase, y_by_phase, source_by_phase, target_prior_by_phase) -> dict:
    per = {ph: float(log_loss(y_by_phase[ph], _correct(proba_by_phase[ph], source_by_phase[ph], target_prior_by_phase[ph]), labels=LABELS)) for ph in PHASES}
    return {'ul': float(np.mean(list(per.values()))), 'per_phase': per}

def ul_a8_by_phase(proba_by_phase: dict, y_by_phase: dict, priors: dict, target_prior_by_phase: dict) -> dict:
    raw = {ph: float(log_loss(y_by_phase[ph], proba_by_phase[ph], labels=LABELS)) for ph in PHASES}
    out = {'ul_raw': float(np.mean(list(raw.values()))), 'per_phase_raw': raw, 'ul_a8_global': None, 'ul_a8_phase': None}
    g = priors['global']
    if _ok(g):
        r = _ul_corrected(proba_by_phase, y_by_phase, {ph: g for ph in PHASES}, target_prior_by_phase)
        out.update(ul_a8_global=r['ul'], per_phase_a8_global=r['per_phase'], ul_decision=r['ul'], decision_basis='A8_global')
    else:
        out.update(ul_decision=out['ul_raw'], decision_basis='raw_missing_class')
    by_phase = priors.get('by_phase') or {}
    if all((_ok(by_phase.get(ph, [np.nan])) for ph in PHASES)):
        r = _ul_corrected(proba_by_phase, y_by_phase, by_phase, target_prior_by_phase)
        out.update(ul_a8_phase=r['ul'], per_phase_a8_phase=r['per_phase'], a8_phase_basis='phase')
    else:
        out['a8_phase_basis'] = 'undefined_empty_phase_class_cell'
    return out
