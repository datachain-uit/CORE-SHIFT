"""Synthetic scientific contract tests."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from core_shift.methods.registry import build_selector
from core_shift.methods.proposed.component_controls import A2, A4, C03_MATCHED, ClassOnlySKQPC, derive_phase_class_selection, resolve_ablation_options

def pool():
    X = np.random.default_rng(209).normal(size=(160, 5)).astype(np.float32)
    y = np.tile(np.r_[np.zeros(32, dtype=int), np.ones(8, dtype=int)], 4)
    phase = np.repeat(np.arange(4), 40)
    return (X, y, phase, np.arange(160))

def options(source):
    return {'source_method': source, 'n_components': 16, 'max_cells_per_stratum': 4, 'allocation_policy': 'sqrt_floor' if source.endswith('sqrt') else 'proportional', 'allocation_floor': 1}

@pytest.mark.parametrize('source', ['skq_pc', 'skq_pc_sqrt', 'skq_pc_lrq_sq'])
def test_a2_is_exact_class_only_engine_with_same_source_options(source):
    X, y, phase, rows = pool()
    extra = {'query_features': np.linspace(-1, 1, len(y))[:, None]} if 'lrq' in source else {}
    actual = build_selector(A2, 11, options=options(source)).select(X, y, 0.2, phases=phase, row_ids=rows, **extra)
    expected = build_selector(source, 11, options=options(source)).select(X, y, 0.2, phases=np.full(len(y), 'all_phases', dtype=object), row_ids=rows, **extra)
    assert actual.status == expected.status == 'success'
    np.testing.assert_array_equal(actual.indices, expected.indices)
    np.testing.assert_allclose(actual.weights, expected.weights)
    assert actual.method_id == A2 and actual.diagnostics['n_strata'] == 2
    assert actual.diagnostics['stratification'] == 'class_only'
    assert actual.diagnostics['phase_mass_preservation_required'] is False
    for label in np.unique(y):
        assert np.isclose(actual.weights[y[actual.indices] == label].sum(), np.sum(y == label))

@pytest.mark.parametrize('source', ['skq_pc', 'skq_pc_sqrt', 'skq_pc_lrq_sq'])
def test_a4_and_c03_preserve_exact_source_quota_mass_and_source_bytes(source, monkeypatch):
    X, y, phase, rows = pool()
    extra = {'query_features': np.linspace(-1, 1, len(y))[:, None]} if 'lrq' in source else {}
    base = build_selector(source, 11, options=options(source)).select(X, y, 0.2, phases=phase, row_ids=rows, **extra)
    assert base.status == 'success'
    original_indices, original_weights = (base.indices.copy(), base.weights.copy())
    import core_shift.methods.proposed.skq_pc as engine
    monkeypatch.setattr(engine, 'solve_simplex_mean_match', lambda *a, **k: pytest.fail('derived method must not call QP'))
    for method in (A4, C03_MATCHED):
        actual = derive_phase_class_selection(method, base, y, phase, 0.2, seed=29)
        assert actual.status == 'success' and len(np.unique(actual.indices)) == 32
        assert actual.diagnostics['source_quota_matched'] is True
        assert actual.diagnostics['qp_applied_in_derived_step'] is False
        assert actual.diagnostics['source_qp_cost_already_incurred'] is True
        assert actual.timings['total'] >= actual.timings['source_selection']
        for p in np.unique(phase):
            for label in np.unique(y):
                population = (phase == p) & (y == label)
                selected = population[actual.indices]
                assert selected.sum() == population[base.indices].sum()
                assert np.isclose(actual.weights[selected].sum(), population.sum())
                assert len(np.unique(actual.weights[selected])) == 1
        if method == A4:
            np.testing.assert_array_equal(actual.indices, base.indices)
        else:
            repeat = derive_phase_class_selection(method, base, y, phase, 0.2, seed=29)
            np.testing.assert_array_equal(actual.indices, repeat.indices)
    np.testing.assert_array_equal(base.indices, original_indices)
    np.testing.assert_array_equal(base.weights, original_weights)

def test_ablation_options_fail_closed_instead_of_using_default_winner():
    with pytest.raises(ValueError, match='explicit'):
        resolve_ablation_options(A2, {})
    with pytest.raises(ValueError, match='only source_method'):
        resolve_ablation_options(A2, {A2: {'source_method': 'skq_pc', 'n_components': 999}, 'skq_pc': {}})
    with pytest.raises(ValueError, match='declared'):
        resolve_ablation_options(A2, {A2: {'source_method': 'skq_pc'}})
    table = {A2: {'source_method': 'skq_pc_sqrt'}, 'skq_pc_sqrt': {'allocation_floor': 7}}
    assert resolve_ablation_options(A2, table)['allocation_floor'] == 7

def test_missing_phase_budget_and_source_coverage_are_not_silently_repaired():
    X, y, phase, rows = pool()
    assert ClassOnlySKQPC(11, options('skq_pc')).select(X, y, 0.2).status == 'blocked'
    base = build_selector('skq_pc', 11, options=options('skq_pc')).select(X, y, 0.2, phases=phase, row_ids=rows)
    assert derive_phase_class_selection(A4, base, y, phase, 0.3, seed=11).status == 'blocked'
    assert derive_phase_class_selection(A4, base, y, None, 0.2, seed=11).status == 'blocked'
