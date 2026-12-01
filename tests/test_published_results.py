"""Check scientific relationships in the published aggregate results."""
import csv
import json
import math
from pathlib import Path
from statistics import median

import pytest
from scipy.stats import spearmanr

from core_shift.statistics import holm_adjust

ROOT = Path(__file__).resolve().parents[1]


def records(name):
    with (ROOT / 'results' / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def test_null_centered_diagnostic_does_not_replace_confirmatory_inference():
    rows = records('power_and_null_bootstrap.csv')
    assert len(rows) == 10
    for endpoint in ['UL', 'EC']:
        family = [row for row in rows if row['endpoint'] == endpoint]
        assert len(family) == 5
        expected = holm_adjust({row['hypothesis']: float(row['p_null']) for row in family})
        for row in family:
            adjusted = float(row['p_holm_null'])
            assert adjusted == pytest.approx(expected[row['hypothesis']], abs=1e-15)
            assert row['decision_null_bootstrap'] == (
                'reject_null' if adjusted < .05 else 'do_not_reject_null'
            )
            assert row['confirmatory_result_changed'].lower() == 'false'
    diagnostic = next(row for row in rows if row['hypothesis'] == 'K3')
    confirmed = next(row for row in records('confirmatory_contrasts.csv')
                     if row['learner'] == 'xgb' and row['hypothesis'] == 'K3')
    assert round(float(diagnostic['p_holm_null']), 3) == .047
    assert round(float(confirmed['p_holm']), 3) == .215
    assert float(diagnostic['p_holm_null']) < .05 < float(confirmed['p_holm'])


def test_dev_test_ranks_include_full_training_for_both_learners():
    rows = records('dev_performance.csv')
    assert len(rows) == 36
    for learner, expected in [('xgb', .38), ('lr', .68)]:
        family = [row for row in rows if row['learner'] == learner]
        assert len({row['method_id'] for row in family}) == 18
        assert sum(row['method_id'] == 'c00_full_train' for row in family) == 1
        correlation = spearmanr(
            [float(row['dev_log_loss']) for row in family],
            [float(row['test_log_loss']) for row in family],
        ).statistic
        assert round(float(correlation), 2) == expected


def test_dev_constant_loss_is_cross_entropy_of_published_class_counts():
    data = json.loads((ROOT / 'results/constant_predictor.json').read_text())
    counts = data['dev_enrollment_counts_EGA']
    assert sum(counts) == data['dev_n_enrollments']
    loss = -sum(count / sum(counts) * math.log(prior)
                for count, prior in zip(counts, data['prior_EGA']))
    assert data['dev_log_loss_mean_P1_P4'] == pytest.approx(loss, abs=1e-15)
    full = next(row for row in records('dev_performance.csv')
                if row['learner'] == 'xgb' and row['method_id'] == 'c00_full_train')
    margin = .05 * (loss - float(full['dev_log_loss']))
    assert round(margin, 3) == .010


def test_break_even_uses_selection_and_xgb_fit_component_medians():
    rows = records('resource_costs.csv')
    subset = [row for row in rows if row['learner_id'] == 'xgb'
              and row['method_id'] == 'skq_pc_sqrt' and float(row['budget_ratio']) == .005]
    full = [row for row in rows if row['learner_id'] == 'xgb'
            and row['method_id'] == 'c00_full_train']
    assert len(subset) == 5 and len(full) == 3
    selection = median(float(row['selection_seconds']) for row in subset)
    subset_fit = median(float(row['fit_seconds']) for row in subset)
    full_fit = median(float(row['fit_seconds']) for row in full)
    assert round(selection, 3) == 10.355
    assert round(subset_fit, 3) == .518
    assert round(full_fit, 3) == 8.209
    assert full_fit > subset_fit
    assert round(selection / (full_fit - subset_fit), 2) == 1.35
