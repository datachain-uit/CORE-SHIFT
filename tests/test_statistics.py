"""Synthetic scientific contract tests."""
import json
import numpy as np
import pytest
from core_shift.statistics import family_bootstrap_delta, holm_adjust

def toy(shift=0.0, sa=5, sb=3):
    rng = np.random.default_rng(12)
    family = np.repeat(np.arange(12), 12)
    phase = np.tile(np.repeat(['P1', 'P2', 'P3', 'P4'], 3), 12)
    base = rng.uniform(0.1, 0.7, len(family))
    a = base + shift + rng.normal(0, 0.005, (sa, len(base)))
    b = base + rng.normal(0, 0.005, (sb, len(base)))
    return (a, b, family, phase)

def direct_ul(values, phase):
    return np.mean([np.mean([row[phase == p].mean() for p in np.unique(phase)]) for row in values])

def test_unequal_seed_counts_and_direct_point():
    a, b, f, p = toy(0.04)
    result = family_bootstrap_delta(a, b, f, p, n_boot=300, seed=8, margin=0.1)
    assert result['seeds_a'] == 5 and result['seeds_b'] == 3
    assert result['point'] == pytest.approx(direct_ul(a, p) - direct_ul(b, p), abs=1e-12)
    assert result['lo'] > 0 and result['p_one_sided'] > 0.99
    assert result['p_noninferiority'] == pytest.approx(1 / 301)

def test_same_rng_same_bootstrap_and_joint_family_draws():
    a, b, f, p = toy(-0.03)
    one = family_bootstrap_delta(a, b, f, p, n_boot=200, seed=5)
    two = family_bootstrap_delta(a, b, f, p, n_boot=200, seed=5)
    assert one == two
    fam = np.unique(f)
    rng = np.random.default_rng(5)
    draws = []
    for _ in range(200):
        sampled = rng.integers(0, len(fam), len(fam))
        weights = np.bincount(sampled, minlength=len(fam))[f]
        ua = np.mean([np.mean([np.average(row[p == ph], weights=weights[p == ph]) for ph in np.unique(p)]) for row in a])
        ub = np.mean([np.mean([np.average(row[p == ph], weights=weights[p == ph]) for ph in np.unique(p)]) for row in b])
        draws.append(ua - ub)
    assert [one['lo'], one['hi']] == pytest.approx(np.quantile(draws, [0.025, 0.975]), abs=1e-12)

def test_identical_methods_and_one_seed_reference():
    a, _, f, p = toy(sa=1, sb=1)
    result = family_bootstrap_delta(a, a, f, p, n_boot=20)
    assert result['point'] == result['lo'] == result['hi'] == 0
    assert result['p_one_sided'] == result['p_two_sided'] == 1

@pytest.mark.parametrize('change', ['shape', 'nan', 'empty', 'bootstrap'])
def test_invalid_bootstrap_contracts(change):
    a, b, f, p = toy()
    kwargs = {'n_boot': 20}
    if change == 'shape':
        b = b[:, :-1]
    elif change == 'nan':
        a[0, 0] = np.nan
    elif change == 'empty':
        f = f[:0]
        p = p[:0]
        a = a[:, :0]
        b = b[:, :0]
    else:
        kwargs['n_boot'] = 1
    with pytest.raises(ValueError):
        family_bootstrap_delta(a, b, f, p, **kwargs)

def test_holm_known_values_and_invalid_p():
    assert holm_adjust({'K1': 0.01, 'K2': 0.04, 'K3': 0.03}) == pytest.approx({'K1': 0.03, 'K3': 0.06, 'K2': 0.06})
    with pytest.raises(ValueError):
        holm_adjust({'bad': float('nan')})
