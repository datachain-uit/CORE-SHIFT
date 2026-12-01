"""Paired family bootstrap with fixed model and selector seeds.

Inputs are seed-by-row losses. Every draw resamples whole course families
jointly across observation points; seeds are averaged without resampling.
The two methods may have different numbers of fixed model seeds. The same
estimator applies to course errors with eligible course-family metadata.
Holm adjustment is applied to each prespecified family of hypotheses separately.
"""
from __future__ import annotations
import math
import numpy as np

def family_bootstrap_delta(loss_a, loss_b, family, phase, n_boot=2000, seed=20261102, ci=0.95, margin=None):
    a, b = (np.atleast_2d(np.asarray(loss_a, float)), np.atleast_2d(np.asarray(loss_b, float)))
    family, phase = (np.asarray(family), np.asarray(phase))
    if a.ndim != 2 or b.ndim != 2 or (not len(a)) or (not len(b)) or (not len(family)) or (family.ndim != 1) or (phase.shape != family.shape) or (a.shape[1] != len(family)) or (b.shape[1] != len(family)) or (not np.isfinite(a).all()) or (not np.isfinite(b).all()):
        raise ValueError('Require finite seed×row arrays on identical nonempty rows')
    if n_boot < 2 or not 0 < ci < 1 or (margin is not None and (not math.isfinite(margin))):
        raise ValueError('Invalid bootstrap specification')
    fam, fi = np.unique(family, return_inverse=True)
    phases, pi = np.unique(phase, return_inverse=True)
    counts = np.zeros((len(fam), len(phases)))
    np.add.at(counts, (fi, pi), 1.0)

    def sums(values):
        out = np.zeros((len(values), len(fam), len(phases)))
        for s, row in enumerate(values):
            np.add.at(out[s], (fi, pi), row)
        return out
    sa, sb = (sums(a), sums(b))

    def delta(weights):
        den = weights @ counts
        if np.any(den <= 0):
            raise ValueError('A bootstrap draw has no rows in a phase')
        ua = (np.einsum('bf,sfp->bsp', weights, sa) / den[:, None, :]).mean(axis=2).mean(axis=1)
        ub = (np.einsum('bf,sfp->bsp', weights, sb) / den[:, None, :]).mean(axis=2).mean(axis=1)
        return ua - ub
    point = float(delta(np.ones((1, len(fam))))[0])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(fam), size=(n_boot, len(fam)))
    weights = np.stack([np.bincount(row, minlength=len(fam)) for row in draws]).astype(float)
    boot = delta(weights)
    q = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot, [q, 1 - q])
    kle, kge = (int(np.sum(boot <= 0)), int(np.sum(boot >= 0)))
    result = {'point': point, 'lo': float(lo), 'hi': float(hi), 'p_one_sided': (kge + 1) / (n_boot + 1), 'p_two_sided': min(1.0, 2 * min(kle + 1, kge + 1) / (n_boot + 1)), 'n_boot': int(n_boot), 'seed': int(seed), 'n_families': len(fam), 'n_phases': len(phases), 'seeds_a': len(a), 'seeds_b': len(b)}
    if margin is not None:
        result.update(margin=float(margin), p_noninferiority=(int(np.sum(boot >= margin)) + 1) / (n_boot + 1))
    return result

def holm_adjust(pvals):
    if any((not math.isfinite(float(p)) or not 0 <= float(p) <= 1 for p in pvals.values())):
        raise ValueError('Holm needs finite p in [0,1]')
    items = sorted(pvals.items(), key=lambda item: (item[1], item[0]))
    adjusted, running = ({}, 0.0)
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * float(p)))
        adjusted[key] = running
    return adjusted
