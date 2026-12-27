"""Finite hard budgets and terminal quadratic validation loss. NumPy only.

All expectations use finite recurrences, not sampled trajectories. The virtual
cost units, linear teacher and noise law are illustrative, not GPU measurements.
"""
from fractions import Fraction
from math import ceil
from pathlib import Path
import json

import numpy as np


FEATURES = np.array([[1., 0.], [0., 1.], [1., 1.]])
HESSIANS = FEATURES[:, :, None] * FEATURES[:, None, :]
H = HESSIANS.mean(0)
H_VAL = np.diag([2., 1.])
THETA_STAR = np.array([1., -.5])
ETA = .5
D = np.eye(2) - ETA * H
H_MAX = 5
Q = Fraction(1, 3)
S, R = Fraction(3, 4), Fraction(1, 5)
RHO = (1 - S + S * Q) * (1 - R + R / Q)


def stopped_moments(budget, q):
    """1, 3, 5 cost units. Only a 5-unit round has a nonzero correction.

    p[b] = Pr(S_n=b), m[b] = E[number of 5-unit rounds * 1{S_n=b}].
    Multiply by Pr(X_{n+1} > budget-b) to retain exactly N=n.
    """
    assert budget > 3 * H_MAX and 0 < q <= 1
    law = [(1, 1 - q), (3, q / 2), (5, q / 2)]
    stop = sum(prob * (np.arange(budget + 1) + cost > budget)
               for cost, prob in law)
    p = np.zeros(budget + 1)
    p[0] = 1.
    m = np.zeros_like(p)
    mass = mean_n = alpha = beta = 0.
    for n in range(1, budget + 1):
        pn, mn = np.zeros_like(p), np.zeros_like(m)
        for cost, prob in law:
            pn[cost:] += prob * p[:-cost]
            mn[cost:] += prob * m[:-cost]
            if cost == 5:
                mn[cost:] += prob * p[:-cost]
        p, m = pn, mn
        w = float(p @ stop)
        mass += w
        mean_n += n * w
        alpha += w / n
        beta += float(m @ stop) / n**2
    assert abs(mass - 1) < 1e-11
    # Conditional gradient covariance is alpha * Cov(H_i e) + gamma * H.
    gamma = alpha + beta / (2 * q**2)
    return dict(budget=budget, q=q, mean_n=mean_n, alpha=alpha, beta=beta,
                gamma=gamma, probability_mass=mass)


def feature_variance(matrix):
    centered = HESSIANS - H
    return (centered @ matrix @ centered).mean(0)


def run(budget, steps):
    b1 = ceil(RHO * (budget + 2 * H_MAX) + 3 * H_MAX)
    base = stopped_moments(budget, 1.)
    new = stopped_moments(b1, float(Q))
    # Exact finite covariance dominance for this example, independent of theta.
    assert new['alpha'] <= base['alpha'] and new['gamma'] <= base['gamma']
    assert RHO * (budget + 2 * H_MAX) <= b1 - 3 * H_MAX
    # W[t] is the Hessian of baseline expected validation loss-to-go.
    W = [None] * (steps + 1)
    W[steps] = H_VAL
    constant = 0.
    for t in reversed(range(steps)):
        w = W[t + 1]
        W[t] = D.T @ w @ D + ETA**2 * base['alpha'] * feature_variance(w)
        constant += .5 * ETA**2 * base['gamma'] * np.trace(w @ H)
        assert np.linalg.eigvalsh(W[t]).min() >= -1e-13
    # Forward second moments, initialized at theta_0 = 0.
    init = np.outer(THETA_STAR, THETA_STAR)
    moments = [init, init]
    diff = 0.
    for t in range(steps):
        F = feature_variance(moments[1])
        covariance_gap = ((new['alpha'] - base['alpha']) * F
                          + (new['gamma'] - base['gamma']) * H)
        diff += .5 * ETA**2 * np.trace(W[t + 1] @ covariance_gap)
        moments = [D @ state @ D.T + ETA**2 * (
            design['alpha'] * feature_variance(state) + design['gamma'] * H)
            for state, design in zip(moments, (base, new))]
    l0, l1 = [float(.5 * np.trace(H_VAL @ state)) for state in moments]
    check0 = float(.5 * np.trace(W[0] @ init) + constant)
    error = max(abs(check0 - l0), abs(l1 - l0 - diff))
    assert error < 1e-12 and l1 <= l0
    return dict(steps=steps, baseline=base, corrected=new,
                baseline_total_budget=steps * budget, corrected_total_budget=steps * b1,
                budget_saving=1 - b1 / budget,
                baseline_loss=l0, corrected_loss=l1, gap_by_bellman=float(diff),
                max_identity_error=float(error))


if __name__ == '__main__':
    # Use a grid to show both the small-budget overhead and its large-B limit.
    runs = [run(b, k) for b in (50, 100, 200, 400, 800) for k in (1, 5, 20, 50)]
    result = dict(cost_variance_ratio_bound=float(RHO), runs=runs)
    Path(__file__).with_name('results.json').write_text(
        json.dumps(result, indent=2) + '\n', encoding='utf8')
    for r in runs:
        if r['steps'] == 20:
            print(r['baseline']['budget'], r['corrected']['budget'],
                  f"{r['budget_saving']:.2%}", r['baseline_loss'], r['corrected_loss'])
    print('Max identity error:', max(r['max_identity_error'] for r in runs))
