import numpy as np
import pytest

import market_maker as mm

M = mm.Market(limit=6)


def test_exact_score_matches_simulation():
    for policy in (mm.rule(M, 2.5), mm.rule(M, 2.5, 0.3, 0.5)):
        exact = mm.evaluate(M, policy)["score"]
        sim, se = mm.simulate(M, policy, steps=5000, paths=400)
        assert abs(sim - exact) < 4 * se


def test_bellman_value_equals_exact_score_of_its_policy():
    policy, value = mm.solve(M)
    assert mm.evaluate(M, policy)["score"] == pytest.approx(value, abs=1e-8)


def test_no_simple_rule_beats_the_optimum():
    _, value = mm.solve(M)
    rng = np.random.default_rng(1)
    for _ in range(200):
        r = mm.rule(M, rng.uniform(0, 6), rng.uniform(0, 1), rng.uniform(0, 3))
        assert mm.evaluate(M, r)["score"] <= value + 1e-9


def test_optimal_quotes_are_symmetric():
    policy, _ = mm.solve(M)
    for (q, s), (bid, ask) in policy.items():
        if abs(q) < M.limit:
            assert policy[-q, -s] == (ask, bid)


def test_closed_form_when_risk_neutral_and_uninformed():
    # With no risk, signal or adverse jump, each side maximises d * exp(-k d), so d = 1/k.
    policy, _ = mm.solve(mm.with_changes(M, phi=0, mu=0, beta=0, kappa=0, limit=40))
    assert policy[0, 0] == (2.0, 2.0)
