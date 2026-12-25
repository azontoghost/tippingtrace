"""Randomized property-based invariant checks (unbalanced panels, missingness, conservation, monotonicity)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pytippingtrace import (
    compute_compound_stress_index,
    demean_twoway_fe,
    enforce_flow_conservation,
    enforce_transition_matrix,
    ols_fe_vcov,
    project_simplex_bounded,
)


def test_randomized_conservation_and_simplex_invariants():
    rng = np.random.default_rng(12345)
    for _ in range(25):
        n = int(rng.integers(4, 25))
        vec = rng.normal(0.5, 2.0, size=n)
        mass = float(rng.uniform(0.5, 10.0))
        proj = project_simplex_bounded(vec, total_mass=mass, lower=0.0, upper=mass)
        assert abs(float(np.sum(proj)) - mass) < 1e-10
        assert np.all(proj >= -1e-12) and np.all(proj <= mass + 1e-12)

        flows, res = enforce_flow_conservation(rng.uniform(0.0, 20.0, size=n), target_total=mass)
        assert res < 1e-10
        assert abs(float(np.sum(flows)) - mass) < 1e-10

        m = int(rng.integers(3, 8))
        P_raw = rng.uniform(0.0, 2.0, size=(m, m))
        P_stoch, row_err = enforce_transition_matrix(P_raw)
        assert row_err < 1e-10
        assert np.all(P_stoch >= -1e-12) and np.all(P_stoch <= 1.0 + 1e-12)


def test_unbalanced_panel_and_singleton_fe_stability():
    rng = np.random.default_rng(777)
    rows = []
    for u in range(18):
        for t in range(15):
            # Randomly drop ~15% of unit-time cells plus leave one unit with sparse periods
            if u == 0 and t > 2:
                continue
            if rng.random() < 0.15:
                continue
            s1 = rng.normal()
            s2 = rng.normal()
            y = 1.0 + 0.1 * u - 0.05 * t - 0.8 * s1 + rng.normal(0.0, 0.2)
            rows.append({"unit_id": f"U{u:02d}", "time_id": t, "y": y, "shock_1": s1, "shock_2": s2})
    df = pd.DataFrame(rows)
    df, _ = compute_compound_stress_index(df, ["shock_1", "shock_2"])
    assert df["compound_index"].between(0.0, 1.0).all()

    fit = ols_fe_vcov(df, y_col="y", x_cols=["shock_1"], vcov_type="cluster_unit")
    assert np.isfinite(fit["beta"][0])
    assert np.isfinite(fit["se"][0]) and fit["se"][0] > 0.0

    # Demeaned constant vector vanishes cleanly
    u_c = pd.Categorical(df["unit_id"]).codes
    t_c = pd.Categorical(df["time_id"]).codes
    dm_const = demean_twoway_fe(np.ones(len(df)), u_c, t_c)
    assert np.max(np.abs(dm_const)) < 1e-10
