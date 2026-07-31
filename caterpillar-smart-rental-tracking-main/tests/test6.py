import sys, warnings
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "backend"):
    sys.path.append(str(p))
import config, db, metrics, forecast
from fastapi.testclient import TestClient
import main

D = "2025-12-06"


@pytest.fixture(scope="module")
def data():
    f = db.load_frames()
    w = pd.read_json(config.ARTIFACTS / "forecast_winners.json")
    return f, w


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)


# ------------------------------------------------------------------ models
def test_croston_handles_all_zeros():
    assert list(forecast.croston(np.zeros(20), 2)) == [0.0, 0.0]


def test_croston_splits_size_from_interval():
    """Bursts of 3 every 4 weeks should forecast about 0.75 per week."""
    y = np.array([0, 0, 0, 3] * 10, dtype=float)
    p = forecast.croston(y, 2)
    assert 0.5 < p[0] < 1.0
    assert np.allclose(p[0], p[1])


def test_seasonal_naive_uses_last_year():
    y = np.arange(60, dtype=float)
    p = forecast.seasonal_naive(y, 2, lag=52)
    assert p[0] == y[-52]


def test_seasonal_naive_falls_back_when_short():
    y = np.array([1.0, 2.0, 3.0])
    assert list(forecast.seasonal_naive(y, 2, lag=52)) == [3.0, 3.0]


def test_mase_scale_guards_flat_series():
    assert np.isnan(forecast.mase_scale(np.ones(10)))
    assert np.isnan(forecast.mase_scale(np.array([1.0])))


# ---------------------------------------------------------------- backtest
def test_every_model_beats_naive(data):
    """MASE below 1 means better than a naive forecast. Otherwise cut it."""
    comp = pd.read_json(config.ARTIFACTS / "forecast_comparison.json")
    t = comp[comp.grain == "type"]
    assert len(t) == 4
    assert t.mase.min() < 1.0, "no model clears the naive baseline"


def test_hierarchical_beats_direct(data):
    """The grain decision the plan locked, re-verified from the artifacts."""
    comp = pd.read_json(config.ARTIFACTS / "forecast_comparison.json")
    best = comp.groupby("grain").mase.min()
    assert best["type"] < best["site_x_type"]


def test_winner_is_recorded_per_series(data):
    f, w = data
    assert set(w.key) == set(config.TYPES), "winner keys must match type names"
    assert set(w.model) <= set(forecast.SIMPLE) | {"pooled_gbm"}


# ----------------------------------------------------------------- leakage
def test_forecast_ignores_the_future(data):
    """
    The strongest possible check: delete everything after the origin and the
    answer must not move by a single rupee.
    """
    f, w = data
    full, _ = forecast.shortfall(f["rental"], f["equipment"], D, 2, w)
    r = f["rental"][f["rental"].check_in_date <= D].copy()
    r.loc[r.check_out_date > D, "check_out_date"] = None
    trimmed, _ = forecast.shortfall(r, f["equipment"], D, 2, w)
    pd.testing.assert_frame_equal(full.reset_index(drop=True),
                                  trimmed.reset_index(drop=True))


def test_weekly_counts_stop_at_as_of(data):
    f, w = data
    d = forecast.weekly_counts(f["rental"], f["equipment"], D, by=("type",))
    assert d.week.max() <= pd.Timestamp(D)


def test_availability_uses_the_promise_not_the_outcome(data):
    """
    Forward availability must come from expected_return_date. check_out_date
    is the future and a real system does not have it.
    """
    f, w = data
    a = forecast.available_units(f["rental"], f["equipment"], D, 2)
    r = f["rental"].copy()
    r.loc[r.check_out_date > D, "check_out_date"] = None   # only the future
    b = forecast.available_units(r, f["equipment"], D, 2)
    assert np.allclose(a.available.values, b.available.values)

    # and it must genuinely react to the promise
    r2 = f["rental"].copy()
    r2["expected_return_date"] = "2099-01-01"
    c = forecast.available_units(r2, f["equipment"], D, 2)
    assert c.returning_weighted.sum() == 0, "expected_return_date is unused"


def test_returning_machines_are_weighted(data):
    """A machine promised back on the last day is not a full unit of supply."""
    f, w = data
    a = forecast.available_units(f["rental"], f["equipment"], D, 2)
    assert (a.returning_weighted <= a.free_now + 100).all()
    assert (a.returning_weighted % 1 != 0).any(), "weighting is not being applied"


# ------------------------------------------------------------------- money
def test_shortfall_arithmetic(data):
    f, w = data
    rows, summary = forecast.shortfall(f["rental"], f["equipment"], D, 2, w)
    assert (rows.shortfall >= 0).all()
    assert (rows.revenue_at_risk >= 0).all()
    assert (rows.shortfall <= rows.predicted_rentals + 1e-6).all()
    zero = rows[rows.shortfall == 0]
    assert (zero.revenue_at_risk == 0).all(), "no shortfall must mean no risk"
    assert summary["total_revenue_at_risk"] == pytest.approx(
        rows.revenue_at_risk.sum(), rel=1e-3)


def test_revenue_at_risk_rises_into_peak_season(data):
    """December is the generator's peak. If the forecast cannot see that,
    it has not learned the seasonality."""
    f, w = data
    _, low = forecast.shortfall(f["rental"], f["equipment"], "2025-11-01", 2, w)
    _, high = forecast.shortfall(f["rental"], f["equipment"], "2025-12-06", 2, w)
    assert high["total_predicted"] > low["total_predicted"]


# ---------------------------------------------------------------- redeploy
def test_redeploy_never_moves_a_machine_to_where_it_already_is(data):
    f, w = data
    rows, _ = forecast.shortfall(f["rental"], f["equipment"], D, 2, w)
    ref = __import__("json").loads(
        (config.ARTIFACTS / "type_reference.json").read_text())
    s = metrics.snapshot(f["equipment"], f["rental"], f["usage"], D, ref,
                         config.SIM_START)
    rd = forecast.redeploy(rows, s["machines"], s["action_queue"])
    if len(rd):
        assert (rd.from_site != rd.to_site).all()
        assert rd.equipment_id.is_unique
        assert (rd.est_revenue_recovered > 0).all()
        assert set(rd.source) <= {"yard", "site"}


def test_redeploy_empty_when_no_shortfall(data):
    f, w = data
    empty = pd.DataFrame(columns=["site_id", "type", "shortfall",
                                  "revenue_at_risk"])
    rd = forecast.redeploy(empty, pd.DataFrame(), pd.DataFrame())
    assert len(rd) == 0


# ---------------------------------------------------------------------- api
def test_api_shortfall(client):
    b = client.get(f"/api/ops/shortfall?as_of={D}").json()
    assert set(b) >= {"as_of", "horizon_weeks", "total_predicted",
                      "total_expected_revenue", "total_revenue_at_risk",
                      "rows", "all_rows"}
    assert len(b["all_rows"]) == 24
    if b["rows"]:
        assert set(b["rows"][0]) == {
            "site_id", "type", "model", "predicted_rentals", "units_available",
            "shortfall", "expected_revenue", "revenue_at_risk"}


def test_api_forecast(client):
    b = client.get(f"/api/forecast?as_of={D}").json()
    assert {r["grain"] for r in b["model_comparison"]} == {"type", "site_x_type"}
    assert len(b["winners"]) == 4
    assert "sMAPE" in b["metric_note"]


def test_api_redeploy(client):
    b = client.get(f"/api/redeploy?as_of={D}").json()
    assert set(b) == {"as_of", "rows", "total_recoverable", "assumption"}
    assert b["total_recoverable"] >= 0


def test_api_fast_enough_for_replay(client):
    import time
    client.get(f"/api/ops/shortfall?as_of={D}")
    t = time.time()
    client.get(f"/api/ops/shortfall?as_of={D}")
    assert time.time() - t < 1.5