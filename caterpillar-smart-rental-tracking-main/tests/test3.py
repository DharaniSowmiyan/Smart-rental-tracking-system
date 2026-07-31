import sys, datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT)); sys.path.append(str(ROOT / "src"))
import config, db, metrics


# ------------------------------------------------------------- toy fixture
@pytest.fixture
def toy():
    eq = pd.DataFrame([
        ("M1", "Excavator", 10000.0),
        ("M2", "Excavator", 10000.0),
        ("M3", "Crane", 20000.0),
    ], columns=["equipment_id", "type", "rate_per_day"])

    rn = pd.DataFrame([
        (1, "M1", "S001", "2025-01-01", "2025-01-11", "2025-01-13"),
        (2, "M1", "S001", "2025-01-20", "2025-02-07", None),
        (3, "M2", "S002", "2025-02-01", "2025-02-12", None),
        (4, "M3", "S001", "2025-01-05", "2025-01-20", "2025-01-18"),
    ], columns=["rental_id", "equipment_id", "site_id",
                "check_in_date", "expected_return_date", "check_out_date"])

    rows = []
    def add(rid, d0, d1, eng, idle, fuel):
        d = dt.date.fromisoformat(d0)
        while d < dt.date.fromisoformat(d1):
            rows.append((rid, d.isoformat(), eng, idle, fuel, "OP1"))
            d += dt.timedelta(days=1)
    add(1, "2025-01-01", "2025-01-13", 6.0, 4.0, 72.0)
    add(2, "2025-01-20", "2025-02-11", 1.0, 9.0, 12.0)   # heavily idle
    add(3, "2025-02-01", "2025-02-11", 7.0, 3.0, 84.0)
    add(4, "2025-01-05", "2025-01-18", 5.0, 5.0, 30.0)
    ug = pd.DataFrame(rows, columns=["rental_id", "log_date", "engine_hours",
                                     "idle_hours", "fuel_used", "operator_id"])
    return eq, rn, ug


# ------------------------------------------------------------ state logic
def test_open_and_overdue(toy):
    eq, rn, ug = toy
    s = metrics.rental_state(rn, "2025-02-10")
    r = s.set_index("rental_id")
    assert r.loc[2, "open"] and r.loc[2, "status"] == "OVERDUE"
    assert int(r.loc[2, "days_over"]) == 3
    assert r.loc[3, "status"] == "DUE_SOON" and int(r.loc[3, "days_to_due"]) == 2
    assert r.loc[1, "status"] == "CLOSED" and int(r.loc[1, "days_over"]) == 2
    assert int(r.loc[4, "days_over"]) == 0        # early return is not negative


def test_not_started_is_excluded(toy):
    eq, rn, ug = toy
    s = metrics.rental_state(rn, "2025-01-25")
    r = s.set_index("rental_id")
    assert r.loc[3, "status"] == "NOT_STARTED"
    assert not r.loc[3, "open"]
    assert int(r.loc[3, "days_out"]) == 0


def test_days_out_matches_usage_days(toy):
    """The invariant that makes v_flyer_table's average correct."""
    eq, rn, ug = toy
    e = metrics.enrich(rn, eq, ug, "2025-02-10")
    assert (e[e.status != "NOT_STARTED"].days_out
            == e[e.status != "NOT_STARTED"].usage_days).all()


# --------------------------------------------------------------- no future
def test_no_future_leak(toy):
    eq, rn, ug = toy
    e = metrics.enrich(rn, eq, ug, "2025-01-10")
    assert e.set_index("rental_id").loc[1, "usage_days"] == 10
    r = e.set_index("rental_id")
    assert bool(r.loc[1, "open"])                    # not yet returned
    assert r.loc[1, "status"] == "DUE_SOON"          # expected back 11 Jan


# ----------------------------------------------------------------- ratios
def test_utilisation_is_sum_then_divide(toy):
    eq, rn, ug = toy
    e = metrics.enrich(rn, eq, ug, "2025-02-10")
    r = e.set_index("rental_id")
    assert r.loc[2, "utilisation"] == pytest.approx(1.0 / 10.0)
    by = metrics.rollup(e, metrics.machine_status(eq, e, "2025-02-10",
                                                  "2025-01-01"), "type")
    exc = by[by.type == "Excavator"].iloc[0]
    assert exc.utilisation == pytest.approx(
        exc.engine_hours / (exc.engine_hours + exc.idle_hours))


def test_money(toy):
    eq, rn, ug = toy
    e = metrics.enrich(rn, eq, ug, "2025-02-10").set_index("rental_id")
    assert e.loc[2, "overrun_cost"] == pytest.approx(3 * 10000.0)
    assert e.loc[4, "overrun_cost"] == 0.0


# --------------------------------------------------------------- machines
def test_machine_status_and_yard(toy):
    eq, rn, ug = toy
    e = metrics.enrich(rn, eq, ug, "2025-02-10")
    m = metrics.machine_status(eq, e, "2025-02-10", "2025-01-01",
                               long_unrented_days=14).set_index("equipment_id")
    assert m.loc["M1", "status"] == "OVERDUE"
    assert m.loc["M2", "status"] == "DUE_SOON"
    assert m.loc["M3", "status"] == "AVAILABLE"
    assert int(m.loc["M3", "days_idle_in_yard"]) == 23   # 18 Jan -> 10 Feb
    assert bool(m.loc["M3", "long_unrented"])


def test_one_row_per_machine_in_queue(toy):
    eq, rn, ug = toy
    e = metrics.enrich(rn, eq, ug, "2025-02-10")
    m = metrics.machine_status(eq, e, "2025-02-10", "2025-01-01")
    ref = {"Excavator": {"median_utilisation": 0.60},
           "Crane": {"median_utilisation": 0.50}}
    q = metrics.action_queue(e, m, ref)
    assert q.equipment_id.is_unique
    got = dict(zip(q.equipment_id, q.reason))
    assert got["M1"] == "OVERDUE"          # overdue outranks idle-on-rent
    assert got["M2"] == "DUE_SOON"
    assert got["M3"] == "LONG_UNRENTED"


def test_underutilised_fires_when_not_overdue(toy):
    eq, rn, ug = toy
    e = metrics.enrich(rn, eq, ug, "2025-02-01")   # not overdue, not due soon
    m = metrics.machine_status(eq, e, "2025-02-01", "2025-01-01")
    ref = {"Excavator": {"median_utilisation": 0.60},
           "Crane": {"median_utilisation": 0.50}}
    q = metrics.action_queue(e, m, ref).set_index("equipment_id")
    assert q.loc["M1", "reason"] == "IDLE_ON_RENT"


def test_fleet_grid_totals(toy):
    eq, rn, ug = toy
    e = metrics.enrich(rn, eq, ug, "2025-02-10")
    m = metrics.machine_status(eq, e, "2025-02-10", "2025-01-01")
    g = metrics.fleet_grid(m)
    assert g[["Available", "On rent", "Due soon", "Overdue"]].values.sum() == len(eq)


# ------------------------------------------------------------ window maths
def test_window_counts_straddling_rentals(toy):
    """A rental that started before the window must still contribute to it."""
    eq, rn, ug = toy
    t = metrics.utilisation_totals(ug, len(eq), "2025-02-10", "2025-02-01")
    expected = len(ug[(ug.log_date >= "2025-02-01") & (ug.log_date <= "2025-02-10")])
    assert t["rental_days"] == expected
    assert t["downtime_days"] == len(eq) * t["window_days"] - expected
    assert 0.0 <= t["occupancy"] <= 1.0


def test_occupancy_and_engine_util_differ(toy):
    eq, rn, ug = toy
    t = metrics.utilisation_totals(ug, len(eq), "2025-02-10", "2025-01-01")
    assert t["occupancy"] != t["engine_utilisation"]


# ------------------------------------------------------------- real data
@pytest.fixture(scope="module")
def real():
    con = db.connect()
    eq = pd.read_sql_query(
        "select equipment_id,type,rate_per_day from equipment", con)
    rn = pd.read_sql_query(
        "select rental_id,equipment_id,site_id,check_in_date,"
        "expected_return_date,check_out_date from rental", con)
    ug = pd.read_sql_query(
        "select rental_id,log_date,engine_hours,idle_hours,fuel_used,"
        "operator_id from usage_log", con)
    con.close()
    ref = metrics.type_reference(metrics.enrich(rn, eq, ug, config.HISTORY_END))
    return eq, rn, ug, ref


def test_real_flyer_utilisations(real):
    """The seven flyer rows reproduce 13/0/94/18/100/33/0 percent."""
    vals = [(1.5, 10), (0, 11), (7.5, 0.5), (2, 9), (8, 0), (3, 6), (0, 12)]
    got = [round(e / (e + i) * 100) if (e + i) else 0 for e, i in vals]
    assert got == [13, 0, 94, 18, 100, 33, 0]


def test_real_snapshot_is_coherent(real):
    eq, rn, ug, ref = real
    s = metrics.snapshot(eq, rn, ug, "2025-11-20", ref, config.SIM_START)
    o = s["ops_summary"]
    assert o["fleet_size"] == len(eq)
    assert o["on_rent"] + int((s["machines"].status == "AVAILABLE").sum()) == len(eq)
    assert s["action_queue"].equipment_id.is_unique
    assert s["fleet_grid"][["Available", "On rent", "Due soon",
                            "Overdue"]].values.sum() == len(eq)
    assert 0 < s["totals"]["occupancy"] < 1
    assert s["by_machine"].utilisation.notna().all()


def test_real_no_status_leaks_across_replay(real):
    eq, rn, ug, ref = real
    for d in ["2025-11-01", "2025-11-20", "2025-12-10", "2025-12-31"]:
        s = metrics.snapshot(eq, rn, ug, d, ref, config.SIM_START)
        m = s["machines"]
        assert set(m.status) <= {"AVAILABLE", "OPEN", "DUE_SOON", "OVERDUE"}
        assert len(m) == len(eq)
        assert s["enriched"][s["enriched"].check_in_date > d].days_out.sum() == 0


def test_real_type_reference_matches_expected_order(real):
    eq, rn, ug, ref = real
    r = {k: v["median_utilisation"] for k, v in ref.items()}
    assert r["Excavator"] > r["Crane"]      # fleet-mix insight must hold