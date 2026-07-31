import sys, json
import datetime as dt
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))
import config, db, generate


@pytest.fixture(scope="module")
def stats():
    p = config.ARTIFACTS / "gen_stats.json"
    if not p.exists():
        generate.generate(verbose=False)
    return json.loads(p.read_text())


def _q(sql):
    con = db.connect()
    try:
        return pd.read_sql_query(sql, con)
    finally:
        con.close()


def test_volumes(stats):
    assert stats["rentals"] > 500
    assert stats["usage_rows"] > 10000


def test_no_overlapping_rentals(stats):
    df = _q("select equipment_id, check_in_date, "
            "coalesce(check_out_date,'9999-12-31') as out from rental "
            "order by equipment_id, check_in_date")
    prev_eq, prev_out = None, None
    for r in df.itertuples(index=False):
        if r.equipment_id == prev_eq:
            assert r.check_in_date >= prev_out, f"overlap on {r.equipment_id}"
        prev_eq, prev_out = r.equipment_id, r.out


def test_usage_days_equal_rental_days(stats):
    df = _q("select r.rental_id, count(u.log_date) n, "
            "cast(julianday(r.check_out_date)-julianday(r.check_in_date) as int) d "
            "from rental r join usage_log u on u.rental_id=r.rental_id "
            "where r.check_out_date is not null group by r.rental_id")
    assert (df.n == df.d).all()


def test_capacity_and_liveness(stats):
    assert stats["unfilled_weeks"] >= 20
    assert stats["unfilled_weeks_in_replay"] >= 1
    assert stats["open_at_sim_end"] >= 5


def test_no_leakage(stats):
    assert stats["fuel_ratio_std"] > 0.3
    assert stats["total_hours_std"] > 0.5


def test_all_anomaly_types_planted(stats):
    assert {"OVERDUE", "UNASSIGNED", "ZERO_USE"} <= set(stats["planted_rental"])
    assert {"IDLE_ABUSE", "OFF_BOOK", "FUEL_MISMATCH", "COMPOUND"} \
        <= set(stats["planted_usage"])


def test_history_has_enough_rows_for_bands(stats):
    df = _q(f"select r.equipment_id, count(*) n from usage_log u "
            f"join rental r on r.rental_id=u.rental_id "
            f"where u.log_date <= '{config.HISTORY_END}' "
            f"group by r.equipment_id")
    assert (df.n >= config.MIN_ROWS_FOR_CLOUD).mean() > 0.85


def test_flyer_row3_is_off_by_one(tmp_path):
    out = generate.flyer_fixture(tmp_path / "flyer.db")
    mism = out[out["Rental Days"] != out["their_days"]]
    assert len(mism) == 1
    assert mism.iloc[0]["Equipment ID"] == "EQX1003"
    assert int(mism.iloc[0]["Rental Days"]) == 24