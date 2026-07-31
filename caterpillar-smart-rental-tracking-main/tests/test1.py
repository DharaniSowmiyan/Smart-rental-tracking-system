import sys, sqlite3, pytest
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
import db


@pytest.fixture(autouse=True)
def fresh():
    db.init_db()


def test_objects_exist():
    con = db.connect()
    names = {r[0] for r in con.execute(
        "select name from sqlite_master where type in ('table','view')")}
    con.close()
    assert {"site", "equipment", "rental", "usage_log",
            "v_flyer_table"} <= names


def test_foreign_key_rejects():
    con = db.connect()
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("insert into rental (equipment_id, check_in_date, "
                    "expected_return_date) values ('GHOST','2025-01-01','2025-01-10')")
        con.commit()
    con.close()


def test_one_active_rental():
    con = db.connect()
    con.execute("insert into equipment values ('EQX1001','Excavator',8000)")
    con.execute("insert into rental (equipment_id, check_in_date, "
                "expected_return_date) values ('EQX1001','2025-01-01','2025-01-10')")
    con.commit()
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("insert into rental (equipment_id, check_in_date, "
                    "expected_return_date) values ('EQX1001','2025-02-01','2025-02-10')")
        con.commit()
    con.close()


def test_backwards_dates_rejected():
    con = db.connect()
    con.execute("insert into equipment values ('EQX1002','Crane',15000)")
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("insert into rental (equipment_id, check_in_date, "
                    "expected_return_date) values ('EQX1002','2025-05-01','2025-04-01')")
        con.commit()
    con.close()


def test_gate_bites():
    with pytest.raises(ValueError):
        db.query("select * from rental")