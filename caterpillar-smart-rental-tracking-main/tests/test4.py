import sys, json, shutil
import datetime as dt
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "backend", ROOT / "scripts"):
    sys.path.append(str(p))
import config, db, metrics
from fastapi.testclient import TestClient
import main

D = "2025-11-20"


@pytest.fixture(scope="module")
def client():
    assert (config.ARTIFACTS / "type_reference.json").exists(), \
        "run scripts/build.py first"
    return TestClient(main.app)


def _no_nan(o, path="root"):
    """Any NaN reaching the frontend is invalid JSON and fails silently."""
    if isinstance(o, dict):
        for k, v in o.items():
            _no_nan(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            _no_nan(v, f"{path}[{i}]")
    elif isinstance(o, float):
        assert o == o and abs(o) != float("inf"), f"non-finite float at {path}"


# ------------------------------------------------------------- reachability
@pytest.mark.parametrize("url", [
    "/api/meta",
    f"/api/ops?as_of={D}",
    f"/api/ops/shortfall?as_of={D}",
    f"/api/utilisation?as_of={D}&by=site",
    f"/api/utilisation?as_of={D}&by=type",
    f"/api/utilisation?as_of={D}&by=machine",
    f"/api/rentals/live?as_of={D}",
    f"/api/anomalies?as_of={D}",
    "/api/anomalies/scorecard",
    f"/api/forecast?as_of={D}",
    f"/api/redeploy?as_of={D}",
])
def test_endpoint_ok_and_json_clean(client, url):
    r = client.get(url)
    assert r.status_code == 200, url
    body = r.json()
    _no_nan(body)
    assert json.dumps(body)          # must round-trip as strict JSON


# ------------------------------------------------------------ frozen shapes
def test_ops_shape(client):
    b = client.get(f"/api/ops?as_of={D}").json()
    assert set(b) == {"as_of", "summary", "action_queue", "fleet_grid"}
    assert set(b["summary"]) == {
        "fleet_size", "on_rent", "bleeding_per_day", "overdue_count",
        "overdue_pct_of_fleet", "overrun_accrued", "long_unrented_count",
        "long_unrented_per_day"}
    assert set(b["action_queue"][0]) == {
        "equipment_id", "site_id", "reason", "severity", "detail",
        "cost", "action"}
    assert set(b["fleet_grid"][0]) == {
        "type", "Available", "On rent", "Due soon", "Overdue"}


def test_utilisation_shape(client):
    b = client.get(f"/api/utilisation?as_of={D}&by=type").json()
    assert set(b) == {"as_of", "totals", "group_by", "rows", "idle_trend"}
    assert set(b["totals"]) == {
        "window_start", "window_days", "rental_days", "engine_hours",
        "idle_hours", "downtime_days", "occupancy", "engine_utilisation"}
    assert b["totals"]["occupancy"] != b["totals"]["engine_utilisation"]


def test_meta_states_conventions(client):
    b = client.get("/api/meta").json()
    assert b["fleet_size"] == 50
    assert set(b["type_reference"]) == set(config.TYPES)
    assert "engine / (engine + idle)" in b["conventions"]["utilisation"]


def test_machine_drilldown(client):
    q = client.get(f"/api/ops?as_of={D}").json()["action_queue"]
    eid = q[0]["equipment_id"]
    b = client.get(f"/api/machine/{eid}?as_of={D}").json()
    assert b["machine"]["equipment_id"] == eid
    assert b["qr_payload"] == eid
    assert len(b["rentals"]) >= 1
    _no_nan(b)


# ------------------------------------------------------------------ guards
def test_guards(client):
    assert client.get("/api/ops?as_of=2019-01-01").status_code == 400
    assert client.get("/api/ops?as_of=not-a-date").status_code == 400
    assert client.get("/api/ops").status_code == 422
    assert client.get(f"/api/machine/NOPE?as_of={D}").status_code == 404
    assert client.get(f"/api/utilisation?as_of={D}&by=banana").status_code == 422
    assert client.post(f"/api/rentals/999999/checkout?as_of={D}").status_code == 404


def test_no_future_in_any_response(client):
    """Nothing dated after as_of may appear in a response."""
    b = client.get(f"/api/rentals/live?as_of={D}").json()
    assert all(r["check_in_date"] <= D for r in b["rows"])
    u = client.get(f"/api/utilisation?as_of={D}&by=machine").json()
    assert u["totals"]["window_start"] <= D


# ---------------------------------------------------------------- checkout
def test_checkout_closes_and_preserves_invariant(client, tmp_path):
    backup = tmp_path / "backup.db"
    shutil.copy(config.DB_PATH, backup)
    try:
        live = client.get(f"/api/rentals/live?as_of={D}").json()["rows"]
        r = next(x for x in live if x["days_out"] > 5)
        rid, eid = r["rental_id"], r["equipment_id"]

        assert client.post(f"/api/rentals/{rid}/checkout?as_of={D}").status_code == 200
        f = db.load_frames()
        e = metrics.enrich(f["rental"], f["equipment"], f["usage"], D) \
                   .set_index("rental_id")
        assert e.loc[rid, "status"] == "CLOSED"
        assert e.loc[rid, "days_out"] == e.loc[rid, "usage_days"], \
            "days_out == usage_days broken by checkout"

        m = client.get(f"/api/ops?as_of={D}").json()
        assert eid not in [x["equipment_id"] for x in m["action_queue"]
                           if x["reason"] in ("OVERDUE", "DUE_SOON")]
        assert client.post(f"/api/rentals/{rid}/checkout?as_of={D}").status_code == 409
    finally:
        shutil.copy(backup, config.DB_PATH)
        main.reload_state()