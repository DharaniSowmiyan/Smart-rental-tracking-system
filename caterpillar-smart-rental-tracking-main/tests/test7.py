import sys, shutil
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "backend", ROOT / "scripts"):
    sys.path.append(str(p))
import config, db, main
from fastapi.testclient import TestClient

D = "2025-11-20"


@pytest.fixture(scope="module")
def client():
    assert (config.ARTIFACTS / "type_reference.json").exists(), \
        "run scripts/build.py first"
    return TestClient(main.app)


def test_alerts_and_outbox(client):
    a = client.get(f"/api/alerts?as_of={D}").json()
    assert a["as_of"] == D
    assert "pending" in a and "pending_count" in a
    if a["pending_count"]:
        key = a["pending"][0]["alert_key"]
        r = client.post(f"/api/alerts/send?as_of={D}&alert_key={key}")
        assert r.status_code == 200
        ob = client.get(f"/api/alerts/outbox?as_of={D}").json()
        assert ob["count"] >= 1
        assert any(row["alert_key"] == key for row in ob["rows"])
        assert client.post(f"/api/alerts/send?as_of={D}&alert_key={key}").status_code == 409


def test_checkin_opens_rental(client, tmp_path):
    backup = tmp_path / "backup.db"
    shutil.copy(config.DB_PATH, backup)
    try:
        avail = client.get(f"/api/equipment/available?as_of={D}").json()
        assert len(avail["rows"]) >= 1
        eid = avail["rows"][0]["equipment_id"]
        site = avail["sites"][0]["site_id"]

        r = client.post(
            f"/api/rentals/checkin?as_of={D}",
            json={"equipment_id": eid, "site_id": site,
                  "expected_return_date": "2025-12-01"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["equipment_id"] == eid
        assert body["check_in_date"] == D

        live = client.get(f"/api/rentals/live?as_of={D}").json()["rows"]
        assert any(x["equipment_id"] == eid for x in live)

        assert client.post(
            f"/api/rentals/checkin?as_of={D}",
            json={"equipment_id": eid, "site_id": site,
                  "expected_return_date": "2025-12-01"},
        ).status_code == 409
    finally:
        shutil.copy(backup, config.DB_PATH)
        main.reload_state()
