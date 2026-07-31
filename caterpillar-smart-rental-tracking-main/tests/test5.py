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
import config, db, metrics, detect
from models import BandModel
from fastapi.testclient import TestClient
import main

D = "2025-11-20"


@pytest.fixture(scope="module")
def fitted():
    f = db.load_frames()
    m = detect.fit_bands(f["usage"], f["rental"], config.HISTORY_END,
                         config.MIN_ROWS_FOR_CLOUD)
    return f, m


@pytest.fixture(scope="module")
def client():
    return TestClient(main.app)


# --------------------------------------------------------------- fitting
def test_every_machine_fitted(fitted):
    f, m = fitted
    assert len(m) == len(f["equipment"])
    assert all(isinstance(v, BandModel) for v in m.values())
    assert all(v.n_rows >= config.MIN_ROWS_FOR_CLOUD for v in m.values())


def test_bands_are_per_machine_not_global(fitted):
    """A shared threshold would be meaningless across machine types."""
    f, m = fitted
    hi = np.array([v.hi[0] for v in m.values()])
    assert hi.std() > 0.5, "engine-hour bands are nearly identical across machines"


def test_fitted_only_on_history(fitted):
    """Refitting on history-only data must give the same model."""
    f, m = fitted
    u = f["usage"][f["usage"].log_date <= str(config.HISTORY_END)]
    m2 = detect.fit_bands(u, f["rental"], config.SIM_END,
                          config.MIN_ROWS_FOR_CLOUD)
    a, b = m["EQX1001"], m2["EQX1001"]
    assert a.n_rows == b.n_rows
    assert np.allclose(a.hi, b.hi)


def test_thin_history_falls_back(fitted):
    f, m = fitted
    tiny = f["usage"].head(10)
    out = detect.fit_bands(tiny, f["rental"], config.SIM_END, min_rows=30)
    assert out == {}, "a machine with 10 rows must not get a fitted band"


# --------------------------------------------------------------- scoring
def test_sustain_requires_consecutive_days():
    f = np.array([1, 0, 1, 0, 1, 1, 1, 0], dtype=bool)
    assert list(detect._sustain(f, 1)) == list(f)
    assert list(detect._sustain(f, 2)) == [0, 0, 0, 0, 1, 1, 1, 0]
    assert list(detect._sustain(f, 4)) == [0] * 8


def test_score_respects_as_of(fitted):
    f, m = fitted
    s = detect.score(f["usage"], f["rental"], m, D, since="2025-11-01")
    assert s.log_date.max() <= D
    assert s.log_date.min() >= "2025-11-01"


def test_driver_is_named_when_joint_fires(fitted):
    f, m = fitted
    s = detect.score(f["usage"], f["rental"], m, config.SIM_END,
                     since=config.REPLAY_START,
                     sustain_days=config.ANOMALY_SUSTAIN_DAYS)
    j = s[s.joint_flag]
    assert len(j), "no joint flags at all in replay"
    assert (j.driver != "").all(), "a joint flag with no named driver is unactionable"
    assert set(j.driver) <= set(detect.FIELDS)


# ------------------------------------------------------------- the argument
def test_joint_layer_catches_what_bands_cannot(fitted):
    """
    The whole justification for the joint layer. Compound anomalies sit
    inside every single-field band and outside the joint region.
    """
    f, m = fitted
    s = detect.score(f["usage"], f["rental"], m, config.SIM_END,
                     since=config.REPLAY_START,
                     sustain_days=config.ANOMALY_SUSTAIN_DAYS)
    card, by_type = detect.scorecard(s, db.load_labels()["usage"])
    comp = by_type[by_type.anomaly_type == "COMPOUND"].iloc[0]
    assert comp.n >= 10, "too few compound cases to claim anything"
    assert comp.caught_by_bands == 0
    assert comp.caught_by_joint >= 0.7 * comp.n


def test_both_layers_beat_either_alone(fitted):
    f, m = fitted
    s = detect.score(f["usage"], f["rental"], m, config.SIM_END,
                     since=config.REPLAY_START,
                     sustain_days=config.ANOMALY_SUSTAIN_DAYS)
    card, _ = detect.scorecard(s, db.load_labels()["usage"])
    c = card.set_index("layer")
    assert c.loc["both layers", "recall"] > c.loc["bands only", "recall"]
    assert c.loc["both layers", "recall"] > c.loc["joint only", "recall"]
    assert c.loc["both layers", "f1"] >= 0.6


def test_scorecard_excludes_off_book(fitted):
    """OFF_BOOK changes operator_id only - the numeric layers cannot see it."""
    f, m = fitted
    s = detect.score(f["usage"], f["rental"], m, config.SIM_END,
                     since=config.REPLAY_START)
    _, by_type = detect.scorecard(s, db.load_labels()["usage"])
    assert "OFF_BOOK" not in set(by_type.anomaly_type)


# ------------------------------------------------------------------ layer 1
def test_hard_rules_need_no_history(fitted):
    f, m = fitted
    enr = metrics.enrich(f["rental"], f["equipment"], f["usage"],
                         config.REPLAY_START)
    r = detect.hard_rules(enr, f["usage"], config.REPLAY_START,
                          since=config.REPLAY_START)
    assert set(r.columns) == {"equipment_id", "log_date", "layer", "reason",
                              "days", "detail", "action"}
    assert set(r.reason) <= {"UNASSIGNED_BUT_RUNNING", "ZERO_USE_RENTAL"}


# ---------------------------------------------------------------------- api
def test_api_anomalies(client):
    b = client.get(f"/api/anomalies?as_of={D}").json()
    assert set(b) == {"as_of", "rules", "statistical", "lookback_days",
                      "sustain_days"}
    if b["statistical"]:
        r = b["statistical"][0]
        assert set(r) >= {"equipment_id", "layer", "reason", "days", "detail",
                          "driver", "distance", "threshold", "action"}
        assert r["layer"] in ("JOINT", "BAND")


def test_api_scorecard(client):
    b = client.get("/api/anomalies/scorecard").json()
    assert {l["layer"] for l in b["layers"]} == {"bands only", "joint only",
                                                 "both layers"}
    comp = [x for x in b["by_type"] if x["anomaly_type"] == "COMPOUND"][0]
    assert comp["caught_by_bands"] == 0 < comp["caught_by_joint"]
    assert config.REPLAY_START.isoformat() in b["evaluated_on"]


def test_anomalies_reach_the_action_queue(client):
    q = client.get(f"/api/ops?as_of={D}").json()["action_queue"]
    reasons = {r["reason"] for r in q}
    assert reasons & {"COMBINATION_UNSEEN", "OUT_OF_RANGE",
                      "UNASSIGNED_BUT_RUNNING", "ZERO_USE_RENTAL"}
    assert len({r["equipment_id"] for r in q}) == len(q), "duplicate machine in queue"


def test_ops_still_fast_enough_for_replay(client):
    import time
    client.get(f"/api/ops?as_of={D}")
    t = time.time()
    client.get(f"/api/ops?as_of={D}")
    assert time.time() - t < 1.5, "slower than a 2-second replay tick allows"