"""
Faces 4-6 - API. Response shapes are FROZEN as of Face 4.

Face 7 fills in anything remaining behind unchanged contracts. Every key
below is final: mock.js is written against these names, so renaming one
later means doing the frontend translation twice.

Design:
  - stateless. The sim clock lives in the frontend and rides on ?as_of=
  - frames loaded once, sliced in pandas by metrics' date gates
  - endpoints are thin; all logic lives in src/
"""
import sys, json, math
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))
import joblib
import config, db, metrics, detect, forecast, alerts

app = FastAPI(title="Smart Rental Tracking System", version="0.6")

# the frontend is opened from disk, so its origin is null / file://
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

_STATE = {}


def reload_state():
    """Lazy, not a startup hook - works identically under uvicorn and tests."""
    db.ensure_runtime_tables()
    p = config.ARTIFACTS / "type_reference.json"
    if not p.exists():
        raise RuntimeError(
            "artifacts/type_reference.json missing - run scripts/build.py first")
    _STATE["frames"] = db.load_frames()
    _STATE["type_ref"] = json.loads(p.read_text())
    bm = config.ARTIFACTS / "band_models.joblib"
    _STATE["models"] = joblib.load(bm) if bm.exists() else {}
    for k, f in (("scorecard", "anomaly_scorecard.json"),
                 ("by_type", "anomaly_by_type.json"),
                 ("fc_comparison", "forecast_comparison.json")):
        q = config.ARTIFACTS / f
        _STATE[k] = json.loads(q.read_text()) if q.exists() else []
    wp = config.ARTIFACTS / "forecast_winners.json"
    _STATE["winners"] = (pd.read_json(wp) if wp.exists()
                         else pd.DataFrame(columns=["key", "model"]))
    return _STATE


def STATE():
    return _STATE if "frames" in _STATE else reload_state()


# ------------------------------------------------------------- json safety
def clean(o):
    """NaN and numpy types are not valid JSON. One chokepoint for both."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return [clean(r) for r in o.to_dict("records")]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, dt.date)):
        return str(o)
    return o


def _as_of(v):
    try:
        d = dt.date.fromisoformat(v)
    except ValueError:
        raise HTTPException(400, "as_of must be YYYY-MM-DD")
    if not (config.SIM_START <= d <= config.SIM_END):
        raise HTTPException(400,
            f"as_of must be between {config.SIM_START} and {config.SIM_END}")
    return d


def _snap(d):
    f = STATE()["frames"]
    return metrics.snapshot(
        f["equipment"], f["rental"], f["usage"], d, STATE()["type_ref"],
        config.SIM_START,
        due_soon_days=config.DUE_SOON_DAYS,
        long_unrented_days=config.LONG_UNRENTED_DAYS,
        underutil_fraction=config.UNDERUTIL_FRACTION,
        sustain_days=config.UNDERUTIL_SUSTAIN_DAYS)


def _detect(d, enr=None, lookback=21):
    """Anomaly rows for a date. Bands are pre-fitted; scoring is cheap."""
    st, f = STATE(), STATE()["frames"]
    if not st["models"]:
        return pd.DataFrame(), pd.DataFrame()
    since = max(config.SIM_START, d - dt.timedelta(days=lookback - 1))
    scored = detect.score(f["usage"], f["rental"], st["models"], d, since=since,
                          sustain_days=config.ANOMALY_SUSTAIN_DAYS)
    if enr is None:
        enr = metrics.enrich(f["rental"], f["equipment"], f["usage"], d)
    rules = detect.hard_rules(enr, f["usage"], d, since=since)
    return scored, rules


def _shortfall(d):
    f = STATE()["frames"]
    return forecast.shortfall(f["rental"], f["equipment"], d,
                              config.FORECAST_HORIZON_WEEKS,
                              STATE()["winners"])


def _alert_bundle(d):
    """Pending alerts plus outbox status for a sim date."""
    s = _snap(d)
    scored, rules = _detect(d, enr=s["enriched"])
    stat = (detect.anomaly_rows(scored, STATE()["models"])
            if len(scored) else pd.DataFrame())
    pending = alerts.build_alerts(str(d), s["action_queue"], rules, stat)
    sent_keys = db.outbox_sent_keys(d)
    alerts.mark_sent(pending, sent_keys)
    return pending, sent_keys


class CheckinBody(BaseModel):
    equipment_id: str = Field(..., min_length=1)
    site_id: str = Field(..., min_length=1)
    expected_return_date: str = Field(..., description="YYYY-MM-DD")


# ------------------------------------------------------------------ meta
@app.get("/api/meta")
def meta():
    f = STATE()["frames"]
    return clean({
        "sim_start": str(config.SIM_START),
        "history_end": str(config.HISTORY_END),
        "replay_start": str(config.REPLAY_START),
        "sim_end": str(config.SIM_END),
        "fleet_size": len(f["equipment"]),
        "sites": f["site"].to_dict("records"),
        "types": config.TYPES,
        "type_reference": STATE()["type_ref"],
        "conventions": {
            "idle": "machine on site, engine off - disjoint from engine hours",
            "utilisation": "engine / (engine + idle)",
            "occupancy": "machine-days on rent / machine-days owned",
            "under_utilised": (f"below {config.UNDERUTIL_FRACTION:.0%} of type "
                               f"median, sustained {config.UNDERUTIL_SUSTAIN_DAYS}+ days"),
            "due_soon_days": config.DUE_SOON_DAYS,
            "long_unrented_days": config.LONG_UNRENTED_DAYS,
        },
    })


# ------------------------------------------------- ops dashboard (strips)
@app.get("/api/ops")
def ops(as_of: str = Query(...)):
    d = _as_of(as_of)
    s = _snap(d)
    q = s["action_queue"]

    scored, rules = _detect(d, enr=s["enriched"])
    rate = STATE()["frames"]["equipment"].set_index("equipment_id").rate_per_day
    extra = []
    for r in rules.itertuples(index=False):
        extra.append(dict(equipment_id=r.equipment_id, site_id=None,
                          reason=r.reason, severity=3, detail=r.detail,
                          cost=float(rate.get(r.equipment_id, 0.0)),
                          action=r.action))
    if len(scored):
        for r in detect.anomaly_rows(scored, STATE()["models"]).itertuples(index=False):
            extra.append(dict(equipment_id=r.equipment_id, site_id=None,
                              reason=r.reason, severity=3, detail=r.detail,
                              cost=float(rate.get(r.equipment_id, 0.0)),
                              action=r.action))
    if extra:
        q = pd.concat([q, pd.DataFrame(extra)], ignore_index=True)
        q = (q.sort_values(["severity", "cost"], ascending=[True, False])
              .drop_duplicates("equipment_id", keep="first")
              .sort_values(["severity", "cost"], ascending=[True, False])
              .reset_index(drop=True))
    return clean({
        "as_of": s["as_of"],
        "summary": s["ops_summary"],
        "action_queue": q,
        "fleet_grid": s["fleet_grid"],
    })


@app.get("/api/ops/shortfall")
def shortfall(as_of: str = Query(...)):
    """Ops strip 4. Predicted demand against what will actually be free."""
    d = _as_of(as_of)
    rows, summary = _shortfall(d)
    short = rows[rows.shortfall > 0] if len(rows) else rows
    return clean({"as_of": str(d), **summary, "rows": short,
                  "all_rows": rows})


# --------------------------------------------------- utilisation dashboard
@app.get("/api/utilisation")
def utilisation(as_of: str = Query(...),
                by: str = Query("type", pattern="^(site|type|machine)$"),
                window_days: int = Query(90, ge=7, le=730)):
    d = _as_of(as_of)
    f = STATE()["frames"]
    s = metrics.snapshot(f["equipment"], f["rental"], f["usage"], d,
                         STATE()["type_ref"], config.SIM_START,
                         window_days=window_days)
    return clean({
        "as_of": s["as_of"],
        "totals": s["totals"],
        "group_by": by,
        "rows": s[f"by_{by}"],
        "idle_trend": s["idle_trend"],
    })


# ------------------------------------------------------ check in / out
@app.get("/api/rentals/live")
def live_rentals(as_of: str = Query(...)):
    s = _snap(_as_of(as_of))
    e = s["enriched"]
    live = e[e["open"]][["rental_id", "equipment_id", "type", "site_id",
                         "check_in_date", "expected_return_date", "days_out",
                         "days_to_due", "days_over", "status", "utilisation",
                         "rate_per_day", "billed", "overrun_cost"]]
    return clean({"as_of": s["as_of"], "count": len(live),
                  "rows": live.sort_values("days_to_due")})


@app.get("/api/equipment/available")
def available_equipment(as_of: str = Query(...)):
    """Machines in the yard that can be issued to a site on this sim date."""
    d = _as_of(as_of)
    s = _snap(d)
    avail = s["machines"][s["machines"].status == "AVAILABLE"][
        ["equipment_id", "type", "rate_per_day"]].sort_values("equipment_id")
    sites = STATE()["frames"]["site"].sort_values("site_id")
    return clean({
        "as_of": str(d),
        "rows": avail,
        "sites": sites.to_dict("records"),
        "naming_note": ("check_in_date is the day the machine leaves the yard "
                        "for the site — the brief's 'check-in' means going out on rent"),
    })


@app.post("/api/rentals/checkin")
def checkin(body: CheckinBody, as_of: str = Query(...)):
    """
    Outcome 2 — issue a machine to a site. Opens a rental at the sim date.
    check_in_date is the dispatch day (machine leaves yard), per the flyer schema.
    """
    d = _as_of(as_of)
    eid = body.equipment_id.strip().upper()
    site = body.site_id.strip().upper()
    try:
        ret = dt.date.fromisoformat(body.expected_return_date)
    except ValueError:
        raise HTTPException(400, "expected_return_date must be YYYY-MM-DD")
    if ret < d:
        raise HTTPException(400, "expected_return_date must be on or after as_of")
    if ret > config.SIM_END:
        raise HTTPException(400, f"expected_return_date must be on or before {config.SIM_END}")

    f = STATE()["frames"]
    if eid not in set(f["equipment"].equipment_id):
        raise HTTPException(404, f"unknown equipment_id {eid}")
    if site not in set(f["site"].site_id):
        raise HTTPException(404, f"unknown site_id {site}")

    s = _snap(d)
    m = s["machines"][s["machines"].equipment_id == eid]
    if not len(m):
        raise HTTPException(404, f"unknown equipment_id {eid}")
    if m.iloc[0].status != "AVAILABLE":
        raise HTTPException(409, f"{eid} is not available ({m.iloc[0].status})")

    con = db.connect()
    try:
        cur = con.execute(
            "insert into rental (equipment_id, site_id, check_in_date,"
            " expected_return_date, check_out_date)"
            " values (?,?,?,?,NULL)",
            (eid, site, str(d), str(ret)))
        rid = int(cur.lastrowid)
        con.commit()
    except Exception as exc:
        if "UNIQUE" in str(exc):
            raise HTTPException(409, f"{eid} already has an open rental")
        raise
    finally:
        con.close()
    reload_state()
    return clean({
        "rental_id": rid,
        "equipment_id": eid,
        "site_id": site,
        "check_in_date": str(d),
        "expected_return_date": str(ret),
        "status": "OPEN",
    })


@app.get("/api/machine/{equipment_id}")
def machine(equipment_id: str, as_of: str = Query(...)):
    """Drill-down behind every action-queue row. The one-way 'why' link."""
    d = _as_of(as_of)
    s = _snap(d)
    m = s["machines"]
    row = m[m.equipment_id == equipment_id]
    if not len(row):
        raise HTTPException(404, f"unknown equipment_id {equipment_id}")
    e = s["enriched"]
    hist = e[(e.equipment_id == equipment_id) & (e.status != "NOT_STARTED")]
    f = STATE()["frames"]
    u = metrics.usage_window(
        f["usage"][f["usage"].rental_id.isin(hist.rental_id)], d,
        since=d - dt.timedelta(days=29))
    return clean({
        "as_of": s["as_of"],
        "machine": row.iloc[0].to_dict(),
        "rentals": hist[["rental_id", "site_id", "check_in_date",
                         "expected_return_date", "check_out_date", "status",
                         "days_out", "days_over", "utilisation",
                         "fuel_per_engine_hour"]].sort_values(
                             "check_in_date", ascending=False).head(20),
        "recent_usage": u.sort_values("log_date"),
        "qr_payload": equipment_id,
    })


@app.post("/api/rentals/{rental_id}/checkout")
def checkout(rental_id: int, as_of: str = Query(...)):
    """
    Outcome 2's one write. Closes an open rental at the sim date and drops
    usage rows from that day forward, so days_out == usage_days still holds.
    Guards are enforced by the schema; these are the friendly errors.
    """
    d = _as_of(as_of)
    con = db.connect()
    try:
        row = con.execute(
            "select equipment_id, check_in_date, check_out_date from rental"
            " where rental_id = ?", (rental_id,)).fetchone()
        if row is None:
            raise HTTPException(404, f"unknown rental {rental_id}")
        eid, ci, co = row
        if co is not None and co <= str(d):
            raise HTTPException(409, f"{eid} already returned on {co}")
        if ci > str(d):
            raise HTTPException(409, f"{eid} is not out yet (starts {ci})")
        con.execute("delete from usage_log where rental_id = ? and log_date >= ?",
                    (rental_id, str(d)))
        con.execute("update rental set check_out_date = ? where rental_id = ?",
                    (str(d), rental_id))
        con.commit()
    finally:
        con.close()
    reload_state()
    return clean({"rental_id": rental_id, "equipment_id": eid,
                  "check_out_date": str(d), "status": "AVAILABLE"})


# ----------------------------------------------------------- alerts / outbox
@app.get("/api/alerts")
def alerts_api(as_of: str = Query(...)):
    """
    Notification-worthy alerts for this sim date — separate from the ops
    action queue. Pending rows have not been sent; sent rows mirror the outbox.
    """
    d = _as_of(as_of)
    pending, sent_keys = _alert_bundle(d)
    unsent = [a for a in pending if a["status"] == "pending"]
    return clean({
        "as_of": str(d),
        "pending": unsent,
        "sent_today": len(sent_keys),
        "pending_count": len(unsent),
        "note": ("Alerts are outbound messages. The action queue still holds "
                 "all operator tasks including internal-only items."),
    })


@app.get("/api/alerts/outbox")
def alerts_outbox(as_of: str = Query(...)):
    """Send-and-record trail — everything dispatched on or before this sim date."""
    d = _as_of(as_of)
    rows = db.outbox_list(d)
    return clean({"as_of": str(d), "count": len(rows), "rows": rows})


@app.post("/api/alerts/send")
def alerts_send(as_of: str = Query(...), alert_key: str = Query(...)):
    """Simulate sending one alert and append to the notification outbox."""
    d = _as_of(as_of)
    pending, _ = _alert_bundle(d)
    match = next((a for a in pending if a["alert_key"] == alert_key), None)
    if match is None:
        if alert_key in db.outbox_sent_keys(d):
            raise HTTPException(409, f"alert {alert_key} already sent for {d}")
        raise HTTPException(404, f"no pending alert {alert_key}")
    if match["status"] == "sent":
        raise HTTPException(409, f"alert {alert_key} already sent")

    sent_at = dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    row = {**match, "sent_at": sent_at}
    try:
        nid = db.outbox_insert(row)
    except Exception:
        raise HTTPException(409, f"alert {alert_key} already sent")
    return clean({"notification_id": nid, "alert_key": alert_key,
                  "sent_at": sent_at, "recipient": match["recipient"],
                  "channel": match["channel"]})


@app.post("/api/alerts/send-all")
def alerts_send_all(as_of: str = Query(...)):
    """Send every pending alert for this sim date and record each in the outbox."""
    d = _as_of(as_of)
    pending, _ = _alert_bundle(d)
    unsent = [a for a in pending if a["status"] == "pending"]
    sent_at = dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    ids = []
    for a in unsent:
        try:
            ids.append(db.outbox_insert({**a, "sent_at": sent_at}))
        except Exception:
            pass
    return clean({"as_of": str(d), "sent_count": len(ids),
                  "notification_ids": ids})


# ------------------------------------------------------------ anomalies
@app.get("/api/anomalies")
def anomalies(as_of: str = Query(...)):
    d = _as_of(as_of)
    scored, rules = _detect(d)
    rows = detect.anomaly_rows(scored, STATE()["models"]) if len(scored) else pd.DataFrame()
    return clean({"as_of": str(d),
                  "rules": rules,
                  "statistical": rows,
                  "lookback_days": 21,
                  "sustain_days": config.ANOMALY_SUSTAIN_DAYS})


@app.get("/api/anomalies/scorecard")
def scorecard():
    """Measured on the replay period only - out of sample, never in-sample."""
    return clean({"layers": STATE()["scorecard"], "by_type": STATE()["by_type"],
                  "evaluated_on": f"{config.REPLAY_START} to {config.SIM_END}",
                  "note": ("OFF_BOOK excluded from the statistical layers - it "
                           "changes only operator_id, which the numeric bands "
                           "cannot see. The hard rule owns it.")})


# ------------------------------------------------------------- forecasting
@app.get("/api/forecast")
def forecast_api(as_of: str = Query(...)):
    """
    Model comparison and the per-series winner. MASE below 1 means the model
    beat the naive baseline; anything at or above 1 did not, and says so.
    """
    d = _as_of(as_of)
    rows, summary = _shortfall(d)
    w = STATE()["winners"]
    return clean({
        "as_of": str(d), **summary,
        "rows": rows,
        "model_comparison": STATE()["fc_comparison"],
        "winners": w.to_dict("records") if len(w) else [],
        "metric_note": ("MAE and MASE, not sMAPE - sMAPE divides by the actual "
                        "and rental counts are frequently zero"),
        "backtest_note": (f"rolling origin inside history only "
                          f"({config.SIM_START} to {config.HISTORY_END})"),
    })


@app.get("/api/redeploy")
def redeploy_api(as_of: str = Query(...)):
    """Under-used machine plus predicted shortage elsewhere, with a figure."""
    d = _as_of(as_of)
    rows, summary = _shortfall(d)
    s = _snap(d)
    rd = forecast.redeploy(rows, s["machines"], s["action_queue"])
    return clean({"as_of": str(d), "rows": rd,
                  "total_recoverable": round(float(rd.est_revenue_recovered.sum()), 0)
                                       if len(rd) else 0.0,
                  "assumption": "flat 2-day transit netted off; transport cost out of scope"})