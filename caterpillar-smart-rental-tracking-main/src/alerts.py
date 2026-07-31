"""
Alerts and notification outbox — separate from the ops action queue.

The action queue lists everything that needs an operator decision (including
internal items like LONG_UNRENTED). Alerts are the subset that warrant an
outbound message; the outbox records what was sent and when.
"""
import datetime as dt

import pandas as pd

# Reasons that generate a notification (not every action-queue row)
NOTIFY_REASONS = frozenset({
    "OVERDUE", "DUE_SOON",
    "UNASSIGNED_BUT_RUNNING", "ZERO_USE_RENTAL",
    "COMBINATION_UNSEEN", "OUT_OF_RANGE",
})

CHANNEL = "email"


def alert_key(equipment_id, reason, as_of):
    return f"{equipment_id}:{reason}:{as_of}"


def recipient(site_id, reason):
    if site_id:
        return f"site-{site_id}@fleet.local"
    if reason in ("COMBINATION_UNSEEN", "OUT_OF_RANGE",
                  "UNASSIGNED_BUT_RUNNING", "ZERO_USE_RENTAL"):
        return "anomaly-desk@fleet.local"
    return "ops@fleet.local"


def compose_message(row):
    eid = row.get("equipment_id", "—")
    site = row.get("site_id") or "yard"
    reason = (row.get("reason") or "").replace("_", " ")
    detail = row.get("detail") or ""
    action = row.get("action") or "Review"
    return (f"[{reason}] {eid} @ {site}: {detail}. "
            f"Recommended action: {action}.")


def _row_alert(row, as_of, source):
    reason = row.get("reason")
    if reason not in NOTIFY_REASONS:
        return None
    eid = row["equipment_id"]
    site = row.get("site_id")
    msg = compose_message(row)
    return {
        "alert_key": alert_key(eid, reason, as_of),
        "as_of": as_of,
        "equipment_id": eid,
        "site_id": site,
        "reason": reason,
        "severity": row.get("severity"),
        "detail": row.get("detail"),
        "action": row.get("action"),
        "channel": CHANNEL,
        "recipient": recipient(site, reason),
        "message": msg,
        "source": source,
        "status": "pending",
    }


def build_alerts(as_of, action_queue, rule_rows, stat_rows):
    """
    Derive notification-worthy alerts from ops and anomaly signals.
    Does not include internal-only queue items (LONG_UNRENTED, IDLE_ON_RENT).
    """
    as_of = str(as_of)
    seen, out = set(), []

    if len(action_queue):
        for row in action_queue.to_dict("records"):
            a = _row_alert(row, as_of, "action_queue")
            if a and a["alert_key"] not in seen:
                seen.add(a["alert_key"])
                out.append(a)

    for df, source in ((rule_rows, "hard_rule"), (stat_rows, "statistical")):
        if df is None or not len(df):
            continue
        for row in df.to_dict("records"):
            a = _row_alert(row, as_of, source)
            if a and a["alert_key"] not in seen:
                seen.add(a["alert_key"])
                out.append(a)

    out.sort(key=lambda x: (x.get("severity") or 9, x["reason"]))
    return out


def mark_sent(alerts, sent_keys):
    sent = set(sent_keys or ())
    for a in alerts:
        if a["alert_key"] in sent:
            a["status"] = "sent"
    return alerts
