"""
Face 3 - pure domain layer.

Every number the two dashboards display. Takes DataFrames in, returns
DataFrames out. No database, no framework, no file I/O, no randomness.

Sim-date discipline: only usage_window() and rental_state() touch raw rows,
and both filter on date. Everything else is built on their output, so no
function can accidentally see past as_of.

Conventions (printed on screen, per the plan):
  idle is disjoint from engine hours - machine on site, engine off
  utilisation = engine / (engine + idle), never engine / shift
  every ratio is sum-then-divide, never the mean of per-row ratios
  occupancy and engine-utilisation are different numbers and both are reported
"""
import datetime as dt
import numpy as np
import pandas as pd


def _d(x):
    return x if isinstance(x, dt.date) else dt.date.fromisoformat(str(x))


def _safe_div(a, b):
    b = np.where(np.asarray(b, dtype=float) == 0, np.nan, b)
    return np.asarray(a, dtype=float) / b


# ------------------------------------------------------------ as-of gates
def usage_window(usage, as_of, since=None):
    """Usage rows in (since, as_of]. One of the two raw-data gates."""
    u = usage[usage.log_date <= str(_d(as_of))]
    if since is not None:
        u = u[u.log_date >= str(_d(since))]
    return u.copy()


def rental_state(rental, as_of, due_soon_days=3):
    """
    Per-rental state on a date. The other raw-data gate.
    A rental is open if it has started and has not been returned by as_of.
    """
    a = str(_d(as_of))
    r = rental.copy()
    r["started"] = r.check_in_date <= a
    r["open"] = r.started & (r.check_out_date.isna() | (r.check_out_date > a))

    ci = pd.to_datetime(r.check_in_date)
    ex = pd.to_datetime(r.expected_return_date)
    co = pd.to_datetime(r.check_out_date)
    now = pd.Timestamp(a)

    end = co.where(~r["open"], now + pd.Timedelta(days=1))
    r["days_out"] = (end - ci).dt.days.clip(lower=0)
    r["days_to_due"] = (ex - now).dt.days

    r["days_over"] = np.where(r["open"], (now - ex).dt.days, (co - ex).dt.days)
    r["days_over"] = pd.Series(r["days_over"], index=r.index).clip(lower=0)
    r.loc[~r.started, ["days_out", "days_over"]] = 0

    r["status"] = "CLOSED"
    r.loc[~r.started, "status"] = "NOT_STARTED"
    r.loc[r["open"], "status"] = "OPEN"
    r.loc[r["open"] & (r.days_to_due <= due_soon_days), "status"] = "DUE_SOON"
    r.loc[r["open"] & (r.days_over > 0), "status"] = "OVERDUE"
    return r


# ------------------------------------------------------- usage aggregation
def rental_usage(usage, as_of, since=None):
    """Per-rental usage totals in the window. Sum-then-divide for ratios."""
    u = usage_window(usage, as_of, since)
    g = u.groupby("rental_id").agg(
        engine_hours=("engine_hours", "sum"),
        idle_hours=("idle_hours", "sum"),
        fuel_used=("fuel_used", "sum"),
        usage_days=("log_date", "count"),
        last_log=("log_date", "max"),
    ).reset_index()
    g["utilisation"] = _safe_div(g.engine_hours, g.engine_hours + g.idle_hours)
    g["fuel_per_engine_hour"] = _safe_div(g.fuel_used, g.engine_hours)
    return g


def enrich(rental, equipment, usage, as_of, since=None, due_soon_days=3):
    """
    rental_state + rental_usage + equipment on one frame. The workhorse.

    since=None gives lifetime usage (used to fit the type reference).
    since=<date> gives windowed usage (used by the dashboards).
    Rental state is always point-in-time regardless of the window.
    """
    st = rental_state(rental, as_of, due_soon_days)
    ru = rental_usage(usage, as_of, since)
    df = st.merge(ru, on="rental_id", how="left")
    df = df.merge(equipment, on="equipment_id", how="left")
    for c in ("engine_hours", "idle_hours", "fuel_used", "usage_days"):
        df[c] = df[c].fillna(0.0)
    df["idle_share"] = _safe_div(df.idle_hours, df.engine_hours + df.idle_hours)
    df["overrun_cost"] = df.days_over * df.rate_per_day
    df["idle_cost"] = np.nan_to_num(df.idle_share) * df.rate_per_day * df.usage_days
    df["billed"] = df.days_out * df.rate_per_day
    return df


def type_reference(enriched, min_days=5):
    """
    Median utilisation and fuel ratio per type. Fit once on history and pass
    forward - recomputing per sim date makes flags flicker during replay.
    Rentals under min_days are excluded: a 2-day utilisation figure is noise.
    """
    e = enriched[(enriched.usage_days >= min_days) & enriched.utilisation.notna()]
    return e.groupby("type").agg(
        median_utilisation=("utilisation", "median"),
        median_fuel_per_engine_hour=("fuel_per_engine_hour", "median"),
    ).to_dict("index")


# ----------------------------------------------------------- machine state
def machine_status(equipment, enriched, as_of, sim_start, long_unrented_days=14):
    """One row per machine. Status is derived, never stored."""
    a = pd.Timestamp(str(_d(as_of)))
    live = enriched[enriched["open"]]
    m = equipment.merge(
        live[["equipment_id", "rental_id", "site_id", "status", "days_to_due",
              "days_over", "utilisation", "idle_share", "usage_days"]],
        on="equipment_id", how="left")
    m["status"] = m.status.fillna("AVAILABLE")

    closed = enriched[(enriched.status == "CLOSED") & enriched.check_out_date.notna()]
    m["last_returned"] = m.equipment_id.map(
        closed.groupby("equipment_id").check_out_date.max())

    since_back = (a - pd.to_datetime(m.last_returned)).dt.days
    never = (a - pd.Timestamp(str(_d(sim_start)))).days
    m["days_idle_in_yard"] = np.where(
        m.status == "AVAILABLE", since_back.fillna(never), np.nan)
    m["long_unrented"] = (m.status == "AVAILABLE") & \
                         (m.days_idle_in_yard >= long_unrented_days)
    return m


# ------------------------------------------------------------ ops strip 1
def ops_summary(enriched, machines):
    live = enriched[enriched["open"]]
    overdue = live[live.days_over > 0]
    yard = machines[machines.long_unrented]
    n = len(machines)
    return {
        "fleet_size": n,
        "on_rent": int(len(live)),
        "bleeding_per_day": round(float(
            (np.nan_to_num(live.idle_share) * live.rate_per_day).sum()), 0),
        "overdue_count": int(len(overdue)),
        "overdue_pct_of_fleet": round(len(overdue) / n, 3) if n else 0.0,
        "overrun_accrued": round(float(overdue.overrun_cost.sum()), 0),
        "long_unrented_count": int(len(yard)),
        "long_unrented_per_day": round(float(yard.rate_per_day.sum()), 0),
    }


# ------------------------------------------------------------ ops strip 2
def action_queue(enriched, machines, type_ref, underutil_fraction=0.50,
                 sustain_days=5, due_soon_days=3):
    """
    Rule-driven rows only; detect.py appends anomaly rows.
    One row per machine at its highest severity, sorted by cost of inaction.
    """
    live = enriched[enriched["open"]].copy()
    rows = []

    for r in live[live.days_over > 0].itertuples(index=False):
        rows.append(dict(equipment_id=r.equipment_id, site_id=r.site_id,
                         reason="OVERDUE", severity=1,
                         detail=f"{int(r.days_over)} days overdue",
                         cost=float(r.overrun_cost), action="Call site"))

    for r in live[(live.days_over == 0) &
                  (live.days_to_due <= due_soon_days)].itertuples(index=False):
        rows.append(dict(equipment_id=r.equipment_id, site_id=r.site_id,
                         reason="DUE_SOON", severity=2,
                         detail=f"due in {int(r.days_to_due)} days",
                         cost=float(r.rate_per_day), action="Notify"))

    for r in live.itertuples(index=False):
        ref = type_ref.get(r.type)
        if ref is None or r.usage_days < sustain_days or pd.isna(r.utilisation):
            continue
        if r.utilisation < underutil_fraction * ref["median_utilisation"]:
            rows.append(dict(
                equipment_id=r.equipment_id, site_id=r.site_id,
                reason="IDLE_ON_RENT", severity=3,
                detail=f"{r.utilisation:.0%} utilised vs "
                       f"{ref['median_utilisation']:.0%} type median",
                cost=float(np.nan_to_num(r.idle_share) * r.rate_per_day),
                action="Call customer - right-size"))

    for r in machines[machines.long_unrented].itertuples(index=False):
        rows.append(dict(equipment_id=r.equipment_id, site_id=None,
                         reason="LONG_UNRENTED", severity=4,
                         detail=f"unrented {int(r.days_idle_in_yard)} days",
                         cost=float(r.rate_per_day),
                         action="Redeploy or divest"))

    cols = ["equipment_id", "site_id", "reason", "severity",
            "detail", "cost", "action"]
    if not rows:
        return pd.DataFrame(columns=cols)
    q = pd.DataFrame(rows).sort_values(["severity", "cost"], ascending=[True, False])
    return (q.drop_duplicates("equipment_id", keep="first")
             .sort_values(["severity", "cost"], ascending=[True, False])
             .reset_index(drop=True))[cols]


# ------------------------------------------------------------ ops strip 3
def fleet_grid(machines):
    g = machines.copy()
    g["bucket"] = g.status.map({"AVAILABLE": "Available", "OPEN": "On rent",
                                "DUE_SOON": "Due soon", "OVERDUE": "Overdue"})
    assert g.bucket.notna().all(), "unmapped machine status"
    out = pd.crosstab(g.type, g.bucket)
    for c in ["Available", "On rent", "Due soon", "Overdue"]:
        if c not in out.columns:
            out[c] = 0
    return out[["Available", "On rent", "Due soon", "Overdue"]].reset_index()


# --------------------------------------------------- utilisation dashboard
def utilisation_totals(usage, n_machines, as_of, window_start):
    """
    Computed from usage rows, not from rentals - a rental straddling the
    window start would otherwise be dropped whole and understate the window.

    occupancy    = machine-days on rent / machine-days owned   -> downtime
    engine_util  = engine / (engine + idle) while on rent      -> idle
    Conflating the two is what makes 'under-utilised' ambiguous.
    """
    a, w = _d(as_of), _d(window_start)
    days = (a - w).days + 1
    owned = n_machines * days
    u = usage_window(usage, a, w)
    rented = float(len(u))
    eng, idl = float(u.engine_hours.sum()), float(u.idle_hours.sum())
    return {
        "window_start": str(w), "window_days": days,
        "rental_days": rented,
        "engine_hours": round(eng, 0), "idle_hours": round(idl, 0),
        "downtime_days": owned - rented,
        "occupancy": round(rented / owned, 3) if owned else 0.0,
        "engine_utilisation": round(eng / (eng + idl), 3) if (eng + idl) else 0.0,
    }


def rollup(enriched, machines, by, type_ref=None):
    """One table, three groupings. by in {'site','type','machine'}."""
    key = {"site": "site_id", "type": "type", "machine": "equipment_id"}[by]
    e = enriched[enriched.usage_days > 0].copy()
    if by == "site":
        e = e[e.site_id.notna()]

    g = e.groupby(key).agg(
        rentals=("rental_id", "count"), units=("equipment_id", "nunique"),
        engine_hours=("engine_hours", "sum"), idle_hours=("idle_hours", "sum"),
        fuel_used=("fuel_used", "sum"), idle_cost=("idle_cost", "sum"),
        overrun_cost=("overrun_cost", "sum"), billed=("billed", "sum"),
    ).reset_index()
    g["utilisation"] = _safe_div(g.engine_hours, g.engine_hours + g.idle_hours)
    g["fuel_per_engine_hour"] = _safe_div(g.fuel_used, g.engine_hours)

    closed = e[e.status == "CLOSED"]
    if len(closed):
        d = closed.groupby(key).agg(
            avg_days_over=("days_over", "mean"),
            pct_late=("days_over", lambda s: float((s > 0).mean())),
        ).reset_index()
        g = g.merge(d, on=key, how="left")
    else:
        g["avg_days_over"] = np.nan
        g["pct_late"] = np.nan

    if by == "machine":
        g = g.merge(machines[["equipment_id", "type", "status",
                              "days_idle_in_yard"]], on="equipment_id", how="left")
        if type_ref:
            med = g.type.map(lambda t: (type_ref.get(t) or {}).get("median_utilisation"))
            g["vs_type_median"] = _safe_div(g.utilisation, med)
    return g.sort_values("utilisation").reset_index(drop=True)


def idle_trend(usage, as_of, since=None, freq="W"):
    u = usage_window(usage, as_of, since)
    u["log_date"] = pd.to_datetime(u.log_date)
    t = u.set_index("log_date").resample(freq).agg(
        engine_hours=("engine_hours", "sum"),
        idle_hours=("idle_hours", "sum")).reset_index()
    t["idle_share"] = _safe_div(t.idle_hours, t.engine_hours + t.idle_hours)
    return t


# --------------------------------------------------------------- entry
def snapshot(equipment, rental, usage, as_of, type_ref, sim_start,
             window_days=90, due_soon_days=3, long_unrented_days=14,
             underutil_fraction=0.50, sustain_days=5):
    """One entry function at the top of the stack. Everything for one date."""
    a = _d(as_of)
    window_start = max(_d(sim_start), a - dt.timedelta(days=window_days - 1))

    enr = enrich(rental, equipment, usage, a, since=None,
                 due_soon_days=due_soon_days)
    win = enrich(rental, equipment, usage, a, since=window_start,
                 due_soon_days=due_soon_days)
    mach = machine_status(equipment, enr, a, sim_start, long_unrented_days)

    return {
        "as_of": str(a),
        "enriched": enr,
        "machines": mach,
        "ops_summary": ops_summary(enr, mach),
        "action_queue": action_queue(enr, mach, type_ref, underutil_fraction,
                                     sustain_days, due_soon_days),
        "fleet_grid": fleet_grid(mach),
        "totals": utilisation_totals(usage, len(equipment), a, window_start),
        "by_site": rollup(win, mach, "site"),
        "by_type": rollup(win, mach, "type"),
        "by_machine": rollup(win, mach, "machine", type_ref),
        "idle_trend": idle_trend(usage, a, since=window_start),
    }