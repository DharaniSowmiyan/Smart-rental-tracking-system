"""
Face 2 - world generator.

Simulates 24 months of rentals and daily usage, plants labelled anomalies,
and refuses to finish if the world is degenerate.

The generative knobs below are HIDDEN. Nothing outside this file may import
them. They are the structure the models are supposed to rediscover.
"""
import sys, json
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
import db

# ---------------------------------------------------------------- hidden
SITE_DEMAND = {"S001": 1.6, "S002": 1.1, "S003": 1.3,
               "S004": 0.5, "S005": 0.9, "S006": 0.7}
TYPE_DEMAND = {"Excavator": 1.5, "Bulldozer": 1.0,
               "Grader": 0.8, "Crane": 0.6}
SEASON = {1: 1.35, 2: 1.40, 3: 1.30, 4: 1.05, 5: 0.85, 6: 0.55,
          7: 0.50, 8: 0.55, 9: 0.80, 10: 1.15, 11: 1.45, 12: 1.50}
BASE_LAMBDA = 0.62

DURATION = {"Excavator": (15, 45), "Bulldozer": (10, 30),
            "Grader": (7, 21), "Crane": (5, 15)}
ENGINE_BASE = {"Excavator": 6.5, "Bulldozer": 6.0,
               "Grader": 5.5, "Crane": 4.5}
FUEL_PER_HR = {"Excavator": 12.0, "Bulldozer": 11.0,
               "Grader": 8.0, "Crane": 6.0}
ON_SITE_HOURS = (8.0, 12.0)
INTENSITY_SIGMA = 0.45

OVERRUN_RATE = 0.05
# (probability of running late, max extra days) - hidden
SITE_LATE = {"S001": (0.08, 2), "S002": (0.25, 3), "S003": (0.55, 6),
             "S004": (0.15, 2), "S005": (0.35, 4), "S006": (0.20, 3)}
UNASSIGNED_RATE = 0.03
ZERO_USE_RATE = 0.02
USAGE_ANOM_RATE = 0.05
N_OPERATORS = 40

SITE_NAMES = {"S001": "Northgate Yard", "S002": "Riverside Works",
              "S003": "Hilltop Quarry", "S004": "Depot Four",
              "S005": "Eastfield Site", "S006": "Southcross Plant"}


def _iso(d):
    return d.isoformat()


# ------------------------------------------------------------- static rows
def _make_sites():
    return [(s, SITE_NAMES[s]) for s in config.SITES]


def _make_equipment(rng):
    fleet, n = {}, 1001
    for t, count in config.FLEET_MIX.items():
        for _ in range(count):
            eid = f"EQX{n}"
            rate = round(config.RATE_PER_DAY[t] * rng.uniform(0.92, 1.08), -2)
            fleet[eid] = {"type": t, "rate": float(rate)}
            n += 1
    return fleet


# ---------------------------------------------------------------- rentals
def _simulate_rentals(rng, fleet):
    by_type = {}
    for eid, m in fleet.items():
        by_type.setdefault(m["type"], []).append(eid)

    busy_until = {eid: config.SIM_START for eid in fleet}
    rentals, unfilled = [], []
    rid = 1

    week = config.SIM_START
    while week <= config.SIM_END:
        month = week.month
        for site in config.SITES:
            for typ in config.TYPES:
                lam = (BASE_LAMBDA * SITE_DEMAND[site]
                       * TYPE_DEMAND[typ] * SEASON[month])
                demand = int(rng.poisson(lam))
                filled = 0
                for _ in range(demand):
                    start = week + dt.timedelta(days=int(rng.integers(0, 7)))
                    if start > config.SIM_END:
                        continue
                    free = [e for e in by_type[typ] if busy_until[e] <= start]
                    if not free:
                        continue
                    eid = free[int(rng.integers(0, len(free)))]

                    lo, hi = DURATION[typ]
                    planned = int(rng.integers(lo, hi + 1))
                    expected = start + dt.timedelta(days=planned)

                    label = None
                    if rng.random() < OVERRUN_RATE:
                        delay = int(rng.integers(5, 21))
                        label = "OVERDUE"
                    else:
                        delay = int(rng.integers(-2, 2))
                        p, mx = SITE_LATE[site]
                        if rng.random() < p:
                            delay += int(rng.integers(1, mx + 1))

                    actual = expected + dt.timedelta(days=delay)
                    if actual <= start:
                        actual = start + dt.timedelta(days=1)

                    site_id = site
                    if rng.random() < UNASSIGNED_RATE:
                        site_id, label = None, "UNASSIGNED"
                    elif label is None and rng.random() < ZERO_USE_RATE:
                        label = "ZERO_USE"

                    rentals.append({
                        "rental_id": rid, "equipment_id": eid,
                        "site_id": site_id, "type": typ,
                        "check_in": start, "expected": expected,
                        "check_out": actual, "planted_label": label,
                        "demand_site": site,
                    })
                    busy_until[eid] = actual
                    rid += 1
                    filled += 1

                if demand > filled:
                    unfilled.append({"week": _iso(week), "site_id": site,
                                     "type": typ, "short": demand - filled})
        week += dt.timedelta(days=7)

    for r in rentals:
        if r["check_out"] > config.SIM_END:
            r["check_out_stored"] = None
            r["last_day"] = config.SIM_END
        else:
            r["check_out_stored"] = r["check_out"]
            r["last_day"] = r["check_out"] - dt.timedelta(days=1)
    return rentals, unfilled


# ------------------------------------------------------------------ usage
def _simulate_usage(rng, fleet, rentals):
    operators = [f"OP{1000 + i}" for i in range(1, N_OPERATORS + 1)]
    rows = []
    for r in rentals:
        typ = r["type"]
        zero_use = r["planted_label"] in ("ZERO_USE", "UNASSIGNED")
        intensity = (float(rng.lognormal(0.0, INTENSITY_SIGMA))
                     if not zero_use else float(rng.uniform(0.0, 0.08)))
        op = operators[int(rng.integers(0, len(operators)))]
        unassigned = r["planted_label"] == "UNASSIGNED"

        day = r["check_in"]
        while day <= r["last_day"]:
            wd = day.weekday()
            wf = 0.15 if wd == 6 else (0.70 if wd == 5 else 1.0)
            engine = ENGINE_BASE[typ] * intensity * wf * rng.normal(1.0, 0.12)
            engine = max(0.0, float(engine))
            on_site = float(rng.uniform(*ON_SITE_HOURS))
            idle = max(0.0, on_site - engine)
            fuel = max(0.0, engine * FUEL_PER_HR[typ] * rng.normal(1.0, 0.10))

            rows.append({
                "rental_id": r["rental_id"],
                "equipment_id": r["equipment_id"],
                "log_date": _iso(day),
                "engine_hours": round(engine, 2),
                "idle_hours": round(idle, 2),
                "fuel_used": round(float(fuel), 2),
                "operator_id": None if unassigned else op,
                "planted_label": None,
            })
            day += dt.timedelta(days=1)
    return pd.DataFrame(rows)


# ------------------------------------------------------- planted anomalies
def _episode(rng, usage, pool, n_rows, lo=3, hi=6):
    """
    Pick contiguous runs of days inside a single rental, not scattered days.

    Real misuse is an episode - a machine idles for a week, an operator stops
    logging for a few days. Isolated single days also make the sustained-breach
    rule meaningless, because nothing can ever be sustained.
    """
    chosen, avail = [], set(int(x) for x in pool)
    idx = set(usage.index.tolist())
    while len(chosen) < n_rows and avail:
        i = int(rng.choice(sorted(avail)))
        rid = usage.at[i, "rental_id"]
        j = i
        for _ in range(int(rng.integers(lo, hi + 1))):
            if j not in idx or j not in avail or usage.at[j, "rental_id"] != rid:
                break
            chosen.append(j); avail.discard(j); j += 1
        avail.discard(i)
    return np.array(chosen[:n_rows], dtype=int)


def _plant(rng, usage):
    n = len(usage)
    med_ratio = (usage.fuel_used / usage.engine_hours.replace(0, np.nan)) \
                    .groupby(usage.equipment_id).median()

    def free():
        return usage[usage.planted_label.isna()].index.to_numpy()

    idx = _episode(rng, usage, free(), max(1, int(n * USAGE_ANOM_RATE * 0.30)))
    usage.loc[idx, "idle_hours"] = (usage.loc[idx, "idle_hours"] * 2.5).round(2)
    usage.loc[idx, "engine_hours"] = (usage.loc[idx, "engine_hours"] * 0.40).round(2)
    usage.loc[idx, "planted_label"] = "IDLE_ABUSE"

    live = usage[(usage.engine_hours > 1.0) & usage.planted_label.isna()].index.to_numpy()
    idx = _episode(rng, usage, live, max(1, int(n * USAGE_ANOM_RATE * 0.25)))
    usage.loc[idx, "operator_id"] = None
    usage.loc[idx, "planted_label"] = "OFF_BOOK"

    idx = _episode(rng, usage, free(), max(1, int(n * USAGE_ANOM_RATE * 0.20)))
    usage.loc[idx, "fuel_used"] = (usage.loc[idx, "fuel_used"] * 1.8).round(2)
    usage.loc[idx, "planted_label"] = "FUEL_MISMATCH"

    # compound: each field inside its own band, the combination never seen
    q = usage.groupby("equipment_id")[["engine_hours", "idle_hours"]].quantile(0.85)
    idx = _episode(rng, usage, free(), max(1, int(n * USAGE_ANOM_RATE * 0.25)))
    for i in idx:
        eid = usage.at[i, "equipment_id"]
        if eid not in q.index:
            continue
        e = float(q.at[eid, "engine_hours"])
        usage.at[i, "engine_hours"] = round(e, 2)
        usage.at[i, "idle_hours"] = round(float(q.at[eid, "idle_hours"]), 2)
        usage.at[i, "fuel_used"] = round(e * float(med_ratio.get(eid, 10.0)) * 1.25, 2)
        usage.at[i, "planted_label"] = "COMPOUND"
    return usage


# --------------------------------------------------------------- persist
def _persist(fleet, rentals, usage):
    db.execute("insert into site values (?,?)", _make_sites())
    db.execute("insert into equipment values (?,?,?)",
               [(e, m["type"], m["rate"]) for e, m in fleet.items()])
    db.execute(
        "insert into rental (rental_id, equipment_id, site_id, check_in_date,"
        " expected_return_date, check_out_date, planted_label)"
        " values (?,?,?,?,?,?,?)",
        [(int(r["rental_id"]), r["equipment_id"], r["site_id"],
          _iso(r["check_in"]), _iso(r["expected"]),
          _iso(r["check_out_stored"]) if r["check_out_stored"] else None,
          r["planted_label"]) for r in rentals])
    db.execute(
        "insert into usage_log (rental_id, log_date, engine_hours,"
        " idle_hours, fuel_used, operator_id, planted_label)"
        " values (?,?,?,?,?,?,?)",
        [(int(r.rental_id), r.log_date, float(r.engine_hours),
          float(r.idle_hours), float(r.fuel_used),
          r.operator_id if isinstance(r.operator_id, str) else None,
          r.planted_label if isinstance(r.planted_label, str) else None)
         for r in usage.itertuples(index=False)])


# ---------------------------------------------------------------- audits
def _audit(fleet, rentals, usage, unfilled):
    days = (config.SIM_END - config.SIM_START).days + 1
    supply = len(fleet) * days
    rented = len(usage)

    util_by_type = {}
    u = usage.copy()
    u["type"] = u.equipment_id.map({e: m["type"] for e, m in fleet.items()})
    for t, g in u.groupby("type"):
        tot = g.engine_hours.sum() + g.idle_hours.sum()
        util_by_type[t] = round(float(g.engine_hours.sum() / tot), 3) if tot else 0.0

    short = pd.DataFrame(unfilled)
    in_replay = 0
    if len(short):
        in_replay = int((short.week >= _iso(config.REPLAY_START)).sum())

    ratio = (usage.fuel_used / usage.engine_hours.replace(0, np.nan)).dropna()
    total_hours = usage.engine_hours + usage.idle_hours

    stats = {
        "rentals": len(rentals),
        "usage_rows": int(rented),
        "fleet_utilisation": round(rented / supply, 3),
        "utilisation_by_type": util_by_type,
        "unfilled_weeks": int(len(short)),
        "unfilled_weeks_in_replay": in_replay,
        "open_at_sim_end": sum(1 for r in rentals if r["check_out_stored"] is None),
        "planted_rental": pd.Series([r["planted_label"] for r in rentals])
                            .value_counts().to_dict(),
        "planted_usage": usage.planted_label.value_counts().to_dict(),
        "fuel_ratio_std": round(float(ratio.std()), 3),
        "total_hours_std": round(float(total_hours.std()), 3),
    }

    assert stats["unfilled_weeks"] >= 20, \
        f"world is over-supplied - only {stats['unfilled_weeks']} short weeks"
    assert in_replay >= 1, "no unfilled demand in replay - strip 4 would be blank"
    assert 0.55 <= stats["fleet_utilisation"] <= 0.90, \
        f"utilisation {stats['fleet_utilisation']} outside target band"
    assert stats["open_at_sim_end"] >= 5, "no live rentals at sim end"
    assert stats["fuel_ratio_std"] > 0.3, "fuel is a fixed multiple of engine - leakage"
    assert stats["total_hours_std"] > 0.5, "engine+idle is constant - leakage"
    return stats


# ------------------------------------------------------------ flyer check
def _flyer_rows():
    return [
        ("EQX1001", "Excavator", "S003", "2025-04-01", "2025-04-16", 1.5, 10, 15, "OP101"),
        ("EQX1002", "Crane", None, "2025-03-10", "2025-03-30", 0, 11, 20, None),
        ("EQX1003", "Bulldozer", "S002", "2025-02-15", "2025-03-11", 7.5, 0.5, 25, "OP203"),
        ("EQX1004", "Excavator", "S004", "2025-05-05", "2025-05-15", 2, 9, 10, "OP106"),
        ("EQX1005", "Bulldozer", "S036", "2025-01-01", "2025-01-31", 8, 0, 30, "OP301"),
        ("EQX1006", "Grader", "S001", "2025-04-05", "2025-04-23", 3, 6, 18, "OP114"),
        ("EQX1007", "Excavator", None, "2025-03-20", "2025-04-01", 0, 12, 12, None),
    ]


def flyer_fixture(path):
    """Load their 7 rows, recompute Rental Days through the view."""
    import sqlite3
    if Path(path).exists():
        Path(path).unlink()
    con = sqlite3.connect(path)
    con.executescript(config.SCHEMA_PATH.read_text())
    con.execute("PRAGMA foreign_keys = ON")
    seen = set()
    for rid, (eid, typ, site, cin, cout, eng, idl, days, op) in enumerate(_flyer_rows(), 1):
        if site and site not in seen:
            con.execute("insert into site values (?,?)", (site, site))
            seen.add(site)
        con.execute("insert into equipment values (?,?,?)",
                    (eid, typ, config.RATE_PER_DAY[typ]))
        con.execute("insert into rental (rental_id, equipment_id, site_id,"
                    " check_in_date, expected_return_date, check_out_date)"
                    " values (?,?,?,?,?,?)", (rid, eid, site, cin, cout, cout))
        d0 = dt.date.fromisoformat(cin)
        d1 = dt.date.fromisoformat(cout)
        for k in range((d1 - d0).days):
            con.execute("insert into usage_log (rental_id, log_date,"
                        " engine_hours, idle_hours, fuel_used, operator_id)"
                        " values (?,?,?,?,?,?)",
                        (rid, _iso(d0 + dt.timedelta(days=k)),
                         float(eng), float(idl), float(eng) * 10.0, op))
    con.commit()
    out = pd.read_sql_query("select * from v_flyer_table", con)
    con.close()
    out["their_days"] = [r[7] for r in _flyer_rows()]
    return out


# ------------------------------------------------------------------ entry
def generate(verbose=True):
    rng = np.random.default_rng(config.SEED)
    db.init_db()
    fleet = _make_equipment(rng)
    rentals, unfilled = _simulate_rentals(rng, fleet)
    usage = _simulate_usage(rng, fleet, rentals)
    usage = _plant(rng, usage)
    _persist(fleet, rentals, usage)
    stats = _audit(fleet, rentals, usage, unfilled)

    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (config.ARTIFACTS / "gen_stats.json").write_text(json.dumps(stats, indent=2))
    if verbose:
        print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    generate()