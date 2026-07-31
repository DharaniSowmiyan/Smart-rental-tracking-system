"""
Face 6 - the forward-looking layer: forecasting, revenue at risk, redeploy.

Target: rentals starting per week, two weeks ahead.

Grain. There are 24 site-x-type series and they are 66% zeros; the four
type-level series are 2-15% zeros. So the primary path forecasts at type
level and splits across sites by historical share (hierarchical forecasting
with proportional disaggregation), and the direct site-x-type path is kept
as the comparison rather than the default. Both are reported.

Metric. MAE and MASE, never sMAPE - sMAPE divides by the actual value and
the actuals here are frequently zero.

Leakage. Everything is fitted on data strictly before the forecast origin.
Forward availability uses expected_return_date, never check_out_date: the
actual return is the future, and a real system does not know it.
"""
import datetime as dt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SEASON_LAG = 52          # weekly data, annual seasonality
CROSTON_ALPHA = 0.1
MA_WINDOW = 8


def _d(x):
    return x if isinstance(x, dt.date) else dt.date.fromisoformat(str(x))


def _kstr(k):
    """One canonical key form. groupby hands back a scalar for a single
    grouping column and a tuple for several - a mismatch here silently makes
    every backtest winner unreachable."""
    return "|".join(str(x) for x in (k if isinstance(k, tuple) else (k,)))


# ------------------------------------------------------------ series build
def weekly_counts(rental, equipment, as_of, by=("site_id", "type")):
    """
    Rentals starting per week, zero-filled. Only rows whose check-in has
    already happened as of the forecast origin.
    """
    a = str(_d(as_of))
    r = rental[rental.check_in_date <= a].merge(
        equipment[["equipment_id", "type"]], on="equipment_id", how="left")
    r = r[r.site_id.notna()] if "site_id" in by else r
    r["week"] = pd.to_datetime(r.check_in_date).dt.to_period("W").dt.start_time
    if not len(r):
        return pd.DataFrame()
    weeks = pd.date_range(r.week.min(), r.week.max(), freq="W-MON")
    out = []
    for key, g in r.groupby(list(by)):
        s = g.groupby("week").size().reindex(weeks, fill_value=0)
        f = pd.DataFrame({"week": weeks, "n": s.values})
        for c, v in zip(by, key if isinstance(key, tuple) else (key,)):
            f[c] = v
        out.append(f)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ models
def seasonal_naive(y, h, lag=SEASON_LAG):
    """Same week last year. The bar every other model has to clear."""
    if len(y) >= lag:
        return np.array([y[-lag + i] if -lag + i < 0 else y[-1] for i in range(h)],
                        dtype=float)
    return np.repeat(float(y[-1]) if len(y) else 0.0, h)


def moving_average(y, h, window=MA_WINDOW):
    return np.repeat(float(np.mean(y[-window:])) if len(y) else 0.0, h)


def croston(y, h, alpha=CROSTON_ALPHA):
    """
    Intermittent demand. Splits the series into how big a request is when
    one arrives, and how often they arrive, then recombines. The correct
    family for zero-heavy counts, where a plain average returns a number
    that never actually occurs.
    """
    y = np.asarray(y, dtype=float)
    nz = np.flatnonzero(y)
    if not len(nz):
        return np.zeros(h)
    z = y[nz[0]]                      # smoothed demand size
    p = float(nz[0] + 1)              # smoothed interval
    q = 1
    for t in range(nz[0] + 1, len(y)):
        if y[t] > 0:
            z = alpha * y[t] + (1 - alpha) * z
            p = alpha * q + (1 - alpha) * p
            q = 1
        else:
            q += 1
    return np.repeat(z / p if p > 0 else 0.0, h)


SIMPLE = {"seasonal_naive": seasonal_naive,
          "moving_average": moving_average,
          "croston": croston}


# ------------------------------------------------------------ pooled model
def _feature_rows(df, by):
    """
    Lags and calendar only. No lag-52 - it would cost 52 of 96 weeks, and
    the month feature carries the same annual signal at a fraction of the price.
    """
    out = []
    for key, g in df.groupby(list(by), sort=False):
        g = g.sort_values("week").reset_index(drop=True)
        f = pd.DataFrame({"week": g.week, "y": g.n.astype(float)})
        for L in (1, 2, 3, 4):
            f[f"lag{L}"] = f.y.shift(L)
        f["roll4"] = f.y.shift(1).rolling(4).mean()
        f["roll12"] = f.y.shift(1).rolling(12).mean()
        f["month"] = f.week.dt.month
        f["woy"] = f.week.dt.isocalendar().week.astype(int)
        for c, v in zip(by, key if isinstance(key, tuple) else (key,)):
            f[c] = v
        out.append(f)
    return pd.concat(out, ignore_index=True)


FEATS = ["lag1", "lag2", "lag3", "lag4", "roll4", "roll12", "month", "woy"]


def fit_pooled(df, by):
    """One model over every series stacked - thin series borrow from busy ones."""
    f = _feature_rows(df, by).dropna(subset=FEATS)
    if len(f) < 50:
        return None, None
    cat = [c for c in by]
    X = pd.get_dummies(f[FEATS + cat], columns=cat)
    m = HistGradientBoostingRegressor(max_iter=200, max_depth=4,
                                      learning_rate=0.08, random_state=0)
    m.fit(X, f.y)
    return m, list(X.columns)


def predict_pooled(model, cols, df, by, h):
    """Recursive multi-step: each predicted week feeds the next week's lags."""
    if model is None:
        return {}
    out = {}
    for key, g in df.groupby(list(by), sort=False):
        g = g.sort_values("week")
        hist = list(g.n.astype(float).values)
        wk = g.week.iloc[-1]
        preds = []
        for _ in range(h):
            wk = wk + pd.Timedelta(days=7)
            row = {"lag1": hist[-1], "lag2": hist[-2], "lag3": hist[-3],
                   "lag4": hist[-4],
                   "roll4": float(np.mean(hist[-4:])),
                   "roll12": float(np.mean(hist[-12:])),
                   "month": wk.month,
                   "woy": int(pd.Timestamp(wk).isocalendar().week)}
            for c, v in zip(by, key if isinstance(key, tuple) else (key,)):
                row[c] = v
            X = pd.get_dummies(pd.DataFrame([row]), columns=list(by))
            X = X.reindex(columns=cols, fill_value=0)
            p = max(0.0, float(model.predict(X)[0]))
            preds.append(p)
            hist.append(p)
        out[key] = np.array(preds)
    return out


# ------------------------------------------------------------------ metrics
def mase_scale(y, lag=1):
    """In-sample naive error - the denominator MASE divides by."""
    y = np.asarray(y, dtype=float)
    if len(y) <= lag:
        return np.nan
    d = np.mean(np.abs(y[lag:] - y[:-lag]))
    return d if d > 0 else np.nan


# ----------------------------------------------------------------- backtest
def backtest(df, by, horizon=2, origins=10, min_train=60):
    """
    Rolling origin, inside history only. Train on everything before the
    origin, predict the next `horizon` weeks, slide forward, repeat.
    """
    weeks = np.sort(df.week.unique())
    if len(weeks) < min_train + horizon + origins:
        origins = max(1, len(weeks) - min_train - horizon)
    starts = np.linspace(min_train, len(weeks) - horizon - 1, origins).astype(int)

    recs = []
    for oi in starts:
        cut = weeks[oi]
        train = df[df.week <= cut]
        future = df[(df.week > cut) &
                    (df.week <= weeks[min(oi + horizon, len(weeks) - 1)])]
        if not len(future):
            continue
        pooled, cols = fit_pooled(train, by)
        ppred = predict_pooled(pooled, cols, train, by, horizon)

        for key, g in train.groupby(list(by), sort=False):
            y = g.sort_values("week").n.astype(float).values
            act = future[np.logical_and.reduce(
                [future[c] == v for c, v in zip(by, key if isinstance(key, tuple)
                                                else (key,))])]
            if not len(act):
                continue
            a = act.sort_values("week").n.astype(float).values[:horizon]
            sc = mase_scale(y)
            for name, fn in SIMPLE.items():
                p = fn(y, horizon)[:len(a)]
                recs.append(dict(model=name, origin=str(pd.Timestamp(cut).date()),
                                 key=_kstr(key), mae=float(np.mean(np.abs(p - a))),
                                 scale=sc))
            if key in ppred:
                p = ppred[key][:len(a)]
                recs.append(dict(model="pooled_gbm",
                                 origin=str(pd.Timestamp(cut).date()),
                                 key=_kstr(key), mae=float(np.mean(np.abs(p - a))),
                                 scale=sc))
    r = pd.DataFrame(recs)
    if not len(r):
        return pd.DataFrame(), pd.DataFrame()

    per_series = (r.groupby(["key", "model"])
                   .agg(mae=("mae", "mean"), scale=("scale", "mean"))
                   .reset_index())
    per_series["mase"] = per_series.mae / per_series.scale
    overall = (per_series.groupby("model")
                 .agg(mae=("mae", "mean"), mase=("mase", "mean"))
                 .reset_index().sort_values("mae"))
    winners = (per_series.sort_values("mae").groupby("key").first()
                 .reset_index()[["key", "model", "mae", "mase"]])
    return overall, winners


# ----------------------------------------------------------------- forecast
def forecast_types(df_type, winners, horizon=2):
    """Best model per type series, chosen by backtest rather than by intuition."""
    w = dict(zip(winners.key, winners.model)) if len(winners) else {}
    out = {}
    pooled, cols = fit_pooled(df_type, ("type",))
    ppred = predict_pooled(pooled, cols, df_type, ("type",), horizon)
    for t, g in df_type.groupby("type"):
        y = g.sort_values("week").n.astype(float).values
        name = w.get(_kstr(t), "croston")
        p = (ppred.get(t, croston(y, horizon)) if name == "pooled_gbm"
             else SIMPLE[name](y, horizon))
        out[t] = dict(model=name, weekly=np.maximum(p, 0.0),
                      total=float(np.maximum(p, 0.0).sum()))
    return out


def site_shares(rental, equipment, as_of, lookback_weeks=52):
    """Each site's share of its type's rentals, from recent history only."""
    a = _d(as_of)
    since = str(a - dt.timedelta(weeks=lookback_weeks))
    r = rental[(rental.check_in_date <= str(a)) &
               (rental.check_in_date >= since) &
               rental.site_id.notna()].merge(
        equipment[["equipment_id", "type"]], on="equipment_id", how="left")
    c = r.groupby(["type", "site_id"]).size().rename("n").reset_index()
    c["share"] = c.n / c.groupby("type").n.transform("sum")
    return c


def available_units(rental, equipment, as_of, horizon_weeks=2):
    """
    Units free in the window: idle now, plus those PROMISED back inside it.

    expected_return_date, not check_out_date. The actual return has not
    happened yet - using it would be forecasting with the answer in hand.
    """
    a = _d(as_of)
    end = a + dt.timedelta(weeks=horizon_weeks)
    r = rental.merge(equipment[["equipment_id", "type"]], on="equipment_id",
                     how="left")
    open_now = r[(r.check_in_date <= str(a)) &
                 (r.check_out_date.isna() | (r.check_out_date > str(a)))]
    busy = set(open_now.equipment_id)
    free = equipment[~equipment.equipment_id.isin(busy)]

    # a machine promised back on day 13 of a 14-day window is not a whole
    # unit of supply - weight it by the share of the window it is free for
    ret = open_now[open_now.expected_return_date <= str(end)].copy()
    window = max(1, (end - a).days)
    ret["frac"] = ((pd.Timestamp(end) - pd.to_datetime(ret.expected_return_date))
                   .dt.days / window).clip(0.0, 1.0)
    out = (free.groupby("type").size().rename("free_now").to_frame()
             .join(ret.groupby("type").frac.sum().rename("returning_weighted"),
                   how="outer").fillna(0.0))
    out["available"] = out.free_now + out.returning_weighted
    return out.reset_index()


def shortfall(rental, equipment, as_of, horizon_weeks=2, winners=None):
    """
    Per site x type: predicted demand, units available, shortfall, and the
    revenue that shortfall turns away.
    """
    a = _d(as_of)
    df_t = weekly_counts(rental, equipment, a, by=("type",))
    if not len(df_t):
        return pd.DataFrame(), {}
    preds = forecast_types(df_t, winners if winners is not None else pd.DataFrame(),
                           horizon_weeks)
    shares = site_shares(rental, equipment, a)
    avail = available_units(rental, equipment, a, horizon_weeks).set_index("type")

    # closed BEFORE the origin only - a rental that ends next week has not
    # ended yet, and its duration is not knowable now
    r = rental[rental.check_out_date.notna() &
               (rental.check_out_date <= str(a))].merge(
        equipment[["equipment_id", "type", "rate_per_day"]],
        on="equipment_id", how="left")
    r["dur"] = (pd.to_datetime(r.check_out_date)
                - pd.to_datetime(r.check_in_date)).dt.days
    dur = r.groupby("type").dur.median()
    rate = equipment.groupby("type").rate_per_day.median()

    rows = []
    for t, p in preds.items():
        av = float(avail.available.get(t, 0.0))
        sh = shares[shares.type == t]
        for s in sh.itertuples(index=False):
            demand = p["total"] * s.share
            supply = av * s.share
            short = max(0.0, demand - supply)
            d, rt = float(dur.get(t, 14)), float(rate.get(t, 0))
            rows.append(dict(site_id=s.site_id, type=t, model=p["model"],
                             predicted_rentals=round(demand, 2),
                             units_available=round(supply, 2),
                             shortfall=round(short, 2),
                             expected_revenue=round(demand * d * rt, 0),
                             revenue_at_risk=round(short * d * rt, 0)))
    out = pd.DataFrame(rows).sort_values("revenue_at_risk", ascending=False)
    summary = {"horizon_weeks": horizon_weeks,
               "total_predicted": round(sum(p["total"] for p in preds.values()), 2),
               "total_expected_revenue": round(float(out.expected_revenue.sum()), 0),
               "total_revenue_at_risk": round(float(out.revenue_at_risk.sum()), 0)}
    return out, summary


# ----------------------------------------------------------------- redeploy
def redeploy(short_df, machines, action_queue, transit_days=2,
             min_shortfall=0.25, top=10):
    """
    An under-used machine plus a predicted shortage of that type elsewhere is
    a transfer with a rupee figure on it.

    Two sources of supply, deliberately both:
      yard  - unrented for a week or more. No negotiation, move it today.
      site  - on rent and barely used. Needs a call, but these are the only
              candidates that exist in peak season, when the yard is empty.

    This is the piece that turns six separate outcomes into one product:
    log -> detect under-use -> forecast where it is needed -> prescribe the
    move. Transit is netted off the recovery; transport cost is out of scope
    and is stated as such rather than quietly assumed to be zero.
    """
    cols = ["equipment_id", "type", "source", "from_site", "to_site",
            "reason", "shortfall_at_destination", "est_revenue_recovered",
            "transit_days", "action"]
    if not len(short_df):
        return pd.DataFrame(columns=cols)
    need = short_df[short_df.shortfall > min_shortfall].copy()
    if not len(need):
        return pd.DataFrame(columns=cols)

    supply = []
    yard = machines[(machines.status == "AVAILABLE") &
                    (machines.days_idle_in_yard >= 7)]
    for m in yard.itertuples(index=False):
        supply.append(dict(equipment_id=m.equipment_id, type=m.type,
                           source="yard", from_site=None,
                           reason=f"unrented {int(m.days_idle_in_yard)} days",
                           rank=float(m.days_idle_in_yard)))

    if len(action_queue):
        idle_on_rent = action_queue[action_queue.reason == "IDLE_ON_RENT"]
        typ = machines.set_index("equipment_id").type
        for r in idle_on_rent.itertuples(index=False):
            supply.append(dict(equipment_id=r.equipment_id,
                               type=typ.get(r.equipment_id),
                               source="site", from_site=r.site_id,
                               reason=r.detail, rank=float(r.cost)))
    if not supply:
        return pd.DataFrame(columns=cols)
    sup = pd.DataFrame(supply)

    rows, used = [], set()
    for n in need.sort_values("revenue_at_risk", ascending=False).itertuples(index=False):
        cand = sup[(sup.type == n.type) & (~sup.equipment_id.isin(used))]
        cand = cand[cand.from_site != n.site_id]          # not already there
        if not len(cand):
            continue
        # prefer the yard: no customer conversation needed
        cand = cand.sort_values(["source", "rank"], ascending=[True, False])
        c = cand.iloc[0]
        per_unit = float(n.revenue_at_risk) / max(1e-6, float(n.shortfall))
        gain = per_unit * min(1.0, float(n.shortfall)) * (1 - transit_days / 14.0)
        rows.append(dict(equipment_id=c.equipment_id, type=n.type,
                         source=c.source, from_site=c.from_site,
                         to_site=n.site_id, reason=c.reason,
                         shortfall_at_destination=round(float(n.shortfall), 2),
                         est_revenue_recovered=round(gain, 0),
                         transit_days=transit_days,
                         action=(f"Move {c.equipment_id} to {n.site_id}"
                                 if c.source == "yard" else
                                 f"Recall {c.equipment_id} from {c.from_site}"
                                 f" and send to {n.site_id}")))
        used.add(c.equipment_id)
        if len(rows) >= top:
            break
    return pd.DataFrame(rows, columns=cols)