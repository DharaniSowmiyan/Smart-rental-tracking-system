"""
Face 5 - anomaly detection. Two layers, both explainable.

Layer 1  hard rules      logical facts, no history needed
Layer 2a per-field bands robust range per machine, fitted on history
Layer 2b joint distance  the same question asked about the fields together

Every flag names the field that drove it, because a fleet manager has to act
on it. 'Outside its own ten-month normal range on idle and fuel' is actionable;
'reconstruction error 0.87' is not.

Fitting discipline:
  - fitted on history only, never on replay
  - robust estimators throughout (median/IQR, minimum covariance determinant),
    because history itself contains misuse and a mean would absorb it
  - planted_label is never read here except by scorecard()
"""
import datetime as dt
import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
from sklearn.covariance import MinCovDet

from models import BandModel

FIELDS = ("engine_hours", "idle_hours", "fuel_used")
SUPPORT_FRACTION = 0.95      # exclude the most extreme 5% when learning normal
THRESHOLD_PCT = 99.9         # cutoff taken from the fitted inliers, not all rows
MIN_ENGINE_FOR_RATIO = 0.5   # below this, fuel per engine hour is meaningless


def _d(x):
    return x if isinstance(x, dt.date) else dt.date.fromisoformat(str(x))


# ------------------------------------------------------------------ layer 1
def hard_rules(enriched, usage, as_of, since=None):
    """
    Caterpillar's own two examples from Outcome 6. Logical, not statistical.
    Neither needs history, so both work from the first day of replay.
    """
    a = str(_d(as_of))
    u = usage[usage.log_date <= a]
    if since is not None:
        u = u[u.log_date >= str(_d(since))]

    live = enriched[enriched["open"]]
    key = live.set_index("rental_id")[["equipment_id", "site_id"]]
    u = u.join(key, on="rental_id", how="inner")

    rows = []
    # ran with nobody logged against it, or with no site assigned
    off = u[(u.engine_hours > 1.0) &
            (u.operator_id.isna() | u.site_id.isna())]
    for eid, g in off.groupby("equipment_id"):
        last = g.log_date.max()
        rows.append(dict(equipment_id=eid, log_date=last, layer="RULE",
                         reason="UNASSIGNED_BUT_RUNNING", days=len(g),
                         detail=f"{len(g)} days with engine hours and no "
                                f"{'operator' if g.operator_id.isna().any() else 'site'} logged",
                         action="Investigate"))

    # out on rent and barely used at all
    for r in live.itertuples(index=False):
        if r.usage_days >= 5 and r.engine_hours < 0.5 * r.usage_days:
            rows.append(dict(equipment_id=r.equipment_id, log_date=a, layer="RULE",
                             reason="ZERO_USE_RENTAL", days=int(r.usage_days),
                             detail=f"{r.engine_hours:.1f} engine hours across "
                                    f"{int(r.usage_days)} days on rent",
                             action="Recall - customer is not using it"))
    return pd.DataFrame(rows, columns=["equipment_id", "log_date", "layer",
                                       "reason", "days", "detail", "action"])


# ------------------------------------------------------------- layer 2 fit
def fit_bands(usage, rental, history_end, min_rows=30):
    """
    One BandModel per machine, fitted on history only.

    Tukey fences (median and IQR) rather than mean and standard deviation:
    the data is skewed and history is contaminated, and one bad week would
    drag a mean-based band wide enough to hide the next one.

    MinCovDet for the joint layer for the same reason - it fits the normal
    region using the most consistent 95% of history, so a handful of misuse
    days do not widen the definition of normal.
    """
    u = usage[usage.log_date <= str(_d(history_end))].merge(
        rental[["rental_id", "equipment_id"]], on="rental_id", how="left")
    out = {}
    for eid, g in u.groupby("equipment_id"):
        X = g[list(FIELDS)].to_numpy(dtype=float)
        if len(X) < min_rows:
            continue
        q1, med, q3 = np.percentile(X, [25, 50, 75], axis=0)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr

        r = g[g.engine_hours > MIN_ENGINE_FOR_RATIO]
        ratio = (r.fuel_used / r.engine_hours).to_numpy(dtype=float)
        if len(ratio) >= min_rows:
            rq1, rmed, rq3 = np.percentile(ratio, [25, 50, 75])
            riqr = rq3 - rq1
            rlo, rhi = rq1 - 1.5 * riqr, rq3 + 1.5 * riqr
        else:
            rlo = rmed = rhi = np.nan

        centre = inv = thr = None
        try:
            m = MinCovDet(support_fraction=SUPPORT_FRACTION,
                          random_state=0).fit(X)
            inv = np.linalg.pinv(m.covariance_)
            centre = m.location_
            d = np.array([mahalanobis(x, centre, inv) for x in X])
            thr = float(np.percentile(d[m.support_], THRESHOLD_PCT))
        except Exception:
            centre = inv = thr = None      # falls back to per-field bands

        out[eid] = BandModel(equipment_id=eid, n_rows=len(X), fields=FIELDS,
                             lo=lo, hi=hi, median=med,
                             ratio_lo=float(rlo), ratio_hi=float(rhi),
                             ratio_median=float(rmed),
                             centre=centre, inv_cov=inv, threshold=thr)
    return out


# ----------------------------------------------------------- layer 2 score
def _sustain(flags, k):
    """True only where a run of at least k consecutive flags occurs."""
    keep = np.zeros(len(flags), dtype=bool)
    run = 0
    for i, v in enumerate(flags):
        run = run + 1 if v else 0
        if run >= k:
            keep[i - run + 1:i + 1] = True
    return keep


def score(usage, rental, models, as_of, since=None, sustain_days=2):
    """
    Score every usage row against its machine's fitted normal.

    Returns one row per usage row with: which single fields breached, the
    joint distance, whether it exceeded that machine's cutoff, and - when
    the joint layer fires - which field drove it.
    """
    a = str(_d(as_of))
    u = usage[usage.log_date <= a]
    if since is not None:
        u = u[u.log_date >= str(_d(since))]
    u = u.merge(rental[["rental_id", "equipment_id"]], on="rental_id",
                how="left").sort_values(["equipment_id", "log_date"])
    if not len(u):
        return pd.DataFrame()

    recs = []
    for eid, g in u.groupby("equipment_id", sort=False):
        m = models.get(eid)
        if m is None:
            continue
        X = g[list(FIELDS)].to_numpy(dtype=float)
        band = (X < m.lo) | (X > m.hi)

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(X[:, 0] > MIN_ENGINE_FOR_RATIO, X[:, 2] / X[:, 0], np.nan)
        ratio_bad = np.zeros(len(X), dtype=bool)
        if not np.isnan(m.ratio_lo):
            ratio_bad = (ratio < m.ratio_lo) | (ratio > m.ratio_hi)
            ratio_bad = np.nan_to_num(ratio_bad).astype(bool)

        if m.has_joint():
            dist = np.array([mahalanobis(x, m.centre, m.inv_cov) for x in X])
            joint = dist > m.threshold
        else:
            dist = np.full(len(X), np.nan)
            joint = np.zeros(len(X), dtype=bool)

        band_any = band.any(axis=1) | ratio_bad
        recs.append(pd.DataFrame({
            "equipment_id": eid,
            "rental_id": g.rental_id.values,
            "log_date": g.log_date.values,
            "engine_hours": X[:, 0], "idle_hours": X[:, 1], "fuel_used": X[:, 2],
            "fuel_per_engine_hour": ratio,
            "band_flag_raw": band_any,
            "joint_dist": dist,
            "joint_threshold": m.threshold if m.has_joint() else np.nan,
            "joint_flag_raw": joint,
            "breached": ["|".join([f for f, b in zip(FIELDS, row) if b]
                                  + (["fuel_per_engine_hour"] if rb else []))
                         for row, rb in zip(band, ratio_bad)],
        }))

    s = pd.concat(recs, ignore_index=True).sort_values(
        ["equipment_id", "log_date"]).reset_index(drop=True)

    for col in ("band", "joint"):
        s[f"{col}_flag"] = (
            s.groupby("equipment_id")[f"{col}_flag_raw"]
             .transform(lambda x: _sustain(x.to_numpy(), sustain_days)))
    s["any_flag"] = s.band_flag | s.joint_flag
    s["driver"] = _attribute(s, models)
    return s


def _attribute(s, models):
    """
    Which field drove the joint flag.

    Recompute the distance three times, dropping one field each time. The
    field whose removal collapses the distance the most is the driver. This
    is what turns a score into a row somebody can act on.
    """
    out = np.full(len(s), "", dtype=object)
    for eid, g in s[s.joint_flag].groupby("equipment_id"):
        m = models.get(eid)
        if m is None or not m.has_joint():
            continue
        X = g[list(FIELDS)].to_numpy(dtype=float)
        for pos, x in zip(g.index, X):
            full = mahalanobis(x, m.centre, m.inv_cov)
            drops = []
            for j in range(len(FIELDS)):
                keep = [k for k in range(len(FIELDS)) if k != j]
                sub = np.linalg.pinv(np.linalg.pinv(m.inv_cov)[np.ix_(keep, keep)])
                d = mahalanobis(x[keep], m.centre[keep], sub)
                drops.append(full - d)
            j = int(np.argmax(drops))
            out[s.index.get_loc(pos)] = FIELDS[j]
    return out


# -------------------------------------------------------------- to the queue
def anomaly_rows(scored, models, top=25):
    """Collapse per-day flags into one row per machine for the action queue."""
    if not len(scored):
        return pd.DataFrame(columns=["equipment_id", "layer", "reason",
                                     "detail", "days", "action"])
    rows = []
    for eid, g in scored[scored.any_flag].groupby("equipment_id"):
        m = models[eid]
        last = g.sort_values("log_date").iloc[-1]
        drv = last.driver or (last.breached.split("|")[0] if last.breached else "")
        bits = []
        for i, f in enumerate(FIELDS):
            v, lo, hi = last[f], m.lo[i], m.hi[i]
            mark = " <-" if f == drv else ""
            bits.append(f"{f} {v:.1f} (normal {max(lo,0):.1f}-{hi:.1f}){mark}")
        rows.append(dict(
            equipment_id=eid,
            layer="JOINT" if last.joint_flag else "BAND",
            reason="COMBINATION_UNSEEN" if last.joint_flag else "OUT_OF_RANGE",
            days=int(g.any_flag.sum()),
            detail=" | ".join(bits),
            driver=drv,
            distance=None if pd.isna(last.joint_dist) else round(float(last.joint_dist), 2),
            threshold=None if pd.isna(last.joint_threshold) else round(float(last.joint_threshold), 2),
            action="Investigate",
        ))
    return pd.DataFrame(rows).sort_values("days", ascending=False).head(top)


# ------------------------------------------------------------------ scoring
def scorecard(scored, labels, exclude=("OFF_BOOK",)):
    """
    Precision and recall against the planted answer key.

    OFF_BOOK is excluded from the statistical layers by default: it changes
    only operator_id, which is not a numeric field, so the bands are
    structurally blind to it. Layer 1's rule owns it and catches it outright.
    Scoring it here would understate the statistical layers for a case they
    were never asked to handle.
    """
    if not len(scored):
        return pd.DataFrame()
    lab = labels[["rental_id", "log_date", "planted_label"]]
    s = scored.merge(lab, on=["rental_id", "log_date"], how="left")
    s = s[~s.planted_label.isin(exclude)]
    truth = s.planted_label.notna()

    rows = []
    for name, flag in (("bands only", s.band_flag),
                       ("joint only", s.joint_flag),
                       ("both layers", s.any_flag)):
        tp = int((flag & truth).sum()); fp = int((flag & ~truth).sum())
        fn = int((~flag & truth).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        rows.append(dict(layer=name, true_positives=tp, false_positives=fp,
                         false_negatives=fn, precision=round(p, 3),
                         recall=round(r, 3),
                         f1=round(2 * p * r / (p + r), 3) if p + r else 0.0))
    by = []
    for t, g in s[truth].groupby("planted_label"):
        by.append(dict(anomaly_type=t, n=len(g),
                       caught_by_bands=int(g.band_flag.sum()),
                       caught_by_joint=int(g.joint_flag.sum()),
                       caught_by_either=int(g.any_flag.sum())))
    return pd.DataFrame(rows), pd.DataFrame(by)