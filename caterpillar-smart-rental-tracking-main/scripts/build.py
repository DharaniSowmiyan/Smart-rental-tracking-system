"""
Faces 4-6 - the one entry function at the top of the stack.

Runs the whole offline pipeline in order and refuses to finish if the
vertical slice is broken. Everything the API needs at runtime is either
in the database or in artifacts/ after this completes.

  python scripts/build.py            normal build
  python scripts/build.py --regen    wipe and regenerate the world first
"""
import sys, json, time, argparse
import datetime as dt
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))
import joblib
import config, db, metrics, generate, detect, forecast


def _ok(msg):
    print(f"  ok   {msg}")


def step_data(regen):
    if regen or not config.DB_PATH.exists():
        print("[1/4] generating world")
        generate.generate(verbose=False)
    else:
        print("[1/4] world exists, skipping generation (--regen to force)")
    f = db.load_frames()
    _ok(f"{len(f['equipment'])} machines, {len(f['rental'])} rentals, "
        f"{len(f['usage'])} usage rows")
    return f


def step_reference(f):
    """Fit the type reference on HISTORY ONLY. Frozen from here on."""
    print("[2/4] fitting type reference on history")
    hist = metrics.enrich(f["rental"], f["equipment"], f["usage"],
                          config.HISTORY_END)
    ref = metrics.type_reference(hist)
    assert set(ref) == set(config.TYPES), f"missing types in reference: {set(ref)}"
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (config.ARTIFACTS / "type_reference.json").write_text(json.dumps(ref, indent=2))
    for t, v in sorted(ref.items()):
        _ok(f"{t:<10} median utilisation {v['median_utilisation']:.3f}  "
            f"fuel/eng-hr {v['median_fuel_per_engine_hour']:.2f}")
    return ref


def step_bands(f):
    """Fit per-machine normal on HISTORY ONLY, then score the replay period."""
    print("[3/4] fitting anomaly bands on history")
    t = time.time()
    models = detect.fit_bands(f["usage"], f["rental"],
                              config.HISTORY_END, config.MIN_ROWS_FOR_CLOUD)
    joint = sum(1 for m in models.values() if m.has_joint())
    _ok(f"{len(models)}/{len(f['equipment'])} machines fitted "
        f"({joint} with the joint layer) in {time.time()-t:.0f}s")
    joblib.dump(models, config.ARTIFACTS / "band_models.joblib")

    scored = detect.score(f["usage"], f["rental"], models, config.SIM_END,
                          since=config.REPLAY_START,
                          sustain_days=config.ANOMALY_SUSTAIN_DAYS)
    card, by_type = detect.scorecard(scored, db.load_labels()["usage"])
    card.to_json(config.ARTIFACTS / "anomaly_scorecard.json", orient="records")
    by_type.to_json(config.ARTIFACTS / "anomaly_by_type.json", orient="records")
    for r in card.itertuples(index=False):
        _ok(f"{r.layer:<12} precision {r.precision:.2f}  recall {r.recall:.2f}"
            f"  f1 {r.f1:.2f}")
    comp = by_type[by_type.anomaly_type == "COMPOUND"]
    if len(comp):
        c = comp.iloc[0]
        _ok(f"compound cases: bands {c.caught_by_bands}/{c.n}, "
            f"joint {c.caught_by_joint}/{c.n}  <- the argument for the joint layer")
        assert c.caught_by_joint > c.caught_by_bands, \
            "joint layer adds nothing over single-field bands - cut it"
    return models


def step_forecast(f):
    """
    Backtest both grains inside history, keep the winners, prove the models
    clear the naive baseline. MASE below 1 means better than naive.
    """
    print("[4/4] backtesting forecasts on history")
    t = time.time()
    d_type = forecast.weekly_counts(f["rental"], f["equipment"],
                                    config.HISTORY_END, by=("type",))
    d_site = forecast.weekly_counts(f["rental"], f["equipment"],
                                    config.HISTORY_END, by=("site_id", "type"))
    o_type, w_type = forecast.backtest(d_type, ("type",),
                                       config.FORECAST_HORIZON_WEEKS)
    o_site, w_site = forecast.backtest(d_site, ("site_id", "type"),
                                       config.FORECAST_HORIZON_WEEKS)
    _ok(f"backtested both grains in {time.time()-t:.0f}s")

    for name, o in (("type level (hierarchical)", o_type),
                    ("site x type (direct)", o_site)):
        _ok(name)
        for r in o.itertuples(index=False):
            _ok(f"    {r.model:<15} mae {r.mae:.3f}  mase {r.mase:.3f}")

    best_t = o_type.sort_values("mase").iloc[0]
    best_s = o_site.sort_values("mase").iloc[0]
    assert best_t.mase < 1.0, \
        f"nothing beats the naive baseline at type level (mase {best_t.mase:.2f})"
    _ok(f"hierarchical mase {best_t.mase:.3f} vs direct {best_s.mase:.3f} "
        f"-> {'hierarchical' if best_t.mase < best_s.mase else 'direct'} wins")

    w_type.to_json(config.ARTIFACTS / "forecast_winners.json", orient="records")
    pd.concat([o_type.assign(grain="type"),
               o_site.assign(grain="site_x_type")]).to_json(
        config.ARTIFACTS / "forecast_comparison.json", orient="records")
    for r in w_type.itertuples(index=False):
        _ok(f"{r.key:<12} best model {r.model} (mase {r.mase:.3f})")
    return w_type


def gate(f, ref):
    """
    The vertical slice gate. One machine, full lifecycle, driven by the sim
    clock. Nothing downstream may be built until this passes.
    """
    print("\n--- vertical slice gate ---")
    eq, rn, ug = f["equipment"], f["rental"], f["usage"]

    closed = rn[rn.check_out_date.notna()].copy()
    closed["dur"] = (pd.to_datetime(closed.check_out_date)
                     - pd.to_datetime(closed.check_in_date)).dt.days
    # must return on time or late, else 'due soon' never fires while it is out
    pick = closed[(closed.check_in_date >= str(config.REPLAY_START))
                  & (closed.dur >= 8)
                  & (closed.check_out_date >= closed.expected_return_date)]
    assert len(pick), "no on-time-or-late rental inside replay - cannot demo"
    r = pick.iloc[0]
    eid, ci, ex, co = (r.equipment_id, dt.date.fromisoformat(r.check_in_date),
                       dt.date.fromisoformat(r.expected_return_date),
                       dt.date.fromisoformat(r.check_out_date))
    print(f"  machine {eid}: out {ci}  promised {ex}  back {co}")

    def stat(d):
        s = metrics.snapshot(eq, rn, ug, d, ref, config.SIM_START)
        m = s["machines"].set_index("equipment_id").loc[eid]
        q = s["action_queue"]
        return s, m, q[q.equipment_id == eid]

    # 1. before it goes out
    _, m, _ = stat(ci - dt.timedelta(days=1))
    assert m.status == "AVAILABLE", f"expected AVAILABLE, got {m.status}"
    _ok(f"{ci - dt.timedelta(days=1)}  AVAILABLE")

    # 2. on rent, usage accruing
    mid = ci + dt.timedelta(days=3)
    s, m, _ = stat(mid)
    assert m.status in ("OPEN", "DUE_SOON", "OVERDUE"), m.status
    used = s["enriched"].set_index("rental_id").loc[r.rental_id, "usage_days"]
    assert used == 4, f"expected 4 usage days, got {used}"
    _ok(f"{mid}  {m.status}, 4 days of usage accrued")

    # 3. due soon fires and reaches the queue
    soon = ex - dt.timedelta(days=2)
    if soon > ci:
        _, m, row = stat(soon)
        assert m.status in ("DUE_SOON", "OVERDUE"), m.status
        assert len(row), "due-soon machine missing from action queue"
        _ok(f"{soon}  {m.status}, in action queue: {row.iloc[0].reason}")

    # 4. returned
    _, m, _ = stat(co)
    assert m.status == "AVAILABLE", f"expected AVAILABLE after return, got {m.status}"
    _ok(f"{co}  returned, back to AVAILABLE")

    # 5. shows up in the utilisation ranking
    s, _, _ = stat(co + dt.timedelta(days=1))
    bm = s["by_machine"]
    assert eid in set(bm.equipment_id), "machine missing from utilisation ranking"
    u = float(bm[bm.equipment_id == eid].iloc[0].utilisation)
    _ok(f"appears in utilisation ranking at {u:.1%}")

    # 6. no future leaks anywhere in replay
    for d in pd.date_range(config.REPLAY_START, config.SIM_END, freq="10D"):
        s = metrics.snapshot(eq, rn, ug, d.date(), ref, config.SIM_START)
        assert s["enriched"][s["enriched"].check_in_date > str(d.date())] \
                .usage_days.sum() == 0
    _ok("no future usage leaked at any replay date")
    return eid


def build(regen=False):
    f = step_data(regen)
    ref = step_reference(f)
    step_bands(f)
    step_forecast(f)
    eid = gate(f, ref)
    print(f"\nBUILD OK - gate passed on {eid}")
    return f, ref


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--regen", action="store_true")
    build(p.parse_args().regen)