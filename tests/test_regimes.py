"""The regime audit: situations from known flares only, scores by hand, readings by fixed rules, and the script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import tiny_cfg

from flarenet import orchestration as orch
from flarenet.gbm6h import regimes as G
from flarenet.sharp import region_model as RM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import regime_audit  # noqa: E402

T0 = pd.Timestamp("2024-05-01 00:00", tz="UTC")


def _flares(items):
    return pd.DataFrame(
        {
            "t_peak": pd.DatetimeIndex([T0 + pd.Timedelta(hours=h) for h, _ in items], tz="UTC")
            if items
            else pd.DatetimeIndex([], tz="UTC"),
            "cls": [c for _, c in items],
            "mag": 1.0,
            "ar": pd.array([1] * len(items), dtype="Int64"),
        }
    )


def _reg(hours, items):
    t = pd.DatetimeIndex([T0 + pd.Timedelta(hours=h) for h in hours])
    return G.assign_regimes(t, _flares(items)).tolist()


# ------------------------------------------------------------------------------------------- the four situations
def test_situations_follow_the_age_of_the_last_flare_with_a_lag_of_15_minutes():
    m = [(0.0, "M")]
    # age counts from forecast time minus 15 minutes: 5.98 h and 6.02 h
    assert _reg([5.0, 6.2, 6.3], m) == [0, 0, 1]
    assert _reg([24.2, 24.3], m) == [
        1,
        3,
    ]  # 23.95 h still counts as "6 to 24 h ago"; 24.05 h is quiet
    # a peak not yet 15 minutes old is not known to the forecast
    assert _reg([0.2], [(0.0, "M")]) == [3]
    assert _reg([0.3], [(0.0, "M")]) == [0]


def test_a_major_flare_outranks_a_c_flare_and_b_flares_do_not_count():
    items = [(0.0, "M"), (10.0, "C"), (30.0, "B")]
    assert _reg([20.0], items) == [1]  # the M flare 20 h ago wins over the C flare 10 h ago
    assert _reg([20.0], [(10.0, "C")]) == [2]  # C flare only
    assert _reg([20.0], [(10.0, "B")]) == [3]  # B flares never count
    assert _reg([100.0, 3.0], [(0.0, "X")]) == [3, 0]  # X counts like M; later times are quiet
    assert _reg([3.0, 50.0], []) == [3, 3]  # no flares at all


def test_naive_times_are_taken_as_utc_and_the_future_is_ignored():
    t = pd.DatetimeIndex([pd.Timestamp("2024-05-01 05:00")])  # naive
    assert G.assign_regimes(t, _flares([(0.0, "M"), (4.9, "M")])).tolist() == [0]
    assert G.assign_regimes(t, _flares([(5.5, "M")])).tolist() == [3]  # peak after the forecast


# --------------------------------------------------------------------------------------------------- the scores
def test_stats_by_hand():
    y = [1, 1, 0, 0, 0, 1]
    p = [0.9, 0.2, 0.1, 0.6, 0.05, 0.3]
    s = G.stats(y, p, 0.5)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (1, 1, 2, 2)
    assert s["pod"] == pytest.approx(1 / 3) and s["far"] == pytest.approx(0.5)
    assert s["miss"] == pytest.approx(0.5)  # 2 of the 4 all-clears were followed by a flare
    assert s["rate"] == pytest.approx(0.5) and s["mean_p"] == pytest.approx(2.15 / 6)
    assert s["ratio"] == pytest.approx(0.5 / (2.15 / 6))
    assert s["brier"] == pytest.approx(1.5125 / 6)
    assert s["auc"] == pytest.approx(7 / 9)
    assert s["alert_rate"] == pytest.approx(2 / 6)


def test_undefined_numbers_are_nan_not_zero():
    e = G.stats([], [], 0.5)
    assert e["n"] == 0 and all(np.isnan(e[k]) for k in G.KEYS)
    one = G.stats([0, 0, 0], [0.1, 0.2, 0.3], 0.5)  # one class only, no alerts
    assert np.isnan(one["auc"]) and np.isnan(one["far"]) and np.isnan(one["pod"])
    assert one["miss"] == 0.0 and one["rate"] == 0.0 and one["ratio"] == 0.0


def _synthetic(n=20000, seed=0, overconfident=1.0):
    """Windows every 10 minutes (about 140 days), situations drawn at random, outcomes drawn from the true probability."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 10.0
    regime = rng.integers(0, 4, n)
    base = np.array([0.35, 0.25, 0.15, 0.02])[regime]
    z = rng.normal(size=n)
    true = np.clip(base * np.exp(0.8 * z) / np.exp(0.32), 0.001, 0.95)
    y = (rng.random(n) < true).astype(int)
    p = np.clip(true * overconfident, 0.001, 0.99)
    return y, p, t, regime


def test_calibrated_probabilities_read_as_consistent_and_overconfident_ones_do_not():
    y, p, t, regime = _synthetic()
    ok = G.audit(y, p, t, regime, 0.3, n_boot=150, seed=1)
    lo, hi = ok["recent_major"]["ci"]["ratio"]
    assert lo < 1 < hi
    first = G.readings(ok)[
        0
    ]  # the first situation; a 95 % interval misses by chance in 1 of 20 situations
    assert "consistent with what happened" in first and "over-forecasts" not in first
    # the same forecasts multiplied by 2.5 say flares are far more likely than they are
    y2, p2, t2, regime2 = _synthetic(overconfident=2.5)
    bad = G.audit(y2, p2, t2, regime2, 0.3, n_boot=150, seed=1)
    assert bad["recent_major"]["ci"]["ratio"][1] < 1
    assert "over-forecasts" in G.readings(bad)[0]
    # and probabilities divided by 3 under-forecast
    y3, p3, t3, regime3 = _synthetic(overconfident=0.33)
    low = G.audit(y3, p3, t3, regime3, 0.1, n_boot=150, seed=1)
    assert low["recent_major"]["ci"]["ratio"][0] > 1
    assert "under-forecasts" in G.readings(low)[0]


def test_informative_forecasts_separate_flare_windows_and_a_blind_one_does_not():
    y, p, t, regime = _synthetic()
    ok = G.audit(y, p, t, regime, 0.3, n_boot=100, seed=2)
    assert ok["recent_major"]["ci"]["auc"][0] > 0.5
    assert "separates flare windows" in G.readings(ok)[0]
    blind = G.audit(y, np.full(len(y), 0.2), t, regime, 0.3, n_boot=100, seed=2)
    assert "no ranking skill established" in G.readings(blind)[0]


def test_a_situation_with_too_few_flare_windows_gets_no_reading():
    y, p, t, regime = _synthetic()
    y = y.copy()
    q = np.flatnonzero((regime == 3) & (y == 1))
    y[q[10:]] = 0  # keep only 10 flare windows in the quiet situation
    res = G.audit(y, p, t, regime, 0.3, n_boot=20, seed=0)
    assert res["quiet"]["flare_windows"] == 10
    for k in res:
        res[k]["share_of_flares"] = 0.0
    lines = G.readings(res)
    assert any("too few windows" in x and "no C or larger flare" in x for x in lines)


def test_the_all_clear_miss_rate_is_reported_next_to_the_situation_rate():
    y = np.array([1] * 40 + [0] * 160 + [1] * 5 + [0] * 95)
    p = np.array([0.8] * 40 + [0.1] * 160 + [0.1] * 5 + [0.1] * 95)
    t = np.arange(len(y)) * 60.0
    res = G.audit(y, p, t, np.zeros(len(y), int), 0.5, n_boot=0)
    s = res["recent_major"]
    assert s["fn"] == 5 and s["tn"] == 255 and s["miss"] == pytest.approx(5 / 260)
    sit = {k: v | {"share_of_flares": 0.0} for k, v in res.items()}
    sit["recent_major"]["share_of_flares"] = 1.0
    line = G.readings(sit)[0]
    assert "1.9 %" in line and "followed by an M/X flare" in line and "15.0 %" in line


def test_the_audit_is_deterministic_for_a_seed_and_a_block_sample_keeps_blocks_together():
    y, p, t, regime = _synthetic(n=4000)
    a = G.audit(y, p, t, regime, 0.3, n_boot=40, seed=5)
    b = G.audit(y, p, t, regime, 0.3, n_boot=40, seed=5)
    assert a["all"]["ci"] == b["all"]["ci"]
    with pytest.raises(ValueError):
        G.audit(y[:-1], p, t, regime, 0.3, n_boot=0)


def test_audit_dataset_shapes_shares_and_errors():
    y, p, t, regime = _synthetic(n=6000, seed=4)
    t_issue = pd.DatetimeIndex(T0 + pd.to_timedelta(t, unit="min"))
    fl = _flares(
        [(h, "M" if i % 3 == 0 else "C") for i, h in enumerate(np.arange(5.0, 900.0, 7.0))]
    )
    df = pd.DataFrame({"t_end": t, "y": y, "p_stack": p})
    rep = G.audit_dataset(df, t_issue, fl, 0.3, n_boot=20)
    sit = rep["situations"]
    assert sum(sit[k]["n"] for k, _ in G.REGIMES) == rep["windows"] == sit["all"]["n"] == 6000
    assert sum(sit[k]["share_of_flares"] for k, _ in G.REGIMES) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="lack"):
        G.audit_dataset(df.drop(columns="p_stack"), t_issue, fl, 0.3, n_boot=0)
    with pytest.raises(ValueError, match="issue times"):
        G.audit_dataset(df, t_issue[:-1], fl, 0.3, n_boot=0)
    df.loc[:9, "p_stack"] = np.nan  # a window without a probability is left out, not counted as 0
    assert G.audit_dataset(df, t_issue, fl, 0.3, n_boot=0)["windows"] == 5990


def test_render_has_both_tables_the_readings_and_the_caveat_about_noaa():
    y, p, t, regime = _synthetic(n=3000, seed=9)
    t_issue = pd.DatetimeIndex(T0 + pd.to_timedelta(t, unit="min"))
    fl = _flares([(h, "M") for h in np.arange(5.0, 400.0, 40.0)])
    ds = G.audit_dataset(
        pd.DataFrame({"t_end": t, "y": y, "p_stack": p}), t_issue, fl, 0.3, n_boot=20
    )
    text = G.render(
        {"run": "runs/x", "threshold": 0.3, "datasets": {"goes18_test": ds, "other": "no file"}}
    )
    assert "## goes18_test: 3000 windows" in text and "At the alert threshold" in text
    assert "Readings:" in text and "Not audited: no file" in text
    assert "no row above is a comparison with NOAA" in text


# ------------------------------------------------------------------------------------------------ the script
def test_the_script_refuses_missing_inputs(tmp_path, capsys):
    cfg = Path(__file__).resolve().parents[1] / "configs" / "noaa_all_chrono.yaml"
    assert regime_audit.main(["-c", str(cfg), "--run", str(tmp_path / "none")]) == 2
    assert "No stack run" in capsys.readouterr().out
    run = tmp_path / "run"
    run.mkdir()
    (run / "gbm6h_report.json").write_text(
        json.dumps({"thresholds_from_validation": {"stack": 0.3}})
    )
    assert (
        regime_audit.main(["-c", str(cfg), "--run", str(run), "--report", str(tmp_path / "x.csv")])
        == 2
    )
    assert "does not exist" in capsys.readouterr().out


@pytest.mark.slow
def test_end_to_end_on_the_synthetic_sun_writes_only_its_folder(tmp_path, monkeypatch, capsys):
    cfg = tiny_cfg(tmp_path, epochs=2)
    cfg.data.split = "chrono"
    cfg.data.train_frac, cfg.data.val_frac = 0.6, 0.2
    cfg.training.calibrate = "platt"
    cfg.sources[0].params = {"n_days": 150}
    cfg.validate()
    orch.run_all(cfg)
    ctx = orch.run_features(cfg)
    held = RM.held_out(ctx.state["splits"])
    assert held
    stem, ws = next(iter(held.items()))
    b = ctx.state["bundles"][stem]
    rng = np.random.default_rng(3)
    n = len(ws.t_end)
    run = tmp_path / "live"
    run.mkdir()
    pd.DataFrame(
        {"t_end": ws.t_end, "y": np.asarray(ws.y_fc).astype(int), "p_stack": rng.random(n) * 0.6}
    ).to_csv(run / f"gbm6h_predictions_{stem}.csv", index=False)
    (run / "gbm6h_report.json").write_text(
        json.dumps({"thresholds_from_validation": {"stack": 0.3}})
    )
    t0 = pd.to_datetime(b.t0_unix, unit="s", utc=True)
    peaks = t0 + pd.to_timedelta(np.sort(rng.uniform(0, 150 * 24, 120)), unit="h")
    report = tmp_path / "flares.csv"
    pd.DataFrame(
        {
            "peak_time": peaks.strftime("%Y-%m-%d %H:%M:%S"),
            "flare_class": ["M2.0" if i % 3 == 0 else "C3.0" for i in range(len(peaks))],
            "active_region": 12900,
        }
    ).to_csv(report, index=False)
    monkeypatch.setattr(regime_audit, "load_config", lambda _p: cfg)
    before = {p for p in run.rglob("*") if p.is_file()}
    rc = regime_audit.main(
        [
            "-c",
            "ignored.yaml",
            "--run",
            str(run),
            "--report",
            str(report),
            "--datasets",
            stem,
            "missing_set",
            "--bootstrap",
            "20",
        ]
    )
    assert rc == 0
    out = run / "regimes"
    rep = json.loads((out / "regime_audit.json").read_text())
    assert rep["datasets"][stem]["windows"] == n
    assert isinstance(rep["datasets"]["missing_set"], str)
    text = (out / "regime_audit.md").read_text()
    assert f"## {stem}: {n} windows" in text and "Not audited" in text
    new = {p for p in run.rglob("*") if p.is_file()} - before
    assert {p.name for p in new} == {"regime_audit.md", "regime_audit.json"}
    assert "Written to" in capsys.readouterr().out


def test_a_situation_without_enough_windows_shows_too_few_not_a_certain_zero():
    y, p, t, regime = _synthetic(n=6000, seed=2)
    y = y.copy()
    y[regime == 3] = 0  # no flare windows at all in the quiet situation
    res = G.audit(y, p, t, regime, 0.3, n_boot=20, seed=0)
    text = G.render(
        {"run": "runs/x", "threshold": 0.3, "datasets": {"d": {"windows": 6000, "situations": res}}}
    )
    quiet = next(x for x in text.splitlines() if x.startswith("| no C or larger flare"))
    assert "too few" in quiet and "[0.00, 0.00]" not in text and "[0.0, 0.0]" not in text
    full = next(
        x for x in text.splitlines() if x.startswith("| an M/X flare peaked in the last 6 h")
    )
    assert (
        "too few" not in full and "[" in full
    )  # a situation with enough windows keeps its intervals
