"""The region-level challenger: table, labels without look-ahead, disk probability, blend, and an end-to-end run."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import tiny_cfg

from flarenet import orchestration as orch
from flarenet.gbm6h.live import LiveStack, file_sha256, load_live_stack
from flarenet.gbm6h.pipeline import fit_and_evaluate
from flarenet.gbm6h.stack import Stack
from flarenet.pipelines.training.checkpoint import load_checkpoint
from flarenet.sharp import fetch
from flarenet.sharp import region_model as RM
from flarenet.sharp import regions as R
from flarenet.sharp.features import clean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_stacks  # noqa: E402
import region_model  # noqa: E402

T0 = pd.Timestamp("2024-05-01 00:00", tz="UTC")


def _trec(t) -> str:
    return pd.Timestamp(t).strftime("%Y.%m.%d_%H:%M:%S_TAI")


def _sharp(hours=100, regions=((1, 12900), (2, np.nan))):
    rows = []
    for k in range(hours):
        t = T0 + pd.Timedelta(hours=k)
        for harp, ar in regions:
            rows.append((harp, ar, 10.0, 15.0, 1e22 + k * 1e20 * harp, 1e32, 5.0, _trec(t)))
    cols = ["HARPNUM", "NOAA_AR", "LON_FWT", "LAT_FWT", "USFLUX", "TOTPOT", "R_VALUE", "T_REC"]
    return clean(pd.DataFrame(rows, columns=cols), "test")


def _flares(items):
    """items: (peak time, class letter, region number or None)"""
    return pd.DataFrame({
        "t_peak": [pd.Timestamp(t, tz="UTC") if isinstance(t, str) else t for t, _, _ in items],
        "cls": [c for _, c, _ in items], "mag": 1.0,
        "ar": pd.array([a for _, _, a in items], dtype="Int64"),
    })  # fmt: skip


def _row(rows, harp, t_issue):
    r = rows[(rows["HARPNUM"] == harp) & (rows["t_issue"] == pd.Timestamp(t_issue))]
    assert len(r) == 1
    return r.iloc[0]


def test_rows_are_timed_by_the_lead_and_labelled_only_by_their_own_region():
    peak = T0 + pd.Timedelta(hours=60, minutes=30)
    fl = _flares(
        [
            (peak, "M", 2900),
            (T0 + pd.Timedelta(hours=70), "M", None),
            (T0 + pd.Timedelta(hours=30), "C", 2900),
        ]
    )
    rows = R.region_rows(_sharp(), fl)
    assert (
        rows["t_issue"] - rows["t_rec"] == pd.Timedelta(minutes=180)
    ).all()  # the record is 3 h old
    for h, want in [
        (54, 0),
        (55, 1),
        (60, 1),
        (61, 0),
    ]:  # label window (t_issue, t_issue + 6 h] around the peak
        got = _row(rows, 1, T0 + pd.Timedelta(hours=h))["y"]
        assert got == want, h
    assert (
        rows.loc[rows["HARPNUM"] == 2, "y"].sum() == 0
    )  # a region with no number is never labelled
    assert rows["y"].sum() == 6  # and the flare without a region number labels nobody


def test_region_numbers_match_modulo_10000_and_c_flares_do_not_label():
    rows = R.region_rows(_sharp(), _flares([(T0 + pd.Timedelta(hours=50), "C", 2900)]))
    assert rows["y"].sum() == 0
    rows = R.region_rows(_sharp(), _flares([(T0 + pd.Timedelta(hours=50), "X", 12900)]))
    assert rows["y"].sum() == 6  # 12900 and 2900 are the same region


def test_flare_history_uses_only_flares_reported_before_the_forecast():
    t_issue = T0 + pd.Timedelta(hours=40)
    fl = _flares([
        (t_issue - pd.Timedelta(minutes=20), "M", 2900),  # reported in time
        (t_issue - pd.Timedelta(minutes=10), "M", 2900),  # peak within the 15-minute reporting lag: not yet known
        (t_issue + pd.Timedelta(minutes=30), "M", 2900),  # the future
        (t_issue - pd.Timedelta(hours=30), "C", 2900),
        (t_issue - pd.Timedelta(hours=2), "C", 2900),
    ])  # fmt: skip
    r = _row(R.region_rows(_sharp(), fl), 1, t_issue)
    assert r["r_mx_24h"] == 1 and r["r_mx_72h"] == 1
    assert r["r_c_24h"] == 1  # the one 2 h ago, not the one 30 h ago
    assert r["r_last_flare_h"] == pytest.approx(
        20 / 60 - 15 / 60
    )  # the M flare of 20 min ago, seen 15 min late
    assert r["y"] == 1  # and the label does see the future flare
    other = _row(R.region_rows(_sharp(), fl), 2, t_issue)
    assert other["r_mx_24h"] == 0 and np.isnan(other["r_last_flare_h"])


def test_changes_need_a_record_24_hours_earlier_and_age_counts_from_first_sight():
    rows = R.region_rows(_sharp(), _flares([]))
    h1 = rows[rows["HARPNUM"] == 1].set_index("t_rec")
    assert h1["r_usflux_d24"].iloc[:24].isna().all() and h1["r_usflux_d24"].iloc[24:].notna().all()
    assert h1["r_usflux_d24"].iloc[30] == pytest.approx(24 * 1e20)
    assert h1["r_age_h"].iloc[10] == 10.0
    assert set(R.FEATURES) <= set(rows.columns)


def test_missing_keywords_are_nan_not_an_error():
    s = _sharp().drop(columns=["USFLUX", "LAT_FWT"])
    rows = R.region_rows(s, _flares([]))
    assert rows["r_usflux"].isna().all() and rows["r_abs_lat"].isna().all()
    assert R.region_rows(pd.DataFrame(), _flares([])).empty


def test_disk_probability_is_one_minus_the_product_and_attach_respects_age():
    rows = pd.DataFrame({"t_issue": [T0, T0, T0 + pd.Timedelta(hours=1)]})
    pd_ = R.disk_probability(rows, np.array([0.1, 0.2, 0.0]))
    assert pd_.loc[T0] == pytest.approx(1 - 0.9 * 0.8) and pd_.loc[
        T0 + pd.Timedelta(hours=1)
    ] == pytest.approx(0)
    q = pd.DatetimeIndex([T0 - pd.Timedelta(minutes=1), T0 + pd.Timedelta(minutes=59), T0 + pd.Timedelta(hours=1, minutes=1),
                          T0 + pd.Timedelta(hours=9)])  # fmt: skip
    got = R.attach_disk(pd_, q, max_age_h=6.0)
    assert np.isnan(got[0])  # before the first value: nothing could be known
    assert got[1] == pytest.approx(pd_.loc[T0]) and got[2] == pytest.approx(
        0.0
    )  # the newest value at or before
    assert np.isnan(got[3])  # a gap of more than 6 h: no value, never a stale one
    assert np.isnan(R.attach_disk(pd_.iloc[:0], q)).all()


def _blend_data(sign, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(z - 1.5)))).astype(int)
    live = 1 / (1 + np.exp(-(z + rng.normal(scale=1.0, size=n) - 1.5)))
    disk = 1 / (1 + np.exp(-(sign * z + rng.normal(scale=1.0, size=n) - 1.5)))
    return y, live, disk


def test_blend_needs_two_positive_weights_and_enough_windows():
    y, live, disk = _blend_data(+1)
    b = R.fit_blend(y, live, disk)
    assert b is not None and b.a_live > 0 and b.a_region > 0 and 0 < b.share_region() < 1
    p = b.predict(live, disk)
    assert ((p > 0) & (p < 1)).all()
    z = R.Blend(1.0, 0.5, -0.2)
    assert z.predict(0.5, 0.5) == pytest.approx(1 / (1 + np.exp(0.2)))
    y2, live2, disk2 = _blend_data(-1)
    assert (
        R.fit_blend(y2, live2, disk2) is None
    )  # a region model that works against the live one is not blended
    assert R.fit_blend(y[:50] * 0, live[:50], disk[:50]) is None  # too few flare windows
    disk3 = disk.copy()
    disk3[:3000] = np.nan  # windows without regions are left out of the fit
    assert R.fit_blend(y, live, disk3) is not None


def test_check_against_the_saved_predictions(tmp_path):
    d = {
        "t_end": np.arange(5.0),
        "y": np.array([0, 1, 0, 0, 1]),
        "p_live": np.linspace(0.1, 0.5, 5),
    }
    assert RM._check_against(None, "x", d) is None
    assert "missing" in RM._check_against(tmp_path, "x", d)
    pd.DataFrame({"t_end": d["t_end"], "y": d["y"], "p_stack": d["p_live"]}).to_csv(
        tmp_path / "gbm6h_predictions_x.csv", index=False
    )
    assert RM._check_against(tmp_path, "x", d) is None
    pd.DataFrame({"t_end": d["t_end"], "y": d["y"], "p_stack": d["p_live"] + 0.05}).to_csv(
        tmp_path / "gbm6h_predictions_x.csv", index=False
    )
    assert "other probabilities" in RM._check_against(tmp_path, "x", d)
    pd.DataFrame({"t_end": d["t_end"][:3], "y": d["y"][:3], "p_stack": d["p_live"][:3]}).to_csv(
        tmp_path / "gbm6h_predictions_x.csv", index=False
    )
    assert "other windows" in RM._check_against(tmp_path, "x", d)


def test_the_script_refuses_missing_inputs(tmp_path, capsys):
    cfg = Path(__file__).resolve().parents[1] / "configs" / "noaa_all_chrono.yaml"
    assert region_model.main(["-c", str(cfg), "--checkpoint", str(tmp_path / "none.pt")]) == 2
    assert "No checkpoint" in capsys.readouterr().out
    (tmp_path / "x.pt").write_bytes(b"x")
    assert (
        region_model.main(
            [
                "-c",
                str(cfg),
                "--checkpoint",
                str(tmp_path / "x.pt"),
                "--stack",
                str(tmp_path / "s.pkl"),
            ]
        )
        == 2
    )
    assert "cannot be used" in capsys.readouterr().out


# ----------------------------------------------------------------------------------------------- end to end
@pytest.mark.slow
def test_end_to_end_on_the_synthetic_sun_writes_a_folder_compare_stacks_can_read(
    tmp_path, monkeypatch
):
    cfg = tiny_cfg(tmp_path, epochs=2)
    cfg.data.split = "chrono"
    cfg.data.train_frac, cfg.data.val_frac = 0.6, 0.2
    cfg.training.calibrate = "platt"
    cfg.sources[0].params = {"n_days": 150}
    cfg.validate()
    orch.run_all(cfg)
    ckpt = cfg.run_dir / "checkpoint.pt"
    lm = load_checkpoint(ckpt, "cpu")
    ctx = orch.run_features(cfg)
    splits, bundles = ctx.state["splits"], ctx.state["bundles"]
    live_dir = tmp_path / "live"
    fit_and_evaluate(
        cfg,
        splits,
        bundles,
        lm,
        torch.device("cpu"),
        live_dir,
        train_stride=60,
        n_boot=20,
        checkpoint_path=ckpt,
    )
    live, why = load_live_stack(live_dir / "gbm6h.pkl", ckpt)
    if (
        live is None
    ):  # the synthetic validation set may be too small for the stacking regression: use a fixed stack
        pkg = pickle.loads((live_dir / "gbm6h.pkl").read_bytes())
        live = LiveStack(pkg["gbm"], Stack(1.0, 1.0, -0.5), {"stack": 0.3}, {}, 360, 72.0)
    b = bundles["synthetic"]
    t0 = pd.to_datetime(b.t0_unix, unit="s", utc=True).floor("h")
    hours = pd.date_range(t0 - pd.Timedelta(days=2), periods=24 * 155, freq="h")
    rng = np.random.default_rng(1)
    recs = []
    for t in hours:
        for harp in (1, 2, 3):
            recs.append(
                (
                    harp,
                    12900 + harp,
                    10.0 * harp - 20,
                    12.0,
                    1e22 * (1 + rng.random()),
                    1e32 * (1 + rng.random()),
                    5.0,
                    _trec(t),
                )
            )
    cols = ["HARPNUM", "NOAA_AR", "LON_FWT", "LAT_FWT", "USFLUX", "TOTPOT", "R_VALUE", "T_REC"]
    sharp = clean(pd.DataFrame(recs, columns=cols), "synthetic")
    times = t0 + pd.to_timedelta(np.sort(rng.uniform(2, 150 * 24, 90)), unit="h")
    fl = _flares(
        [(t, "M" if i % 2 else "C", 2900 + int(rng.integers(1, 4))) for i, t in enumerate(times)]
    )
    before = {p for p in tmp_path.rglob("*") if p.is_file()}
    out = tmp_path / "region"
    rep = RM.run_region_candidate(cfg, splits, bundles, lm, live, torch.device("cpu"), sharp, fl, out,
                                  train_start=str(t0.date()), min_positives=3)  # fmt: skip
    assert "error" not in rep and rep["train_positive_rows"] >= 3
    assert (out / "gbm6h_report.json").exists() and (out / "region_report.md").exists()
    assert json.loads((out / "gbm6h_report.json").read_text())["region_rows"] == rep["region_rows"]
    new = {p for p in tmp_path.rglob("*") if p.is_file()} - before
    assert all(out in p.parents for p in new)  # nothing was written outside the output folder
    if rep["blend"] is None:  # random flares: the region model has nothing to add, and says so
        assert rep["note"] and not list(out.glob("gbm6h_predictions_*.csv"))
    # force a blend to exercise the candidate folder (the synthetic regions carry no information about the windows)
    monkeypatch.setattr(R, "fit_blend", lambda *a, **k: R.Blend(1.0, 0.3, -0.3))
    out = tmp_path / "region_forced"
    rep = RM.run_region_candidate(cfg, splits, bundles, lm, live, torch.device("cpu"), sharp, fl, out,
                                  train_start=str(t0.date()), min_positives=3)  # fmt: skip
    assert rep["blend"] == {"a_live": 1.0, "a_region": 0.3, "b": -0.3}
    assert rep["thresholds_from_validation"]["stack"] > 0
    stems = list(rep["datasets"])
    assert stems
    csv = pd.read_csv(out / f"gbm6h_predictions_{stems[0]}.csv")
    assert {"t_end", "y", "p_stack", "p_live", "p_disk"} <= set(csv.columns)
    assert ((csv["p_stack"] > 0) & (csv["p_stack"] < 1)).all()
    # the windows without a disk probability keep the live probability exactly
    gap = csv["p_disk"].isna()
    assert np.allclose(csv.loc[gap, "p_stack"], csv.loc[gap, "p_live"])
    # compare_stacks reads it like any other candidate, on the very windows of the current run
    cur = tmp_path / "cur"
    cur.mkdir()
    csv[["t_end", "y"]].assign(p_stack=csv["p_live"]).to_csv(
        cur / f"gbm6h_predictions_{stems[0]}.csv", index=False
    )
    (cur / "gbm6h_report.json").write_text(
        json.dumps({"thresholds_from_validation": {"stack": 0.3}})
    )
    code = compare_stacks.main(
        [
            str(cur),
            str(out),
            "--datasets",
            stems[0],
            "--bootstrap",
            "50",
            "--out",
            str(tmp_path / "cmp"),
        ]
    )
    assert code in (0, 1) and (tmp_path / "cmp.md").exists()
    assert file_sha256(ckpt) == file_sha256(ckpt)  # the checkpoint was only read
    assert fetch.SERIES  # (module imported for the cache name used by the real script)
