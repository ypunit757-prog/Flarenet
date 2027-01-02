"""The EUVS challenger: features are relative, use only old data, choose the right satellite, and reach the tree model.

No test touches the network: listings are fake pages' parsed entries and downloads write small synthetic NetCDF files.
"""

from __future__ import annotations

import json
import sys
import threading
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import J2000_UNIX, tiny_cfg

from flarenet import orchestration as orch
from flarenet.core.config import load_config
from flarenet.euvs import (
    attach,
    cached_files,
    feature_names,
    load_satellite,
    minute_features,
    read_year,
)
from flarenet.gbm6h.pipeline import fit_and_evaluate
from flarenet.pipelines.training.checkpoint import load_checkpoint
from flarenet.sources.base import SourceUnavailable

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import data_options_check as DOC  # noqa: E402
import euvs_fetch  # noqa: E402
import gbm_6h  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "noaa_all_chrono.yaml"
T0 = pd.Timestamp("2024-05-01", tz="UTC")


def write_euvs(
    path: Path, t_unix, values: dict | None = None, bad=(), lines=("irr_304", "irr_256")
) -> Path:
    """A yearly-file look-alike: the named lines (default: a slow wave), an integer flag per line (4 at the ``bad`` rows)."""
    import netCDF4

    t_unix = np.asarray(t_unix, dtype=float)
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(str(path), "w") as ds:
        ds.createDimension("time", len(t_unix))
        tv = ds.createVariable("time", "f8", ("time",))
        tv.units = "seconds since 2000-01-01 12:00:00"
        tv[:] = t_unix - J2000_UNIX
        for k, line in enumerate(lines):
            v = ds.createVariable(line, "f8", ("time",), fill_value=-9999.0)
            vals = (values or {}).get(line)
            if vals is None:
                vals = 1e-3 * (1 + 0.01 * np.sin(np.arange(len(t_unix)) / (300.0 + 50 * k)))
            v[:] = np.where(np.isfinite(vals), vals, -9999.0)
            flag = np.zeros(len(t_unix), dtype="i4")
            flag[list(bad)] = 4
            fl = ds.createVariable(
                ("MgII_flag" if line.startswith("MgII") else f"{line}_flag"), "i4", ("time",)
            )
            fl[:] = flag
    return path


def minutes(start: pd.Timestamp, n: int) -> np.ndarray:
    return start.timestamp() + np.arange(n) * 60.0


# ------------------------------------------------------------------------------------------------ reading
def test_a_year_file_is_read_with_flags_applied_and_its_gaps_reported(tmp_path):
    t = minutes(T0, 300)
    vals = 1e-3 * np.ones(300)
    vals[5], vals[6] = -1.0, np.nan  # not positive / missing
    path = write_euvs(
        tmp_path / "sci_euvs-l2-avg1m_g18_y2024_v1-0-7.nc", t, {"irr_304": vals}, bad=[10, 11, 12]
    )
    df, info = read_year(path, lines=("irr_304", "irr_256", "irr_1216"))
    assert list(df.columns) == ["irr_304", "irr_256"] and info["missing"] == ["irr_1216"]
    assert df.index[0] == T0 and df.index.tz is not None and len(df) == 300
    assert (
        df["irr_304"].iloc[[5, 6, 10, 11, 12]].isna().all() and df["irr_304"].notna().sum() == 295
    )
    assert info["flagged_with_value"] == {
        "irr_304": 3,
        "irr_256": 3,
    }  # flagged although they had a value
    raw, _ = read_year(path, lines=("irr_304",), apply_flag=False)
    assert raw["irr_304"].notna().sum() == 298  # without the flags only the invalid values go


def test_the_newest_version_of_each_year_and_the_right_satellite(tmp_path):
    for name in (
        "g16_y2024_v1-0-6",
        "g16_y2024_v1-0-10",
        "g16_y2023_v1-0-4",
        "g18_y2024_v1-0-7",
        "g16_y2025_v1-0-4.bak",
    ):
        (tmp_path / f"sci_euvs-l2-avg1m_{name}.nc").touch()
    got = cached_files(tmp_path, 16)
    assert (
        {y: p.name for y, p in got.items()}
        == {
            2023: "sci_euvs-l2-avg1m_g16_y2023_v1-0-4.nc",
            2024: "sci_euvs-l2-avg1m_g16_y2024_v1-0-10.nc",  # 10 is newer than 6, which a text sort would get wrong
        }
    )
    assert (
        list(cached_files(tmp_path, 18)) == [2024] and cached_files(tmp_path / "nothing", 16) == {}
    )


def test_load_satellite_joins_the_years_and_describes_each_file(tmp_path):
    write_euvs(
        tmp_path / "sci_euvs-l2-avg1m_g16_y2023_v1-0-4.nc",
        minutes(pd.Timestamp("2023-12-31 23:00", tz="UTC"), 60),
    )
    write_euvs(
        tmp_path / "sci_euvs-l2-avg1m_g16_y2024_v1-0-4.nc",
        minutes(pd.Timestamp("2024-01-01", tz="UTC"), 60),
    )
    df, infos = load_satellite(tmp_path, 16, lines=("irr_304",))
    assert (
        len(df) == 120
        and df.index.is_monotonic_increasing
        and [i["year"] for i in infos] == [2023, 2024]
    )
    empty, none = load_satellite(tmp_path, 18)
    assert empty.empty and none == []


# ---------------------------------------------------------------------------------------------- features
def series(n=3 * 1440, step_at=None, factor=1.1, scale=1.0, seed=0):
    t = T0 + pd.to_timedelta(np.arange(n), unit="min")
    v = 1e-3 * scale * (1 + 0.002 * np.random.default_rng(seed).standard_normal(n))
    if step_at is not None:
        v[step_at:] *= factor
    return pd.DataFrame({"irr_304": v}, index=t)


def test_the_features_of_a_step_are_the_size_of_the_step_in_log_units():
    df = series(step_at=2 * 1440)
    f = minute_features(df, lines=("irr_304",))
    assert list(f.columns) == feature_names(("irr_304",))
    step = np.log10(1.1)
    at = f.iloc[
        2 * 1440 + 12
    ]  # 12 minutes after a +10 % step: the last 10 minutes are all after it, 30 and 180 minutes back are before it
    for name in ("d30", "d180", "rel24"):
        assert at[f"euv_irr_304_{name}"] == pytest.approx(step, abs=2e-3), name
    assert at["euv_irr_304_max90"] == pytest.approx(step, abs=4e-3)
    later = f.iloc[
        2 * 1440 + 45
    ]  # 45 minutes on, the 30-minute change is gone, the 3-hour change and the 24-hour one remain
    assert abs(later["euv_irr_304_d30"]) < 2e-3
    assert later["euv_irr_304_d180"] == pytest.approx(step, abs=2e-3) and later[
        "euv_irr_304_rel24"
    ] == pytest.approx(step, abs=2e-3)
    assert abs(f.iloc[2 * 1440 - 1]["euv_irr_304_d30"]) < 2e-3  # before the step: nothing


def test_the_features_do_not_change_when_the_absolute_scale_does():
    """A different instrument calibration (here a factor 7) must not change anything the tree model sees."""
    a = minute_features(series(scale=1.0, step_at=2000), lines=("irr_304",))
    b = minute_features(series(scale=7.0, step_at=2000), lines=("irr_304",))
    pd.testing.assert_frame_equal(a, b, atol=1e-9)


def test_a_feature_never_uses_a_later_minute():
    df = series(seed=1)
    cut = 2 * 1440
    later = df.copy()
    later.iloc[cut + 1 :, 0] = np.random.default_rng(9).uniform(
        1e-4, 1e-2, len(later) - cut - 1
    )  # rewrite the future
    a, b = minute_features(df, ("irr_304",)), minute_features(later, ("irr_304",))
    pd.testing.assert_frame_equal(a.iloc[: cut + 1], b.iloc[: cut + 1])
    assert not a.iloc[cut + 1 :].equals(
        b.iloc[cut + 1 :]
    )  # and the rewrite did change what came after


def test_a_gap_gives_nan_never_an_old_value():
    df = series()
    df.iloc[2000:2075] = np.nan  # a 75-minute gap
    f = minute_features(df, ("irr_304",))
    end = f.iloc[2074]
    assert (
        end[["euv_irr_304_rel24", "euv_irr_304_d30", "euv_irr_304_d180", "euv_irr_304_max90"]]
        .isna()
        .all()
    )
    mid = f.iloc[
        2090
    ]  # 15 minutes after the gap: the 10-minute mean is back, the 90-minute maximum still lacks 30 valid minutes
    assert mid["euv_irr_304_rel24"] == mid["euv_irr_304_rel24"] and np.isnan(
        mid["euv_irr_304_max90"]
    )
    assert f.iloc[2110].notna().all()  # and every feature recovers once enough data are back


# ---------------------------------------------------------------------------------------------- attaching
def test_attach_takes_the_minute_before_the_latency_from_the_satellite_that_serves_it():
    idx = pd.date_range("2024-05-01", periods=600, freq="min", tz="UTC")
    feats = {
        16: pd.DataFrame({"a": np.arange(600, dtype=float)}, index=idx),
        18: pd.DataFrame({"a": 1000.0 + np.arange(600)}, index=idx),
    }
    switch = idx[300]
    seg = [(None, 16), (switch, 18)]
    times = idx[[100, 305, 315, 599]]
    out = attach(feats, seg, times, latency_min=10)
    # 100 -> minute 90 of GOES-16; 305 -> minute 295 (still GOES-16: the latency moves the lookup before the switch);
    # 315 -> minute 305 of GOES-18; 599 -> minute 589 of GOES-18
    assert out["a"].tolist() == [90.0, 295.0, 1305.0, 1589.0] and list(out.index) == list(times)
    none = attach(feats, seg, idx[[5]], latency_min=10)  # before any data
    assert np.isnan(none["a"].iloc[0])
    assert attach({}, seg, idx[:3]).shape == (3, 0)  # no data at all: one row per time, no columns


def test_attach_with_one_satellite_uses_it_for_every_time():
    idx = pd.date_range("2024-05-01", periods=50, freq="min", tz="UTC")
    feats = {16: pd.DataFrame({"a": np.arange(50, dtype=float)}, index=idx)}
    assert attach(feats, [(None, 16)], idx[[20, 40]], latency_min=5)["a"].tolist() == [15.0, 35.0]


# ----------------------------------------------------------------------------------------------- the hook
def _cache(tmp_path, sats=(16,), days=4):
    for sat in sats:
        write_euvs(tmp_path / f"sci_euvs-l2-avg1m_g{sat}_y2024_v1-0-4.nc", minutes(T0, days * 1440))
    return tmp_path


def test_euvs_extra_returns_aligned_rows_and_prints_coverage(tmp_path, capsys):
    extra = gbm_6h.euvs_extra(str(_cache(tmp_path)), 10.0)
    times = pd.date_range("2024-05-03 00:00", periods=4, freq="h", tz="UTC")
    out = extra(times)
    assert (
        list(out.index) == list(times) and "euv_irr_304_rel24" in out and "euv_irr_256_d180" in out
    )
    assert out.notna().all().all()
    text = capsys.readouterr().out
    assert (
        "EUVS GOES-16: 1 yearly files" in text
        and "lines missing in some file:" in text
        and "irr_1175" in text
    )
    assert "100%" in text
    early = extra(
        pd.date_range("2024-04-01", periods=2, freq="h", tz="UTC")
    )  # before the files start
    assert early.isna().all().all()


def test_euvs_extra_asks_for_the_switch_when_two_satellites_are_cached(tmp_path):
    cache = _cache(tmp_path, sats=(16, 18))
    with pytest.raises(SystemExit, match="--euvs-switch"):
        gbm_6h.euvs_extra(str(cache), 10.0)
    extra = gbm_6h.euvs_extra(str(cache), 10.0, switch="2024-05-03")
    assert extra(pd.date_range("2024-05-04", periods=2, freq="h", tz="UTC")).notna().any().any()


def test_euvs_extra_says_so_when_the_cache_is_empty(tmp_path):
    with pytest.raises(SystemExit, match="euvs_fetch.py"):
        gbm_6h.euvs_extra(str(tmp_path), 10.0)


def test_gbm_6h_keeps_the_euvs_experiment_out_of_the_live_model(tmp_path, capsys):
    rc = gbm_6h.main(
        ["-c", "x.yaml", "--live-compatible", "--euvs", str(tmp_path), "--install", "m.pkl"]
    )
    assert rc == 2 and "--install cannot be combined with --euvs" in capsys.readouterr().out
    rc = gbm_6h.main(["-c", "x.yaml", "--sharp", str(tmp_path), "--euvs", str(tmp_path)])
    assert rc == 2 and "one at a time" in capsys.readouterr().out


def test_the_eval_start_comes_from_the_config():
    assert gbm_6h._eval_start(load_config(CONFIG)) == "2025-04-08"


def test_euvs_features_reach_the_tree_model_through_the_whole_pipeline_on_the_synthetic_sun(
    tmp_path,
):
    cfg = tiny_cfg(tmp_path, epochs=2)
    cfg.data.split = "chrono"
    cfg.data.train_frac, cfg.data.val_frac = 0.6, 0.2
    cfg.training.calibrate = "platt"
    cfg.sources[0].params = {"n_days": 120}
    cfg.validate()
    orch.run_all(cfg)
    lm = load_checkpoint(cfg.run_dir / "checkpoint.pt", "cpu")
    ctx = orch.run_features(cfg)
    b = ctx.state["bundles"]["synthetic"]
    start = pd.to_datetime(b.t0_unix, unit="s", utc=True).floor("h") - pd.Timedelta(days=3)
    cache = tmp_path / "euvs"
    write_euvs(cache / "sci_euvs-l2-avg1m_g16_y2000_v1-0-4.nc", minutes(start, 130 * 1440))
    out = tmp_path / "gbm_euvs"
    rep = fit_and_evaluate(
        cfg, ctx.state["splits"], ctx.state["bundles"], lm, torch.device("cpu"), out,
        train_stride=60, n_boot=20, extra=gbm_6h.euvs_extra(str(cache), 10.0),
    )  # fmt: skip
    used = set(rep["features_used"])
    assert {"euv_irr_304_rel24", "euv_irr_304_d30", "euv_irr_256_max90"} <= used
    assert not any(
        c.startswith("euv_irr_1216") for c in used
    )  # a line the file lacks adds no column


# ------------------------------------------------------------------------------------------- the fetcher
def fake_files(sat: int, years, version="1-0-4", mb=40) -> list[dict]:
    root = DOC.EUVS_ROOT.format(sat=sat)
    name = "sci_euvs-l2-avg1m_g{sat}_y{y}_v{v}.nc"
    return [
        DOC.euvs_record(name.format(sat=sat, y=y, v=version), mb * 1024**2, root + name.format(sat=sat, y=y, v=version))
        for y in years
    ]  # fmt: skip


def test_the_plan_takes_one_newest_yearly_file_per_year_within_the_limit():
    periods = {16: (date(2017, 3, 1), date(2025, 4, 7)), 18: (date(2025, 4, 8), date(2026, 9, 30))}
    files = {
        16: fake_files(16, range(2017, 2026)) + fake_files(16, [2024], version="1-0-6"),
        18: fake_files(18, [2025, 2026], version="1-0-7") + fake_files(18, [2022, 2023, 2024]),
    }
    chosen, missing = euvs_fetch.plan_files(files, periods, 100 * 1024**2)
    assert missing == [] and len(chosen) == 9 + 2
    assert sorted(f["start"].year for f in chosen if f["sat"] == 16) == list(range(2017, 2026))
    assert [f["version"] for f in chosen if f["sat"] == 16 and f["start"].year == 2024] == ["1-0-6"]
    chosen, missing = euvs_fetch.plan_files(
        {16: files[16][:3], 18: files[18]}, periods, 30 * 1024**2
    )
    assert chosen == [] and (16, 2017) in missing and (18, 2026) in missing  # nothing is that small
    short = {16: files[16], 18: fake_files(18, [2025])}
    assert euvs_fetch.plan_files(short, periods, 10**9)[1] == [(18, 2026)]


def test_config_periods_read_both_sources():
    p = euvs_fetch.config_periods(load_config(CONFIG))
    assert p == {
        16: (date(2017, 3, 1), date(2025, 4, 7)),
        18: (date(2025, 4, 8), date(2026, 9, 30)),
    }


@pytest.fixture
def fetch_world(tmp_path, monkeypatch):
    files = {
        16: fake_files(16, range(2017, 2026)),
        18: fake_files(18, [2024, 2025, 2026], version="1-0-7"),
    }
    monkeypatch.setattr(DOC, "euvs_files", lambda sat, get=None: files[sat])
    calls = []
    lock = (
        threading.Lock()
    )  # the fetcher downloads on three threads, and netCDF4 is not thread-safe

    def fake_download(url, dest, **kw):
        with lock:
            calls.append(url)
            if "g16_y2019" in url and FAIL["on"]:
                raise SourceUnavailable("HTTP 503")
            year = int(url.split("_y")[1][:4])
            write_euvs(Path(dest), minutes(pd.Timestamp(f"{year}-06-01", tz="UTC"), 2 * 1440))
        return Path(dest)

    FAIL["on"] = False
    monkeypatch.setattr(DOC, "download_file", fake_download)
    return tmp_path / "cache", calls


FAIL = {"on": False}
ARGS = ["-c", str(CONFIG)]


def test_the_fetcher_lists_downloads_reuses_and_reports_what_the_files_hold(
    fetch_world, tmp_path, capsys
):
    cache, calls = fetch_world
    reuse = tmp_path / "earlier"
    write_euvs(
        reuse / "sci_euvs-l2-avg1m_g18_y2025_v1-0-7.nc",
        minutes(pd.Timestamp("2025-06-01", tz="UTC"), 2 * 1440),
    )
    assert euvs_fetch.main([*ARGS, "--out", str(cache), "--reuse", str(reuse), "--dry-run"]) == 0
    assert not cache.exists() and calls == []
    assert "EUVS files needed: 11" in capsys.readouterr().out
    assert euvs_fetch.main([*ARGS, "--out", str(cache), "--reuse", str(reuse)]) == 0
    text = capsys.readouterr().out
    assert len(calls) == 10 and not any(
        "g18_y2025" in u for u in calls
    )  # one file came from the earlier run
    assert (
        "g18_y2025_v1-0-7.nc: copied from an earlier run" in text
        and "All needed years are in" in text
    )
    assert (
        "lines missing" in text and "irr_1175" in text
    )  # the synthetic files lack most lines, and it says which
    marker = json.loads((cache / "euvs_fetch.json").read_text())
    assert (
        marker["ok"]
        and len(marker["rows"]) == 11
        and {r["satellite"] for r in marker["rows"]} == {16, 18}
    )
    assert all(r["first"] and r["valid_share"] > 0 for r in marker["rows"])
    before = len(calls)
    assert euvs_fetch.main([*ARGS, "--out", str(cache), "--reuse", str(reuse)]) == 0
    assert (
        len(calls) == before and "already there" in capsys.readouterr().out
    )  # nothing fetched twice


def test_an_incomplete_fetch_exits_2_and_leaves_no_done_marker(fetch_world, capsys):
    cache, _ = fetch_world
    FAIL["on"] = True
    try:
        assert euvs_fetch.main([*ARGS, "--out", str(cache), "--reuse"]) == 2
    finally:
        FAIL["on"] = False
    text = capsys.readouterr().out
    assert "g16_y2019_v1-0-4.nc: FAILED (HTTP 503)" in text and "NOT COMPLETE" in text
    assert (
        not (cache / "euvs_fetch.json").exists() and (cache / "euvs_fetch_incomplete.json").exists()
    )
    assert (
        euvs_fetch.main([*ARGS, "--out", str(cache), "--reuse"]) == 0
    )  # the next run fetches only what is missing
    assert (cache / "euvs_fetch.json").exists()


def test_a_year_without_a_yearly_file_is_named(fetch_world, monkeypatch, capsys):
    cache, _ = fetch_world
    monkeypatch.setattr(
        DOC, "euvs_files", lambda sat, get=None: fake_files(sat, [2017] if sat == 16 else [2025])
    )
    assert euvs_fetch.main([*ARGS, "--out", str(cache), "--dry-run"]) == 2
    assert "NO yearly file within 100 MB for GOES-16 2018" in capsys.readouterr().out
