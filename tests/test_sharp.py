"""The SHARP (HMI magnetic field) experiment: a fake JSOC client, synthetic records, no network, and no look-ahead."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import tiny_cfg

from flarenet import orchestration as orch
from flarenet.gbm6h import features as F
from flarenet.gbm6h.pipeline import fit_and_evaluate
from flarenet.pipelines.training.checkpoint import load_checkpoint
from flarenet.sharp import fetch
from flarenet.sharp.features import COLUMNS, attach, compare_summaries, disk_summary, load_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_stacks  # noqa: E402


def _trec(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y.%m.%d_%H:%M:%S_TAI")


def records(times, patches) -> pd.DataFrame:
    """patches: list of (HARPNUM, LON_FWT, USFLUX, TOTPOT, ...) kept short: only what the tests read."""
    rows = []
    for t in times:
        for harp, lon, flux, pot in patches:
            rows.append({"T_REC": _trec(t), "HARPNUM": harp, "NOAA_AR": 1, "QUALITY": 0, "DATE": "x",
                         "LAT_FWT": 5.0, "LON_FWT": lon, "USFLUX": flux, "TOTPOT": pot,
                         "R_VALUE": 3.0, "AREA_ACR": 100.0})  # fmt: skip
    return pd.DataFrame(rows)


class FakeClient:
    """Stands in for drms.Client: answers every month query with records of that month, can fail a few times first."""

    def __init__(self, fail_first=0, empty_months=(), keys=None):
        self.calls, self.fail_first, self.empty = [], fail_first, set(empty_months)
        self._keys = keys or list(fetch.KEYWORDS)

    def keys(self, series):
        return self._keys

    def query(self, q, key=None):
        self.calls.append(q)
        if len(self.calls) <= self.fail_first:
            raise ConnectionError("JSOC dropped the connection")
        month = q.split("[][")[1][:7].replace(".", "-")
        if month in self.empty:
            return pd.DataFrame()
        t = pd.date_range(f"{month}-01", periods=3, freq="h")
        df = records(t, [(1, 0.0, 1e22, 1e23)])
        return df[[k for k in (key or df.columns) if k in df.columns]]


# ---------------------------------------------------------------------------------------------------- time handling
def test_parse_trec_gives_utc_and_ignores_garbage():
    t = fetch.parse_trec(
        pd.Series(["2017.09.06_12:00:00_TAI", "2017.09.06_12:12:00_UTC", "not a time"])
    )
    assert t.iloc[0] == pd.Timestamp("2017-09-06 12:00", tz="UTC")
    assert t.iloc[1] == pd.Timestamp("2017-09-06 12:12", tz="UTC")
    assert pd.isna(t.iloc[2])


def test_month_helpers_cover_the_range_and_the_query_names_the_month():
    assert fetch.month_starts(date(2024, 11, 20), date(2025, 2, 3)) == [
        date(2024, 11, 1), date(2024, 12, 1), date(2025, 1, 1), date(2025, 2, 1),
    ]  # fmt: skip
    assert fetch.month_days(date(2024, 2, 1)) == 29 and fetch.month_days(date(2024, 12, 1)) == 31
    q = fetch.month_query("hmi.sharp_cea_720s", date(2024, 2, 1), "1h")
    assert q == "hmi.sharp_cea_720s[][2024.02.01_00:00_TAI/29d@1h]"


def test_usable_keys_is_case_insensitive_and_skips_what_the_series_lacks(caplog):
    client = FakeClient(keys=["t_rec", "HARPNUM", "usflux"])
    with caplog.at_level("WARNING"):
        keys = fetch.usable_keys(client, "s")
    assert keys == ["t_rec", "HARPNUM", "usflux"]
    assert "skipped" in caplog.text


# ---------------------------------------------------------------------------------------------------- the downloader
def test_download_fetches_each_month_once_and_reuses_settled_files(tmp_path):
    c = FakeClient()
    kw = dict(cache_dir=tmp_path, start=date(2024, 1, 5), end=date(2024, 3, 2), client=c, sleep=0, pause=0,
              today=date(2025, 1, 1))  # fmt: skip
    r = fetch.download(**kw)
    assert [d.month for d in r["fetched"]] == [1, 2, 3] and not r["failed"] and not r["cached"]
    assert len(list(tmp_path.glob("*.csv"))) == 3 and not list(tmp_path.glob("*.tmp"))
    n = len(c.calls)
    r2 = fetch.download(**kw)
    assert (
        len(c.calls) == n and len(r2["cached"]) == 3 and not r2["fetched"]
    )  # nothing fetched again


def test_download_refetches_a_month_that_ended_recently(tmp_path):
    c = FakeClient()
    kw = dict(
        cache_dir=tmp_path,
        start=date(2024, 3, 1),
        end=date(2024, 3, 31),
        client=c,
        sleep=0,
        pause=0,
    )
    fetch.download(**kw, today=date(2024, 4, 5))  # ended 5 days ago: may be incomplete
    n = len(c.calls)
    fetch.download(**kw, today=date(2024, 4, 5))
    assert len(c.calls) > n
    n = len(c.calls)
    fetch.download(**kw, today=date(2024, 6, 1))  # long settled
    assert len(c.calls) == n


def test_download_retries_a_dropped_connection(tmp_path):
    c = FakeClient(fail_first=2)
    r = fetch.download(tmp_path, date(2024, 1, 1), date(2024, 1, 31), client=c, sleep=0, pause=0,
                       today=date(2025, 1, 1))  # fmt: skip
    assert len(r["fetched"]) == 1 and not r["failed"]


def test_a_failed_or_empty_month_is_reported_and_not_written(tmp_path):
    c = FakeClient(empty_months=["2024-02"])
    r = fetch.download(tmp_path, date(2024, 1, 1), date(2024, 3, 31), client=c, sleep=0, pause=0,
                       today=date(2025, 1, 1))  # fmt: skip
    assert [d.month for d in r["failed"]] == [2] and [d.month for d in r["fetched"]] == [1, 3]
    assert not fetch.cache_path(
        tmp_path, fetch.SERIES, date(2024, 2, 1)
    ).exists()  # so the next run retries it


def test_download_stops_when_the_series_has_no_prime_keys(tmp_path):
    with pytest.raises(RuntimeError, match="T_REC/HARPNUM"):
        fetch.download(
            tmp_path, date(2024, 1, 1), date(2024, 1, 31), client=FakeClient(keys=["USFLUX"])
        )


# ---------------------------------------------------------------------------------------------------- the summary
def _cache(tmp_path, hours=60) -> pd.DataFrame:
    t = pd.date_range("2024-01-01", periods=hours, freq="h")
    flux = np.linspace(1e22, 2e22, hours)  # one patch whose flux doubles over the period
    parts = []
    for ti, f in zip(t, flux, strict=True):
        parts.append(
            records([ti], [(1, 10.0, f, f * 10), (2, 85.0, 9e22, 9e23)])
        )  # patch 2 is at the limb
    pd.concat(parts, ignore_index=True).to_csv(
        tmp_path / f"{fetch.SERIES}_2024_01.csv", index=False
    )
    return load_cache(tmp_path)


def test_disk_summary_leaves_the_limb_out_of_the_totals_but_counts_it(tmp_path):
    s = disk_summary(_cache(tmp_path))
    assert list(s.columns) == COLUMNS
    row = s.iloc[5]
    assert row["m_n"] == 1 and row["m_n_all"] == 2
    assert row["m_usflux_sum"] == pytest.approx(row["m_usflux_max"])
    assert row["m_usflux_sum"] < 3e22  # the 9e22 limb patch is not in it


def test_disk_summary_24h_change_needs_a_record_24h_earlier(tmp_path):
    s = disk_summary(_cache(tmp_path))
    assert s["m_usflux_sum_d24"].iloc[:24].isna().all()
    d = s["m_usflux_sum_d24"].iloc[30]
    assert d == pytest.approx(s["m_usflux_sum"].iloc[30] - s["m_usflux_sum"].iloc[6]) and d > 0


def test_disk_summary_of_nothing_is_empty_with_the_right_columns():
    s = disk_summary(pd.DataFrame())
    assert s.empty and list(s.columns) == COLUMNS
    out = attach(s, pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"))
    assert out.isna().all().all() and list(out.columns) == COLUMNS


def test_a_time_with_only_limb_patches_has_no_region_numbers(tmp_path):
    t = pd.date_range("2024-01-01", periods=2, freq="h")
    records(t, [(7, 88.0, 5e22, 5e23)]).to_csv(
        tmp_path / f"{fetch.SERIES}_2024_01.csv", index=False
    )
    s = disk_summary(load_cache(tmp_path))
    assert (s["m_n"] == 0).all() and (s["m_n_all"] == 1).all() and s["m_usflux_sum"].isna().all()


# ---------------------------------------------------------------------------------------------------- no look-ahead
def test_attach_uses_only_records_older_than_the_latency(tmp_path):
    s = disk_summary(_cache(tmp_path))
    times = pd.DatetimeIndex(pd.to_datetime(["2024-01-02 12:00", "2024-01-02 12:30"], utc=True))
    out = attach(s, times, latency_min=180)
    for t, (_, row) in zip(times, out.iterrows(), strict=True):
        latest = s.index[s.index <= t - pd.Timedelta(minutes=180)].max()
        assert row["m_usflux_sum"] == s.loc[latest, "m_usflux_sum"]
        assert latest <= t - pd.Timedelta(minutes=180)
    # a record stamped inside the latency window is invisible
    assert out["m_usflux_sum"].iloc[0] < s.loc["2024-01-02 11:00", "m_usflux_sum"]


def test_changing_the_future_of_the_cache_changes_nothing_that_was_known(tmp_path):
    raw = _cache(tmp_path)
    t = pd.DatetimeIndex(pd.to_datetime(["2024-01-02 06:00"], utc=True))
    base = attach(disk_summary(raw), t)
    future = raw.copy()
    future.loc[future["t"] > t[0] - pd.Timedelta(minutes=180), ["USFLUX", "TOTPOT"]] = 1e30
    again = attach(disk_summary(future), t)
    pd.testing.assert_frame_equal(base.drop(columns=[c for c in COLUMNS if c.endswith("_d24")]),
                                  again.drop(columns=[c for c in COLUMNS if c.endswith("_d24")]))  # fmt: skip


def test_attach_gives_nan_for_a_gap_never_an_old_value(tmp_path):
    s = disk_summary(_cache(tmp_path, hours=10))  # records stop at 2024-01-01 09:00
    t = pd.DatetimeIndex(pd.to_datetime(["2024-01-01 12:00", "2024-01-02 12:00"], utc=True))
    out = attach(s, t, latency_min=180, max_age_h=6)
    assert out["m_usflux_sum"].iloc[0] == pytest.approx(s["m_usflux_sum"].iloc[9])
    assert np.isnan(out["m_usflux_sum"].iloc[1])  # a day later: stale, so missing


# ---------------------------------------------------------------------------------------------------- the hook
def test_set_features_without_extra_is_unchanged_and_with_extra_adds_columns_row_by_row(tmp_path):
    cfg = tiny_cfg(tmp_path, epochs=1)
    cfg.sources[0].params = {"n_days": 60}
    cfg.validate()
    ctx = orch.run_features(cfg)
    ws, bundles = ctx.state["splits"]["val"], ctx.state["bundles"]
    base, rows = F.set_features(ws, bundles, 360, 60)
    seen = []

    def extra(times):
        seen.append(times)
        return pd.DataFrame({"m_n": np.arange(len(times), dtype=float)})

    tab, rows2 = F.set_features(ws, bundles, 360, 60, extra)
    assert (rows == rows2).all() and list(tab.columns) == [*base.columns, "m_n"]
    assert isinstance(seen[0], pd.DatetimeIndex) and seen[0].tz is not None  # UTC issue times
    assert (tab["m_n"].to_numpy() == np.arange(len(tab))).all()
    pd.testing.assert_frame_equal(tab[base.columns], base)


def test_fit_and_evaluate_runs_with_extra_features_and_uses_them(tmp_path):
    cfg = tiny_cfg(tmp_path, epochs=2)
    cfg.data.split = "chrono"
    cfg.data.train_frac, cfg.data.val_frac = 0.6, 0.2
    cfg.training.calibrate = "platt"
    cfg.sources[0].params = {"n_days": 120}
    cfg.validate()
    orch.run_all(cfg)
    lm = load_checkpoint(cfg.run_dir / "checkpoint.pt", "cpu")
    ctx = orch.run_features(cfg)

    def extra(times):  # a column with no information, only to prove the plumbing
        rng = np.random.default_rng(0)
        return pd.DataFrame(
            {"m_n": rng.normal(size=len(times)), "m_usflux_sum": np.nan}, index=times
        )

    out = tmp_path / "gbm_sharp"
    rep = fit_and_evaluate(cfg, ctx.state["splits"], ctx.state["bundles"], lm, torch.device("cpu"), out,
                           train_stride=60, n_boot=20, extra=extra)  # fmt: skip
    assert (
        "m_n" in rep["features_used"] and "m_usflux_sum" not in rep["features_used"]
    )  # an all-NaN column is dropped
    assert (out / "gbm6h_predictions_synthetic.csv").exists()


# ---------------------------------------------------------------------------------------------------- the verdict
def _run_dir(tmp_path, name, p, y, t, dataset="goes18_test"):
    d = tmp_path / name
    d.mkdir()
    pd.DataFrame({"t_end": t, "y": y, "p_cnn": p, "p_gbm": p, "p_stack": p}).to_csv(
        d / f"gbm6h_predictions_{dataset}.csv", index=False
    )
    (d / "gbm6h_report.json").write_text(json.dumps({"thresholds_from_validation": {"stack": 0.5}}))
    return d


def _scores(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 60.0
    z = rng.normal(size=n)
    y = (z + rng.normal(size=n) > 1.6).astype(int)
    return t, y, z


def test_compare_stacks_calls_a_clear_gain_better_and_identical_stacks_no_difference(
    tmp_path, capsys
):
    t, y, z = _scores()
    rng = np.random.default_rng(1)
    sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    cur = _run_dir(tmp_path, "cur", np.clip(sig(0.3 * z + rng.normal(size=len(z))), 0, 1), y, t)
    better = _run_dir(tmp_path, "better", sig(2.0 * z - 1.5), y, t)
    same = _run_dir(
        tmp_path,
        "same",
        np.asarray(pd.read_csv(cur / "gbm6h_predictions_goes18_test.csv")["p_stack"]),
        y,
        t,
    )

    assert (
        compare_stacks.main(
            [str(cur), str(better), "--datasets", "goes18_test", "--bootstrap", "200"]
        )
        == 0
    )
    assert "Verdict: **better**" in capsys.readouterr().out
    assert (better / "compare_vs_current.md").exists() and (
        better / "compare_vs_current.json"
    ).exists()

    compare_stacks.main([str(cur), str(same), "--datasets", "goes18_test", "--bootstrap", "200"])
    assert "no established difference" in capsys.readouterr().out


def test_compare_stacks_says_so_when_a_run_has_no_predictions(tmp_path, capsys):
    t, y, z = _scores(500)
    cur = _run_dir(tmp_path, "cur", 1 / (1 + np.exp(-z)), y, t)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert (
        compare_stacks.main(
            [str(cur), str(empty), "--datasets", "goes18_test", "--bootstrap", "10"]
        )
        == 2
    )
    assert "Not compared" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------- the scripts
def test_sharp_fetch_reads_the_date_range_from_a_config():
    import sharp_fetch

    from flarenet.core.config import load_config

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "noaa_all_chrono.yaml")
    start, end = sharp_fetch.config_range(cfg)
    assert start == date(2017, 3, 1) and end == date(2026, 9, 30)


def test_gbm_6h_sharp_hook_prints_coverage_and_returns_aligned_rows(tmp_path, capsys):
    import gbm_6h

    _cache(tmp_path)
    extra = gbm_6h.sharp_extra(str(tmp_path), 180.0)
    times = pd.date_range("2024-01-02 00:00", periods=4, freq="h", tz="UTC")
    out = extra(times)
    assert list(out.index) == list(times) and list(out.columns) == COLUMNS
    assert "100%" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        gbm_6h.sharp_extra(str(tmp_path / "empty"), 180.0)


def test_gbm_6h_refuses_to_install_a_sharp_stack(tmp_path, capsys):
    import gbm_6h

    rc = gbm_6h.main(
        ["-c", "x.yaml", "--live-compatible", "--sharp", str(tmp_path), "--install", "m.pkl"]
    )
    assert rc == 2 and "--install cannot be combined" in capsys.readouterr().out


class CheckClient:
    """Both series, records stamped 100 minutes before the processing time; the two series agree except for 1 %.

    ``nrt_max_age`` / ``def_min_age`` (days) limit how old the near-real-time records and how young the definitive ones
    can be, like the real series (the first is deleted after a while, the second appears with a delay)."""

    def __init__(self, nrt_max_age=None, def_min_age=None):
        self.nrt_max_age, self.def_min_age = nrt_max_age, def_min_age

    def keys(self, series):
        return list(fetch.KEYWORDS)

    def query(self, q, key=None):
        start = pd.Timestamp(
            q.split("[][")[1]
            .split("/")[0]
            .replace("_TAI", "")
            .replace("_", " ")
            .replace(".", "-", 2)
        )
        age = (pd.Timestamp.now() - start).days
        nrt = "nrt" in q
        if nrt and self.nrt_max_age is not None and age > self.nrt_max_age:
            return pd.DataFrame()
        if not nrt and self.def_min_age is not None and age < self.def_min_age:
            return pd.DataFrame()
        t = [start + pd.Timedelta(hours=h) for h in range(3)]
        df = records(t, [(1, 0.0, 1e22, 1e23), (2, 20.0, 2e22, 2e23)])
        df["DATE"] = [(pd.Timestamp(x) + pd.Timedelta(minutes=100)).strftime("%Y-%m-%dT%H:%M:%SZ")
                      for x in pd.to_datetime(df["T_REC"].str.replace("_TAI", "").str.replace("_", " "), format="%Y.%m.%d %H:%M:%S")]  # fmt: skip
        if nrt:
            df["USFLUX"] = df["USFLUX"] * 1.01
            df["HARPNUM"] = (
                df["HARPNUM"] + 1000
            )  # the near-real-time series numbers its regions differently
        return df[[k for k in (key or df.columns) if k in df.columns]]


def test_sharp_check_reports_latency_and_the_nrt_vs_definitive_difference(monkeypatch, capsys):
    import sharp_check

    monkeypatch.setattr(sharp_check, "make_client", lambda: CheckClient())
    assert sharp_check.main() == 0
    out = capsys.readouterr().out
    assert "median 100" in out and "m_usflux_sum" in out and "1.0%" in out


# ---------------------------------------------------------------------------------------------------- server quirks
def test_load_cache_accepts_lowercase_columns_and_datetime_text(tmp_path):
    df = records(pd.date_range("2024-01-01", periods=3, freq="h"), [(1, 0.0, 1e22, 1e23)])
    df["T_REC"] = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC").astype(
        str
    )  # '2024-01-01 00:00:00+00:00'
    df.columns = [c.lower() for c in df.columns]
    df.to_csv(tmp_path / f"{fetch.SERIES}_2024_01.csv", index=False)
    got = load_cache(tmp_path)
    assert (
        len(got) == 3
        and got["t"].iloc[0] == pd.Timestamp("2024-01-01", tz="UTC")
        and "USFLUX" in got
    )


def test_load_cache_says_so_when_no_time_can_be_read(tmp_path):
    df = records(pd.date_range("2024-01-01", periods=2, freq="h"), [(1, 0.0, 1e22, 1e23)])
    df["T_REC"] = ["garbage", "more garbage"]
    df.to_csv(tmp_path / f"{fetch.SERIES}_2024_01.csv", index=False)
    with pytest.raises(ValueError, match="T_REC"):
        load_cache(tmp_path)


def test_fetch_month_normalises_column_case():
    class Lower(FakeClient):
        def query(self, q, key=None):
            return super().query(q, key).rename(columns=str.lower)

    df = fetch.fetch_month(Lower(), fetch.SERIES, date(2024, 1, 1), fetch.KEYWORDS, pause=0)
    assert "T_REC" in df and "USFLUX" in df


def test_real_attach_through_the_whole_pipeline_on_the_synthetic_sun(tmp_path):
    """SHARP records covering the synthetic dates reach the tree model as columns, aligned in time."""
    import gbm_6h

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
    t0 = pd.to_datetime(b.t0_unix, unit="s", utc=True)
    hours = pd.date_range(t0.floor("h") - pd.Timedelta(days=2), periods=24 * 125, freq="h")
    cache = tmp_path / "sharp"
    cache.mkdir()
    flux = 1e22 * (1 + 0.5 * np.sin(np.arange(len(hours)) / 50.0))
    parts = [records([t], [(1, 10.0, f, f * 10)]) for t, f in zip(hours, flux, strict=True)]
    pd.concat(parts, ignore_index=True).to_csv(cache / f"{fetch.SERIES}_2000_01.csv", index=False)

    out = tmp_path / "gbm_sharp"
    rep = fit_and_evaluate(
        cfg, ctx.state["splits"], ctx.state["bundles"], lm, torch.device("cpu"), out,
        train_stride=60, n_boot=20, extra=gbm_6h.sharp_extra(str(cache), 180.0),
    )  # fmt: skip
    used = set(rep["features_used"])
    assert {"m_usflux_sum", "m_totpot_sum", "m_n"} <= used
    assert "m_usflux_sum_d24" in used  # 24 h earlier records exist for all but the first day


def test_sharp_check_finds_an_overlap_when_the_two_series_share_some_ages(monkeypatch, capsys):
    import sharp_check

    monkeypatch.setattr(
        sharp_check, "make_client", lambda: CheckClient(nrt_max_age=40, def_min_age=20)
    )
    assert sharp_check.main() == 0
    out = capsys.readouterr().out
    assert "Definitive: present from 21 days ago" in out and "already gone at 45" in out
    assert "21 days back" in out and "hours in common" in out and "1.0%" in out


def test_sharp_check_says_how_to_measure_the_difference_when_the_series_never_overlap(
    monkeypatch, capsys
):
    import sharp_check

    monkeypatch.setattr(
        sharp_check, "make_client", lambda: CheckClient(nrt_max_age=20, def_min_age=40)
    )
    assert sharp_check.main() == 0
    out = capsys.readouterr().out
    assert "No probed age has both series" in out and "--series hmi.sharp_cea_720s_nrt" in out
    assert "UNMEASURED" in out


def test_load_cache_ignores_the_files_of_the_near_real_time_series(tmp_path):
    df = records(pd.date_range("2024-01-01", periods=2, freq="h"), [(1, 0.0, 1e22, 1e23)])
    df.to_csv(tmp_path / f"{fetch.SERIES}_2024_01.csv", index=False)
    nrt = df.copy()
    nrt["USFLUX"] = 5e22
    nrt.to_csv(tmp_path / f"{fetch.SERIES_NRT}_2024_01.csv", index=False)
    assert (load_cache(tmp_path)["USFLUX"] == 1e22).all()  # not the nrt values, and not both
    assert (load_cache(tmp_path, fetch.SERIES_NRT)["USFLUX"] == 5e22).all()


# ---------------------------------------------------------------------------------------------------- series compare
def _two_caches(tmp_path, scale=1.02, drop_hours=0):
    """The same synthetic sun in a 'definitive' and a 'near-real-time' folder, the second one 2 % higher in flux, with
    other region numbers, and optionally missing its first hours."""
    t = pd.date_range("2024-01-01", periods=72, freq="h")
    flux = 1e22 * (1 + np.sin(np.arange(72) / 9.0) ** 2)
    d, n = tmp_path / "def", tmp_path / "nrt"
    d.mkdir()
    n.mkdir()
    rows_d = pd.concat(
        [
            records([ti], [(1, 5.0, f, 10 * f), (2, 30.0, f / 2, 5 * f)])
            for ti, f in zip(t, flux, strict=True)
        ]
    )
    rows_n = rows_d.copy()
    rows_n["USFLUX"] *= scale
    rows_n["TOTPOT"] *= scale
    rows_n["HARPNUM"] += 5000
    rows_n = rows_n[
        pd.to_datetime(
            rows_n["T_REC"].str.replace("_TAI", "").str.replace("_", " "),
            format="%Y.%m.%d %H:%M:%S",
        )
        >= t[drop_hours]
    ]
    rows_d.to_csv(d / f"{fetch.SERIES}_2024_01.csv", index=False)
    rows_n.to_csv(n / f"{fetch.SERIES_NRT}_2024_01.csv", index=False)
    return d, n


def test_compare_summaries_sees_a_scale_difference_and_ignores_region_numbers(tmp_path):
    d, n = _two_caches(tmp_path, scale=1.02)
    tab, hours = compare_summaries(
        disk_summary(load_cache(d)), disk_summary(load_cache(n, fetch.SERIES_NRT))
    )
    assert hours == 72
    r = tab.loc["m_usflux_sum"]
    assert (
        r["spearman"] == pytest.approx(1.0)
        and r["bias"] == pytest.approx(0.02)
        and r["abs_median"] == pytest.approx(0.02)
    )
    assert (
        tab.loc["m_n_all", "abs_median"] == 0
        and tab.loc["m_n", "spearman"] != tab.loc["m_n", "spearman"]
    )  # constant count: no rank


def test_compare_summaries_counts_the_hours_only_one_series_has(tmp_path):
    d, n = _two_caches(tmp_path, drop_hours=10)
    tab, hours = compare_summaries(
        disk_summary(load_cache(d)), disk_summary(load_cache(n, fetch.SERIES_NRT))
    )
    assert hours == 62 and tab.loc["m_usflux_sum", "hours"] == 62


def test_sharp_compare_series_prints_the_table_and_explains_missing_input(tmp_path, capsys):
    import sharp_compare_series

    d, n = _two_caches(tmp_path)
    assert sharp_compare_series.main([str(d), str(n), "--out", str(tmp_path / "t.md")]) == 0
    out = capsys.readouterr().out
    assert "72 hours in common" in out and "m_usflux_sum" in out and "+2.0%" in out
    assert (tmp_path / "t.md").exists()
    assert sharp_compare_series.main([str(d), str(tmp_path / "nothing")]) == 2
    assert "run scripts/sharp_fetch.py first" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------- big months
class SpanClient:
    """One record per day for exactly the days asked for. Raises like JSOC's near-real-time table when a query covers
    more than ``max_days`` days; ``empty`` lists days with no record."""

    def __init__(self, max_days=None, empty=()):
        self.calls, self.max_days, self.empty = [], max_days, {pd.Timestamp(d) for d in empty}

    def keys(self, series):
        return list(fetch.KEYWORDS)

    def query(self, q, key=None):
        start = pd.Timestamp(q.split("[][")[1][:10].replace(".", "-"))
        days = int(q.split("/")[1].split("d@")[0])
        self.calls.append((start.date(), days))
        if self.max_days is not None and days > self.max_days:
            raise RuntimeError("out of memory for query result " + "SELECT recnum, " * 50)
        t = [d for d in pd.date_range(start, periods=days, freq="D") if d not in self.empty]
        df = records(t, [(1, 0.0, 1e22, 1e23)]) if t else pd.DataFrame()
        return df[[k for k in (key or df.columns) if k in df.columns]] if len(df) else df


def _days_of(df) -> list[int]:
    return sorted(fetch.parse_trec(df["T_REC"]).dt.day.tolist())


def test_a_month_the_server_cannot_answer_whole_is_cut_up_and_comes_back_complete(tmp_path):
    c = SpanClient(max_days=10)
    df = fetch.fetch_month(
        c, fetch.SERIES_NRT, date(2026, 8, 1), fetch.KEYWORDS, retries=2, pause=0
    )
    assert _days_of(df) == list(
        range(1, 32)
    )  # every day once: no gap, no overlap between the pieces
    assert max(d for _, d in c.calls) == 31 and min(d for _, d in c.calls) >= 3
    assert (
        sum(d for _, d in c.calls if d <= 10) == 31
    )  # the answered pieces are all small and add up to the month


def test_chunk_days_asks_for_pieces_from_the_start(tmp_path):
    c = SpanClient()
    df = fetch.fetch_month(
        c, fetch.SERIES_NRT, date(2026, 8, 1), fetch.KEYWORDS, pause=0, chunk_days=7
    )
    assert [d for _, d in c.calls] == [7, 7, 7, 7, 3] and _days_of(df) == list(range(1, 32))


def test_download_passes_chunk_days_through_and_a_day_without_records_is_not_a_failure(tmp_path):
    c = SpanClient(empty=["2026-08-10", "2026-08-11", "2026-08-12"])
    r = fetch.download(tmp_path, date(2026, 8, 1), date(2026, 8, 31), series=fetch.SERIES_NRT, client=c, sleep=0, pause=0,
                       today=date(2027, 1, 1), chunk_days=7)  # fmt: skip
    assert len(r["fetched"]) == 1 and not r["failed"] and all(d <= 7 for _, d in c.calls)
    got = load_cache(tmp_path, fetch.SERIES_NRT)
    assert len(got) == 28  # 31 days minus the three with no record


def test_a_piece_that_keeps_failing_fails_the_month_and_nothing_is_written(tmp_path, caplog):
    c = SpanClient(max_days=0)  # everything is refused, down to the smallest piece
    with caplog.at_level("WARNING"):
        r = fetch.download(tmp_path, date(2026, 8, 1), date(2026, 8, 31), series=fetch.SERIES_NRT, client=c, sleep=0,
                           pause=0, today=date(2027, 1, 1))  # fmt: skip
    assert [d.month for d in r["failed"]] == [8] and not list(tmp_path.glob("*.csv"))
    assert "splitting" in caplog.text
    assert (
        max(len(line) for line in caplog.text.splitlines()) < 600
    )  # the server's whole SQL statement is not logged


# ---------------------------------------------------------------------------------------------------- recent-era challenger
def test_recent_split_config_differs_from_the_live_config_only_in_the_split_and_the_name():
    from flarenet.core.config import load_config

    root = Path(__file__).resolve().parents[1] / "configs"
    live, new = (
        load_config(root / "noaa_all_chrono.yaml"),
        load_config(root / "noaa_all_chrono_recent.yaml"),
    )
    assert (live.data.train_frac, live.data.val_frac) == (0.78, 0.12)
    assert (new.data.train_frac, new.data.val_frac) == (0.90, 0.06) and new.data.split == "chrono"
    assert new.run_name == "goes_all_chrono_recent" and new.run_name != live.run_name
    a, b = live.to_dict(), new.to_dict()
    for cfg in (a, b):
        cfg.pop("run_name")
        cfg["data"].pop("train_frac")
        cfg["data"].pop("val_frac")
    assert a == b  # nothing else changed: the comparison is about the split and nothing more


def test_compare_stacks_labels_the_interval_with_its_confidence_level(tmp_path, capsys):
    t, y, z = _scores(600)
    cur = _run_dir(tmp_path, "cur", 1 / (1 + np.exp(-z)), y, t)
    cand = _run_dir(tmp_path, "cand", 1 / (1 + np.exp(-z)), y, t)
    compare_stacks.main(
        [str(cur), str(cand), "--datasets", "goes18_test", "--bootstrap", "50", "--alpha", "0.025"]
    )
    assert "97.5% interval" in capsys.readouterr().out
    compare_stacks.main([str(cur), str(cand), "--datasets", "goes18_test", "--bootstrap", "50"])
    assert "95% interval" in capsys.readouterr().out
