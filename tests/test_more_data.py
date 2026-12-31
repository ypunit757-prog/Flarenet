"""More training history: training-only sources, per-satellite flux scales, and the GOES-15 feasibility check."""

from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from flarenet import orchestration as orch
from flarenet.core.config import SourceSpec, load_config
from flarenet.sources.base import SourceUnavailable, make_source

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import legacy_check as LC  # noqa: E402
from conftest import tiny_cfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------ train_only
def test_train_only_needs_the_train_role():
    cfg = tiny_cfg(Path("/tmp/x"), [SourceSpec(name="a", params={"n_days": 20})])
    cfg.sources.append(SourceSpec(name="b", role="eval", train_only=True, params={"n_days": 20}))
    with pytest.raises(ValueError, match="train_only needs role 'train'"):
        cfg.validate()


def test_a_train_only_source_trains_everywhere_and_is_never_held_out(tmp_path):
    cfg = tiny_cfg(tmp_path, [SourceSpec(name="a", params={"n_days": 40}),
                              SourceSpec(name="more", train_only=True, params={"n_days": 30})])  # fmt: skip
    cfg.data.split, cfg.data.train_frac, cfg.data.val_frac = "chrono", 0.6, 0.2
    cfg.validate()
    ctx = orch.run_features(cfg)
    sp, win = ctx.state["splits"], ctx.state["windows"]
    assert set(sp["test"]) == {"a"}  # nothing of the extra source is held out for testing
    n_more = len(win["more"])
    in_train = int((np.asarray(sp["train"].source_names)[sp["train"].source_idx] == "more").sum())
    in_val = int((np.asarray(sp["val"].source_names)[sp["val"].source_idx] == "more").sum())
    assert in_train == n_more > 0 and in_val == 0
    # the windows of the ordinary source are cut exactly as without the extra source
    solo = tiny_cfg(tmp_path / "solo", [SourceSpec(name="a", params={"n_days": 40})])
    solo.data.split, solo.data.train_frac, solo.data.val_frac = "chrono", 0.6, 0.2
    solo.validate()
    sp0 = orch.run_features(solo).state["splits"]
    assert len(sp["val"]) == len(sp0["val"]) and len(sp["test"]["a"]) == len(sp0["test"]["a"])
    assert len(sp["train"]) == len(sp0["train"]) + n_more


def test_the_shipped_more_data_config_cannot_run_unscaled(tmp_path):
    cfg = load_config(ROOT / "configs" / "noaa_all_chrono_more.yaml")
    more = cfg.source("goes15_more")
    assert more.train_only and more.role == "train" and cfg.run_name == "goes_all_chrono_more"
    assert more.params["soft_scale"] is None and more.params["hard_scale"] is None
    with pytest.raises(SourceUnavailable, match="not on the GOES-R scale"):
        make_source(more).fetch()  # refuses before touching the network
    live = load_config(ROOT / "configs" / "noaa_all_chrono.yaml")
    for name in (
        "goes16_all",
        "goes18_test",
    ):  # the validation and test periods are those of the live model
        assert cfg.source(name) == live.source(name)
    assert (cfg.data, cfg.training) == (live.data, live.training)


# ---------------------------------------------------------------------------------------------- scales
def test_flux_scales_put_an_older_satellite_on_the_goes_r_scale(tmp_path, goes_files):
    d, *_ = goes_files
    local = tmp_path / "dl"
    local.mkdir()
    for f in sorted(d.glob("*.nc"))[:2]:
        shutil.copy(f, local / f.name.replace("_g16_", "_g15_"))
    base = {
        "satellite": 15,
        "start": "2024-05-01",
        "end": "2024-05-02",
        "local_dir": str(local),
        "offline": True,
    }
    one = make_source(
        SourceSpec(
            name="n", kind="nasa_goes_ncei", params={**base, "soft_scale": 1.0, "hard_scale": 1.0}
        )
    ).fetch()
    two = make_source(
        SourceSpec(
            name="n", kind="nasa_goes_ncei", params={**base, "soft_scale": 2.0, "hard_scale": 3.0}
        )
    ).fetch()
    assert np.allclose(two.channels["sxr"].values, 2.0 * one.channels["sxr"].values, equal_nan=True)
    assert np.allclose(two.channels["hxr"].values, 3.0 * one.channels["hxr"].values, equal_nan=True)
    with pytest.raises(SourceUnavailable, match="not on the GOES-R scale"):
        make_source(
            SourceSpec(name="n", kind="nasa_goes_ncei", params={**base, "soft_scale": 1.0})
        ).fetch()
    # GOES-R needs no factor; the cache key changes with the factor, so scaled and unscaled data are never mixed
    s16 = make_source(SourceSpec(name="n", kind="nasa_goes_ncei", params={**base, "satellite": 16}))
    assert s16.params.soft_scale is None
    a = make_source(
        SourceSpec(
            name="n", kind="nasa_goes_ncei", params={**base, "soft_scale": 1.0, "hard_scale": 1.0}
        )
    )
    b = make_source(
        SourceSpec(
            name="n", kind="nasa_goes_ncei", params={**base, "soft_scale": 1.0, "hard_scale": 1.34}
        )
    )
    assert a.fingerprint() != b.fingerprint()


# ------------------------------------------------------------------------------------- legacy_check.py
def _listing(*names):
    return list(names)


def test_discover_finds_year_month_day_layout_and_the_flat_ones():
    root = "https://x/goes15/xrsf-l2-avg1m_science/"
    tree = {
        root: ["2010/", "2014/", "2019/", "readme.txt"],
        root + "2014/": ["01/", "02/"],
        root + "2014/01/": [
            "sci_xrsf-l2-avg1m_g15_d20140101_v2-2-0.nc",
            "sci_xrsf-l2-avg1m_g15_d20140102_v2-2-0.nc",
        ],
    }
    t, note = LC.discover(root, tree.__getitem__)
    assert t == root + "{yyyy}/{mm}/" and "d20140101" in note
    tree[root + "2014/"] = ["sci_xrsf-l2-avg1m_g15_d20140101_v2-2-0.nc"]
    assert LC.discover(root, tree.__getitem__)[0] == root + "{yyyy}/"
    flat = {root: ["sci_xrsf-l2-avg1m_g15_d20140101_v2-2-0.nc"]}
    assert LC.discover(root, flat.__getitem__)[0] == root
    only_years = {
        root: ["2014/"],
        root + "2014/": ["sci_xrsf-l2-avg1m_g15_y2014_v2-2-0.nc"],
    }  # yearly files only
    t, note = LC.discover(root, only_years.__getitem__)
    assert t is None and "no daily files" in note and "y2014" in note


def _minutes(n=3000, hard_ratio=1.34, soft_ratio=1.0, seed=0, vary=1.0):
    """GOES-16 and GOES-15 minutes whose ratio is the given constant, over quiet to M/X flux levels."""
    rng = np.random.default_rng(seed)
    t = 1.5e9 + 60.0 * np.arange(n)
    soft16 = 10 ** rng.uniform(-8, -4.5, n)
    hard16 = soft16 * 0.1
    noise = lambda: np.exp(rng.normal(0, 0.03, n))  # noqa: E731
    soft15 = soft16 / soft_ratio * noise()
    hard15 = hard16 / (hard_ratio * np.where(soft16 > 1e-5, vary, 1.0)) * noise()
    return (t, soft15, hard15), (t, soft16, hard16)


def test_the_measured_factors_recover_the_true_ratio_and_say_ready():
    legacy, ref = _minutes()
    d = LC.paired_minutes(legacy, ref)
    table = LC.ratio_table(d)
    assert [r["bin"] for r in table] == list(LC.BIN_NAMES) and sum(
        r["minutes"] for r in table
    ) == len(d)
    got = LC.suggest(d, table)
    assert got["ready"] and not got["reasons"]
    assert got["soft_scale"] == pytest.approx(1.0, abs=0.02) and got["hard_scale"] == pytest.approx(
        1.34, abs=0.02
    )


def test_one_factor_is_refused_when_the_ratio_depends_on_the_flux_level():
    legacy, ref = _minutes(vary=1.4)  # the short channel disagrees 40 % more during M/X flares only
    d = LC.paired_minutes(legacy, ref)
    got = LC.suggest(d, LC.ratio_table(d))
    assert not got["ready"] and any("short channel ratio differs" in r for r in got["reasons"])


def test_an_implausible_or_unmeasurable_factor_is_refused():
    legacy, ref = _minutes(
        soft_ratio=1.6
    )  # the long channel is the one flare classes are defined on
    d = LC.paired_minutes(legacy, ref)
    assert any("long channel factor" in r for r in LC.suggest(d, LC.ratio_table(d))["reasons"])
    legacy, ref = _minutes(n=60)
    d = LC.paired_minutes(legacy, ref)
    got = LC.suggest(d, LC.ratio_table(d))
    assert not got["ready"] and "matched minutes" in got["reasons"][0] and "soft_scale" not in got
    nan = LC.paired_minutes(
        (legacy[0], legacy[1] * np.nan, legacy[2]), ref
    )  # missing values drop out
    assert len(nan) == 0


def test_flare_counts_by_year_and_period():
    t = pd.to_datetime(
        ["2012-03-07", "2012-03-08", "2015-01-01", "2018-05-05", "2020-01-01", "2012-04-01"],
        utc=True,
    )
    fl = pd.DataFrame({"t_peak": t, "cls": ["X", "M", "M", "M", "C", "C"]})
    per_year, tot = LC.flare_counts(fl, "2011-01-01", "2017-02-06")
    assert per_year["M/X flares"].to_dict() == {2012: 2, 2015: 1, 2018: 1}
    assert (
        tot.loc["extra period (GOES-15)", "M/X flares"] == 3
        and tot.loc["live training period", "M/X flares"] == 1
    )


def test_derive_config_writes_a_config_that_loads_and_carries_the_measurements(tmp_path):
    out = LC.derive_config(ROOT / "configs" / "noaa_all_chrono_more.yaml", tmp_path / "x" / "c.yaml",
                           "https://x/goes{sat}/{yyyy}/{mm}/", 1.0123456, 1.3412)  # fmt: skip
    cfg = load_config(out)
    cfg.validate()
    p = cfg.source("goes15_more").params
    assert (p["base_url"], p["soft_scale"], p["hard_scale"]) == (
        "https://x/goes{sat}/{yyyy}/{mm}/",
        1.0123,
        1.3412,
    )
    assert p["drop_hard"] is False
    assert (
        isinstance(p["start"], str)
        and p["start"] == "2011-01-01"
        and cfg.source("goes15_more").train_only
    )
    assert yaml.safe_load(out.read_text())["run_name"] == "goes_all_chrono_more"
    dropped = load_config(
        LC.derive_config(
            ROOT / "configs" / "noaa_all_chrono_more.yaml", tmp_path / "d.yaml", "u/{sat}", 1.077
        )
    )
    q = dropped.source("goes15_more").params
    assert q["drop_hard"] is True and q["hard_scale"] is None and q["soft_scale"] == 1.077
    with pytest.raises(KeyError):
        LC.derive_config(
            ROOT / "configs" / "noaa_all_chrono_more.yaml",
            tmp_path / "y.yaml",
            "u",
            1,
            1,
            source="nope",
        )


def test_the_measured_case_from_the_real_archive_is_ready_only_without_the_short_channel():
    """GOES-15 against GOES-16 on 14 days of September 2017: the long channel is a constant 1.07-1.09, the short channel is
    1.34 times plus an offset (ratio 8 at quiet Sun, 1.4 in M/X flares)."""
    rng = np.random.default_rng(3)
    n = 6000
    t = 1.5e9 + 60.0 * np.arange(n)
    soft16 = 10 ** rng.uniform(-8, -4.5, n)
    hard16 = 0.12 * soft16 + 4.3e-8
    soft15 = (soft16 / 1.077) * np.exp(rng.normal(0, 0.02, n))
    hard15 = (0.12 * soft16 / 1.34) * np.exp(rng.normal(0, 0.05, n))
    d = LC.paired_minutes((t, soft15, hard15), (t, soft16, hard16))
    table = LC.ratio_table(d)
    scale = LC.suggest(d, table)
    assert not scale["ready"] and any("short channel ratio differs" in r for r in scale["reasons"])
    drop = LC.suggest(d, table, channels=("soft",))
    assert drop["ready"] and drop["soft_scale"] == pytest.approx(1.077, abs=0.02)
    assert drop["hard_bin_spread"] > LC.CONSISTENT  # still measured and reported
    flat = LC.suggest(
        *(lambda x: (x, LC.ratio_table(x)))(LC.paired_minutes(*_minutes())), channels=("soft",)
    )
    assert flat["ready"]


def test_drop_hard_leaves_only_the_long_channel_and_needs_no_short_channel_factor(
    tmp_path, goes_files
):
    d, *_ = goes_files
    local = tmp_path / "dl"
    local.mkdir()
    for f in sorted(d.glob("*.nc"))[:2]:
        shutil.copy(f, local / f.name.replace("_g16_", "_g15_"))
    base = {
        "satellite": 15,
        "start": "2024-05-01",
        "end": "2024-05-02",
        "local_dir": str(local),
        "offline": True,
    }
    kept = make_source(
        SourceSpec(
            name="n", kind="nasa_goes_ncei", params={**base, "soft_scale": 1.08, "hard_scale": 1.3}
        )
    ).fetch()
    assert "hxr" in kept.channels
    raw = make_source(
        SourceSpec(
            name="n", kind="nasa_goes_ncei", params={**base, "soft_scale": 1.08, "drop_hard": True}
        )
    ).fetch()
    assert list(raw.channels) == ["sxr"]
    assert np.allclose(raw.channels["sxr"].values, kept.channels["sxr"].values, equal_nan=True)
    with pytest.raises(SourceUnavailable, match="drop_hard"):
        make_source(
            SourceSpec(name="n", kind="nasa_goes_ncei", params={**base, "drop_hard": True})
        ).fetch()  # still needs the long channel factor


def test_compare_stacks_says_so_when_a_run_has_not_happened_yet(tmp_path, capsys):
    import compare_stacks

    code = compare_stacks.main([str(tmp_path), str(tmp_path / "no_such_run")])
    assert (
        code == 2
        and "does not exist" in capsys.readouterr().out
        and not (tmp_path / "no_such_run").exists()
    )


def test_the_script_writes_the_report_and_stops_when_the_archive_cannot_be_read(
    tmp_path, monkeypatch, capsys
):
    def boom(url):
        raise SourceUnavailable("HTTP 403 for " + url)

    monkeypatch.setattr(LC, "entries", boom)
    out = tmp_path / "lc"
    assert LC.main(["-c", str(ROOT / "configs" / "noaa_all_chrono.yaml"), "--out", str(out)]) == 2
    assert "cannot read the archive listing" in capsys.readouterr().out
    assert "403" in (out / "legacy_check.json").read_text()
    assert not (out / "noaa_all_chrono_more.yaml").exists()
    assert dt.date.fromisoformat(LC.PERIOD_END) < dt.date(
        2017, 3, 1
    )  # the extra years end before GOES-16 training starts


def test_the_runner_script_is_a_safe_challenger():
    text = (ROOT / "scripts" / "try_more_data.sh").read_text()
    assert "legacy_check.py" in text and "--live-compatible" in text and "--install" not in text
    assert "ALPHA=0.0125" in text and "CUR=runs/goes_all_chrono_gbm_live" in text
    assert (
        "--checkpoint models/flarenet.pt" in text
    )  # only mentioned as the way to make the live run folder
    assert text.count("models/") >= 1 and "cp " not in text and "mv " not in text


# ------------------------------------------------------------------- the script, against a local copy of the archive
def _serve(root: Path):
    import functools
    import http.server
    import threading

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):  # noqa: D401
            pass

    srv = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Quiet, directory=str(root))
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _write_day(folder: Path, sat: int, day: str, soft, hard, version="v2-2-1"):
    from conftest import write_goes_netcdf

    t0 = pd.Timestamp(day, tz="UTC").timestamp()
    folder.mkdir(parents=True, exist_ok=True)
    return write_goes_netcdf(folder / f"sci_xrsf-l2-avg1m_g{sat}_d{day.replace('-', '')}_{version}.nc",
                             t0 + 60.0 * np.arange(len(soft)), soft, hard)  # fmt: skip


def test_the_script_end_to_end_on_a_local_copy_of_the_archive(tmp_path):
    rng = np.random.default_rng(5)
    www, g16 = tmp_path / "www", tmp_path / "g16"
    arch = www / "goes15" / "xrsf-l2-avg1m_science"
    for day in ("2011-01-01", "2014-05-12", "2017-02-06"):  # the availability probes
        _write_day(arch / day[:4] / day[5:7], 15, day, np.full(5, 1e-6), np.full(5, 1e-7))
    for k in range(
        3
    ):  # three overlap days: GOES-16 on its scale, GOES-15 as measured in the real archive
        day = f"2017-09-0{k + 1}"
        soft16 = 10 ** rng.uniform(-8, -4.5, 1440)
        hard16 = 0.12 * soft16 + 4.3e-8
        soft15 = soft16 / 1.077 * np.exp(rng.normal(0, 0.02, 1440))
        hard15 = 0.12 * soft16 / 1.34 * np.exp(rng.normal(0, 0.05, 1440))
        _write_day(g16, 16, day, soft16, hard16, "v2-2-0")
        _write_day(arch / "2017" / "09", 15, day, soft15, hard15)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({
        "run_name": "t", "paths": {"data_dir": str(tmp_path / "data"), "runs_dir": str(tmp_path / "runs")},
        "sources": [{"name": "goes16_all", "kind": "nasa_goes_ncei", "role": "train",
                     "params": {"satellite": 16, "start": "2017-03-01", "end": "2017-03-02", "local_dir": str(g16)}}],
    }))  # fmt: skip
    srv, url = _serve(www)
    try:
        args = ["-c", str(cfg), "--root", f"{url}/goes15/xrsf-l2-avg1m_science/", "--days", "3",
                "--overlap-start", "2017-09-01", "--local-dir", str(tmp_path / "dl15")]  # fmt: skip
        assert LC.main([*args, "--out", str(tmp_path / "drop")]) == 0
        rep = json.loads((tmp_path / "drop" / "legacy_check.json").read_text())
        assert (
            rep["ready"]
            and rep["short_channel"] == "drop"
            and rep["soft_scale"] == pytest.approx(1.077, abs=0.02)
        )
        assert rep["base_url"] == f"{url}/goes{{sat}}/xrsf-l2-avg1m_science/{{yyyy}}/{{mm}}/"
        derived = load_config(tmp_path / "drop" / "noaa_all_chrono_more.yaml")
        p = derived.source("goes15_more").params
        assert (
            p["drop_hard"] is True
            and p["hard_scale"] is None
            and p["soft_scale"] == pytest.approx(1.077, abs=0.02)
        )
        # asking for one factor for the short channel too is refused, because the measurement does not support it
        assert LC.main([*args, "--out", str(tmp_path / "scale"), "--short-channel", "scale"]) == 3
        rep = json.loads((tmp_path / "scale" / "legacy_check.json").read_text())
        assert not rep["ready"] and any("short channel ratio differs" in r for r in rep["reasons"])
        assert not (tmp_path / "scale" / "noaa_all_chrono_more.yaml").exists()
    finally:
        srv.shutdown()


def test_an_older_satellite_without_a_short_channel_trains_next_to_goes_r_in_the_real_pipeline(
    tmp_path, goes_files
):
    d, *_ = goes_files
    old = tmp_path / "g15"
    old.mkdir()
    for f in sorted(d.glob("*.nc"))[:10]:
        shutil.copy(f, old / f.name.replace("_g16_", "_g15_"))
    specs = [
        SourceSpec(name="old", kind="nasa_goes_ncei", train_only=True, params={
            "satellite": 15, "start": "2024-05-01", "end": "2024-05-10", "local_dir": str(old), "offline": True,
            "soft_scale": 1.08, "drop_hard": True}),
        SourceSpec(name="new", kind="nasa_goes_ncei", params={
            "satellite": 16, "start": "2024-05-01", "end": "2024-05-20", "local_dir": str(d), "offline": True}),
    ]  # fmt: skip
    cfg = tiny_cfg(tmp_path, specs)
    cfg.data.split, cfg.data.train_frac, cfg.data.val_frac = "chrono", 0.6, 0.2
    cfg.validate()
    ctx = orch.run_features(cfg)
    b = ctx.state["bundles"]
    assert b["old"].meta["hxr_substituted"] is True and b["new"].meta["hxr_substituted"] is False
    sp = ctx.state["splits"]
    assert (
        set(sp["test"]) == {"new"} and sp["train"].X.shape[1] == sp["val"].X.shape[1]
    )  # the same channels everywhere
    names = np.asarray(sp["train"].source_names)[sp["train"].source_idx]
    assert (names == "old").sum() == len(ctx.state["windows"]["old"]) > 0
