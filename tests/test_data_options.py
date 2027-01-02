"""scripts/data_options_check.py: the probe of other data (EUVS, AIA, SUVI) reads listings, names and files correctly.

No test touches the network: listings come from small fake pages, downloads are copies of files written here.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from conftest import J2000_UNIX, write_goes_days

from flarenet.sources.base import SourceUnavailable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import data_options_check as DOC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DAY0 = pd.Timestamp("2024-05-08", tz="UTC").timestamp()


# ---------------------------------------------------------------------------------------------- listings
def page(rows) -> str:
    """An Apache table index like NGDC's: a sort header, a parent link, then (name, size) rows."""
    head = (
        '<tr><th><a href="?C=N;O=D">Name</a></th><th><a href="?C=M;O=A">Last modified</a></th></tr>'
    )
    parent = '<tr><td><a href="/platforms/solar/">Parent Directory</a></td><td>&nbsp;</td></tr>'
    body = "".join(
        f'<tr><td><a href="{n}">{n}</a></td><td align="right">2025-06-11 05:45  </td><td align="right">{s}</td></tr>\n'
        for n, s in rows
    )
    return f"<html><body><table>{head}{parent}{body}</table></body></html>"


def test_a_listing_gives_names_sizes_and_folders_and_skips_sort_and_parent_links():
    got = DOC.parse_listing(
        page([("2023/", "-"), ("sci_euvs_a.nc", "109M"), ("b.fits", "1.5K"), ("c.nc", "512")])
    )
    assert [(e["name"], e["dir"], e["size"]) for e in got] == [
        ("2023/", True, None),
        ("sci_euvs_a.nc", False, 109 * 1024**2),
        ("b.fits", False, int(1.5 * 1024)),
        ("c.nc", False, 512),
    ]


def test_a_preformatted_listing_is_read_too():
    html = '<pre><a href="x.fits">x.fits</a>            11-Jun-2025 05:45  2.1M\n<a href="H0100/">H0100/</a>  11-Jun-2025 05:45    -\n</pre>'
    assert [(e["name"], e["size"]) for e in DOC.parse_listing(html)] == [
        ("x.fits", int(2.1 * 1024**2)),
        ("H0100/", None),
    ]


def test_human_sizes():
    assert DOC.human(None) == "?" and DOC.human(512) == "512 B"
    assert DOC.human(1536) == "1.5 KB" and DOC.human(3 * 1024**3) == "3.0 GB"


# ------------------------------------------------------------------------------------------------- walk
def fake_tree(pages: dict):
    def get(url):
        if url not in pages:
            raise SourceUnavailable(f"HTTP 404 for {url}")
        return DOC.parse_listing(pages[url])

    return get


def test_descend_follows_the_date_folders_and_stops_at_the_first_files():
    r = "http://x/"
    get = fake_tree({
        r: page([("2024/", "-"), ("image_times", "1K")]),
        r + "2024/": page([("05/", "-")]),
        r + "2024/05/": page([("10/", "-")]),
        r + "2024/05/10/": page([("a.fits", "1M"), ("b.fits", "1M")]),
    })  # fmt: skip
    res = DOC.descend(r, ["2024/", "05/", "10/", "H1200/"], DOC.FITS_FILE, get)
    assert res["ok"] and res["url"] == r + "2024/05/10/" and res["trail"] == ["2024/", "05/", "10/"]
    assert [f["name"] for f in res["files"]] == ["a.fits", "b.fits"]


def test_descend_reports_the_layout_it_saw_when_a_folder_is_missing():
    r = "http://x/"
    get = fake_tree({r: page([("nrt/", "-"), ("README.html", "2K")])})
    res = DOC.descend(r, ["2024/", "05/"], DOC.FITS_FILE, get)
    assert not res["ok"] and res["url"] == r and res["seen"] == ["nrt/", "README.html"]


def test_descend_lets_an_unreachable_folder_raise():
    get = fake_tree({})
    with pytest.raises(SourceUnavailable, match="404"):
        DOC.descend("http://x/", ["2024/"], DOC.FITS_FILE, get)


# ------------------------------------------------------------------------------------------------- EUVS
def test_euvs_file_names_give_satellite_kind_and_days():
    y = DOC.euvs_record("sci_euvs-l2-avg1m_g16_y2018_v1-0-4.nc", 40 * 1024**2, "u")
    assert (y["sat"], y["kind"], y["start"], y["end"], y["version"]) == (16, "year", date(2018, 1, 1), date(2018, 12, 31), "1-0-4")  # fmt: skip
    s = DOC.euvs_record("sci_euvs-l2-avg1m_g18_s20220909_e20250608_v1-0-6.nc")
    assert (s["kind"], s["start"], s["end"]) == ("span", date(2022, 9, 9), date(2025, 6, 8))
    d = DOC.euvs_record("2025/sci_euvs-l2-avg1m_g18_d20250609_v1-0-6.nc")
    assert (d["kind"], d["start"], d["end"]) == ("day", date(2025, 6, 9), date(2025, 6, 9))
    assert DOC.euvs_record("readme.txt") is None
    assert DOC.euvs_record("sci_euvs-l2-avg1m_g18_hires_v1.nc") is None


def euvs_pages(sat: int, full: bool = False) -> dict:
    """``full`` adds the yearly files of 2025 and 2026 that the real archive showed on 2027-01-02."""
    root = DOC.EUVS_ROOT.format(sat=sat)
    if (
        sat == 18
    ):  # the layout seen in the search results: one span file, yearly files, a folder of the newest year
        rows = [("2025/", "-"), ("sci_euvs-l2-avg1m_g18_s20220909_e20250608_v1-0-6.nc", "109M"),
                ("sci_euvs-l2-avg1m_g18_y2022_v1-0-6.nc", "12M"), ("sci_euvs-l2-avg1m_g18_y2023_v1-0-6.nc", "40M"),
                ("sci_euvs-l2-avg1m_g18_y2024_v1-0-6.nc", "41M")]  # fmt: skip
        if full:
            rows += [
                ("sci_euvs-l2-avg1m_g18_y2025_v1-0-7.nc", "40M"),
                ("sci_euvs-l2-avg1m_g18_y2026_v1-0-7.nc", "30M"),
            ]
        return {
            root: page(rows),
            root + "2025/": page([(f"sci_euvs-l2-avg1m_g18_d202506{d:02d}_v1-0-6.nc", "120K") for d in (9, 10, 11)]),
        }  # fmt: skip
    years = range(2017, 2024) if sat == 16 else range(2018, 2023)
    return {root: page([(f"sci_euvs-l2-avg1m_g{sat}_y{y}_v1-0-4.nc", "35M") for y in years])}


def test_euvs_files_include_the_newest_year_folder():
    get = fake_tree({**euvs_pages(18)})
    recs = DOC.euvs_files(18, lambda u: get(u))
    assert len(recs) == 7 and max(r["end"] for r in recs) == date(2025, 6, 11)
    assert {r["kind"] for r in recs} == {"span", "year", "day"}
    assert all(r["url"].startswith(DOC.EUVS_ROOT.format(sat=18)) for r in recs)


def test_coverage_says_how_much_of_a_period_the_files_are_named_for():
    recs = DOC.euvs_files(18, fake_tree(euvs_pages(18)))
    cov = DOC.coverage(recs, date(2025, 4, 8), date(2026, 9, 30))
    # 2025-04-08 to 2025-06-11 are named (span file to 06-08, then three day files): 65 days of 541
    assert (cov["days"], cov["covered"], cov["last_day"]) == (541, 65, "2025-06-11")
    assert cov["fraction"] == pytest.approx(65 / 541)
    assert DOC.coverage([], date(2025, 4, 8), date(2025, 4, 9)) == {"days": 2, "covered": 0, "fraction": 0.0, "last_day": None}  # fmt: skip


def test_the_sample_is_the_smallest_file_that_covers_the_day_within_the_limit():
    recs = DOC.euvs_files(18, fake_tree(euvs_pages(18)))
    f = DOC.pick_sample(recs, 18, date(2023, 3, 1), 200 * 1024**2)
    assert f["name"].endswith("y2023_v1-0-6.nc")  # 40M, not the 109M span file
    assert (
        DOC.pick_sample(recs, 18, date(2023, 3, 1), 30 * 1024**2) is None
    )  # nothing that small covers that day
    assert (
        DOC.pick_sample(recs, 16, date(2023, 3, 1), 10**9) is None
    )  # no GOES-16 files in this list


def write_euvs_year(path: Path, t, seed: int = 0):
    """A yearly-file look-alike: one line that responds to flares, one that is noise, a flag, a 2-D spectrum, slow drift."""
    import netCDF4

    rng = np.random.default_rng(seed)
    flare = xrs_series(t)
    drift = 1 + 0.02 * np.sin(2 * np.pi * (t - t[0]) / (3 * 86400))
    lines = {
        "irradiance_304": 1e-3 * drift * (1 + 0.05 * (flare >= 1e-5)) * (1 + 0.004 * rng.standard_normal(len(t))),
        "irradiance_256": 2e-3 * drift * (1 + 0.004 * rng.standard_normal(len(t))),
        "irradiance_284": np.full(len(t), np.nan),  # a line with no valid data at all
    }  # fmt: skip
    with netCDF4.Dataset(str(path), "w") as ds:
        ds.createDimension("time", len(t))
        ds.createDimension("wavelength", 4)
        tv = ds.createVariable("time", "f8", ("time",))
        tv.units = "seconds since 2000-01-01 12:00:00"
        tv[:] = t - J2000_UNIX
        for name, vals in lines.items():
            v = ds.createVariable(name, "f8", ("time",), fill_value=-9999.0)
            v.units, v.long_name = "W m-2", f"line {name}"
            v[:] = np.where(np.isfinite(vals), vals, -9999.0)
        ds.createVariable("irradiance_304_flag", "i4", ("time",))[:] = 0
        ds.createVariable("irradiance_304_num", "i4", ("time",))[:] = 1
        ds.createVariable("spectrum", "f8", ("time", "wavelength"))[:] = 1.0
    return path


def xrs_series(t):
    """X-ray long channel: quiet at 5e-7, six flat 20-minute M-class flares a day (hours 3, 7, 11, 15, 19, 22)."""
    x = np.full(len(t), 5e-7)
    minute = (np.asarray(t) % 86400 / 60).astype(int)  # minute of the UTC day
    for hour in (3, 7, 11, 15, 19, 22):
        x[(minute >= hour * 60) & (minute < hour * 60 + 20)] = 2e-5
    return x


def test_peaks_are_one_per_flare_whatever_the_shape():
    x = pd.Series(np.full(300, 1e-6), index=np.arange(300))
    x.iloc[50:70] = 2e-5  # a flat top: its first minute is the peak
    x.iloc[150] = 3e-5  # a smaller one 10 minutes before a bigger one: not a peak
    x.iloc[160] = 5e-5
    x.iloc[250] = 5e-6  # below M class
    x.iloc[200:210] = np.nan  # a gap changes nothing
    assert DOC.flare_peaks(x) == [50, 160]
    assert DOC.flare_peaks(pd.Series(dtype=float)) == []


def test_a_euvs_file_is_read_and_its_response_around_flare_peaks_is_measured(tmp_path):
    t = DAY0 + np.arange(3 * 1440) * 60.0
    path = write_euvs_year(tmp_path / "sci_euvs-l2-avg1m_g18_y2024_v1-0-6.nc", t)
    tt, data, flags, info = DOC.read_euvs(path)
    assert np.allclose(tt, t) and {v["name"] for v in info} >= {
        "time",
        "spectrum",
        "irradiance_304_flag",
    }
    assert set(data) == {
        "irradiance_304",
        "irradiance_256",
        "irradiance_284",
    }  # 1-D floats only; the integer flag and count are not
    assert set(flags) == {"irradiance_304_flag"} and flags["irradiance_304_flag"].tolist()[:3] == [
        0,
        0,
        0,
    ]
    assert DOC.candidate_vars(data) == ["irradiance_304", "irradiance_256", "irradiance_284"]
    x = xrs_series(t)
    rows = {r["variable"]: r for r in DOC.euv_vs_xrs(tt, data, t, x)}
    hot, quiet, empty = rows["irradiance_304"], rows["irradiance_256"], rows["irradiance_284"]
    assert hot["n_events"] == 18 and hot["n_control"] >= 30
    assert (
        hot["resp_median"] == pytest.approx(0.06, abs=0.02) and hot["resp_median"] > hot["ctrl_p90"]
    )
    assert (
        hot["above"] == 1.0 and hot["n_above"] == 18 and hot["p_above"] < 1e-15 and hot["rho"] > 0.3
    )
    assert (
        quiet["p_above"] > 0.01 and abs(quiet["rho"]) < 0.1
    )  # noise only: 18 peaks, about 10 % above by chance
    assert empty["valid_frac"] == 0.0 and empty["matched"] == 0 and "rho" not in empty
    assert DOC.reading(hot).startswith(
        "rises around M/X flare peaks; partly related to the X-ray flux"
    )
    assert not DOC.reading(quiet).startswith("rises")
    assert DOC.reading(empty) == "too few matched minutes"
    assert DOC.euv_vs_xrs(tt, data, t, x) == DOC.euv_vs_xrs(
        tt, data, t, x
    )  # the control times are drawn with a fixed seed


def test_the_real_variable_names_of_the_2024_file_are_all_recognised():
    names = ["irr_256", "irr_284", "irr_304", "irr_1175", "irr_1216", "irr_1335", "irr_1405", "MgII_EXIS", "MgII_standard",
             "irr_256_flag", "irr_304_flag_excluded", "irr_304_num", "MgII_flag", "MgII_num", "EUVS_C_active_channel", "au_factor",
             "geocorona_flag", "irr_284_1nm", "irr_304_1nm", "irr_1216_1nm", "yaw_flip_flag", "model_case_flag"]  # fmt: skip
    data = {n: np.zeros(3) for n in names}
    got = DOC.candidate_vars(data)
    assert got == ["irr_256", "irr_284", "irr_304", "irr_1175", "irr_1216", "irr_1335", "irr_1405", "MgII_EXIS", "MgII_standard",
                   "irr_284_1nm", "irr_304_1nm", "irr_1216_1nm"]  # fmt: skip


def test_a_week_without_flares_is_said_to_have_too_few_peaks_rather_than_read():
    t = DAY0 + np.arange(3 * 1440) * 60.0
    v = 1e-3 * (1 + 0.004 * np.random.default_rng(1).standard_normal(len(t)))
    (row,) = DOC.euv_vs_xrs(t, {"irradiance_304": v}, t, np.full(len(t), 5e-7))
    assert (
        row["n_events"] == 0 and "above" not in row and "rho" not in row
    )  # constant X-ray flux: no correlation exists
    assert DOC.reading(row) == "only 0 M/X flare peaks with data: too few to read a response; the X-ray flux does not vary in this sample"  # fmt: skip


def test_an_all_active_week_can_still_be_read():
    """The May 2024 sample never fell below C class: there is no 'quiet' set, only flare peaks and times away from them."""
    t = DAY0 + np.arange(3 * 1440) * 60.0
    x = xrs_series(t)
    x[x < 1e-5] = 4e-6  # a C-class background all day
    v = (
        1e-3
        * (1 + 0.004 * np.random.default_rng(2).standard_normal(len(t)))
        * (1 + 0.05 * (x >= 1e-5))
    )
    (row,) = DOC.euv_vs_xrs(t, {"irr_304": v}, t, x)
    assert row["n_events"] == 18 and row["above"] == 1.0


def test_the_reading_words():
    r = {
        "matched": 5000,
        "rho": 0.85,
        "n_events": 20,
        "above": 0.9,
        "p_above": 1e-12,
        "resp_median": 0.05,
        "ctrl_p90": 0.01,
    }
    assert (
        DOC.reading(r)
        == "rises around M/X flare peaks; moves with the X-ray flux (mostly the flares XRS already shows)"
    )
    assert DOC.reading({**r, "p_above": 0.03, "rho": 0.5}) == "a weak, uncertain response around M/X flare peaks; partly related to the X-ray flux"  # fmt: skip
    assert DOC.reading({**r, "p_above": 0.005, "resp_median": 0.005}).startswith(
        "a small rise around M/X flare peaks (beats chance, but the median rise is within the quiet-time spread)"
    )  # clear against chance, but not above the control p90: small, not "weak, uncertain"
    assert DOC.reading({**r, "p_above": 0.03, "resp_median": 0.005}).startswith("a weak, uncertain")
    assert DOC.reading({**r, "p_above": 0.4, "rho": 0.1}) == "no clear response around M/X flare peaks; little relation to the X-ray flux"  # fmt: skip
    assert DOC.reading({**r, "n_events": 3}).startswith("only 3 M/X flare peaks with data")
    assert DOC.reading({k: v for k, v in r.items() if k != "above"}).startswith(
        "too few control times"
    )


def test_the_binomial_tail_is_the_chance_of_that_many_peaks_above_by_luck():
    assert DOC.binom_tail(0, 18) == pytest.approx(1.0)
    assert DOC.binom_tail(5, 18) == pytest.approx(
        0.0282, abs=0.0005
    )  # 5 of 18 is a little unusual, not convincing
    assert DOC.binom_tail(18, 18) == pytest.approx(1e-18)
    assert DOC.binom_tail(19, 18) == 0.0


def test_flag_values_are_counted_for_the_lines_that_have_a_flag():
    flags = {"irr_304_flag": np.array([0, 0, 0, 2]), "irr_256_flag": np.array([1, 1, 1, 1])}
    got = DOC.flag_summary(flags, ["irr_304", "irr_1216"], np.ones(4, dtype=bool))
    assert got == {"irr_304": {0: 0.75, 2: 0.25}}  # irr_1216 has no flag variable
    assert DOC.flag_summary(flags, ["irr_304"], np.array([True, True, False, False])) == {
        "irr_304": {0: 1.0}
    }


def test_coverage_is_counted_inside_the_files_not_from_their_names():
    t0 = pd.Timestamp("2025-04-08").timestamp()
    t = t0 + np.arange(5 * 1440) * 60.0  # five days from 2025-04-08
    valid = np.ones(len(t), dtype=bool)
    valid[2 * 1440 + 432 : 3 * 1440] = False  # the third day keeps 30 % of its minutes
    cov = DOC.actual_coverage(t, valid, date(2025, 4, 8), date(2025, 4, 15))
    assert (cov["days"], cov["good_days"], cov["last_good_day"]) == (8, 4, "2025-04-12")
    assert cov["monthly"] == {"2025-04": pytest.approx((1 + 1 + 0.3 + 1 + 1) / 8)}
    empty = DOC.actual_coverage(t, np.zeros(len(t), dtype=bool), date(2025, 4, 8), date(2025, 4, 9))
    assert (empty["good_days"], empty["last_good_day"]) == (0, None)


def test_one_file_per_year_of_the_test_period_is_chosen_within_the_size_limit():
    recs = DOC.euvs_files(18, fake_tree(euvs_pages(18, full=True)))
    got = DOC.coverage_files(recs, 18, date(2025, 4, 8), date(2026, 9, 30), 100 * 1024**2)
    assert [f["name"] for f in got] == [
        "sci_euvs-l2-avg1m_g18_y2025_v1-0-7.nc",
        "sci_euvs-l2-avg1m_g18_y2026_v1-0-7.nc",
    ]
    assert DOC.coverage_files(recs, 18, date(2025, 4, 8), date(2026, 9, 30), 35 * 1024**2)[0]["name"].endswith("y2026_v1-0-7.nc")  # fmt: skip
    assert DOC.coverage_files([], 18, date(2025, 4, 8), date(2026, 9, 30), 10**9) == []


# ---------------------------------------------------------------------------------------------- images
def aia_names(hour: int = 12, waves=(94, 131)) -> list[tuple[str, str]]:
    return [
        (f"AIA20240510_{hour:02d}{m:02d}_{w:04d}.fits", "1.5M")
        for w in waves
        for m in range(0, 60, 2)
    ]


def test_an_image_listing_is_summarised_by_wavelength_and_cadence():
    files = DOC.parse_listing(page(aia_names()))
    s = DOC.image_summary(files)
    assert s["files"] == 60 and s["wavelengths"] == {"0094": 30, "0131": 30}
    assert s["cadence_s"] == 120.0 and s["median_bytes"] == int(1.5 * 1024**2)


def test_volume_is_size_times_images_times_days():
    v = {x["cadence"]: x for x in DOC.volume_lines(2_000_000, 10, "131 A")}
    assert v["every 2 min"]["bytes"] == 2_000_000 * 720 * 10
    assert v["hourly"]["bytes"] == 2_000_000 * 24 * 10 and v["every 10 min"]["per_day"] == 144
    assert DOC.volume_lines(None, 10, "x") == []


def write_fits(path: Path):
    hdr = fits.Header(
        {"DATE-OBS": "2024-05-10T12:00:01.000", "EXPTIME": 2.9, "WAVELNTH": 131, "QUALITY": 0}
    )
    fits.HDUList(
        [fits.PrimaryHDU(), fits.CompImageHDU(np.full((64, 64), 7, dtype="int16"), header=hdr)]
    ).writeto(path)
    return path


def test_a_compressed_fits_image_is_read(tmp_path):
    img = DOC.read_fits_image(write_fits(tmp_path / "a.fits"))
    assert (
        img["shape"] == [64, 64]
        and img["median"] == 7.0
        and img["wavelength"] == 131
        and img["quality"] == 0
    )
    bad = tmp_path / "b.fits"
    fits.HDUList([fits.PrimaryHDU()]).writeto(bad)
    with pytest.raises(SourceUnavailable, match="no two-dimensional image"):
        DOC.read_fits_image(bad)


# ------------------------------------------------------------------------------------------------- main
@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake network: listings of the three archives, downloads that copy files written here, X-ray files already local.

    As on the real server, the AIA year/month/day folders are NOT listed: only the top folder and the hour folders are."""
    (tmp_path / "src").mkdir()
    t24 = DAY0 + np.arange(3 * 1440) * 60.0
    t25 = (
        pd.Timestamp("2025-04-08", tz="UTC").timestamp() + np.arange(5 * 1440) * 60.0
    )  # five days of the test period
    t26 = pd.Timestamp("2026-01-01", tz="UTC").timestamp() + np.arange(2 * 1440) * 60.0
    euvs = {
        y: write_euvs_year(tmp_path / "src" / f"euvs_{y}.nc", tt)
        for y, tt in ((2024, t24), (2025, t25), (2026, t26))
    }
    fts = write_fits(tmp_path / "src" / "aia.fits")
    out = tmp_path / "out"
    x = xrs_series(t24)
    write_goes_days(out / "samples" / "xrs_g18", t24, x, x / 10, satellite=18)
    pages = {**euvs_pages(16), **euvs_pages(17), **euvs_pages(18, full=True)}
    pages |= {
        DOC.AIA_ROOT: page([("nrt/", "-"), ("2024/", "-"), ("README.html", "3K")]),
        DOC.aia_hour_url(date(2024, 5, 10), 12): page(aia_names()),
    }
    suvi = DOC.SUVI_ROOT.format(
        sat=16, wave=131
    )  # GOES-18 SUVI is left out: a 404 must not stop the rest
    pages |= {
        suvi: page([("2024/", "-")]),
        suvi + "2024/": page([("05/", "-")]),
        suvi + "2024/05/": page([("10/", "-")]),
        suvi + "2024/05/10/": page([(f"dr_suvi-l2-ci131_g16_s20240510T{i:02d}0000Z_v1.fits", "3.0M") for i in range(24)]),
    }  # fmt: skip
    monkeypatch.setattr(DOC, "listing", lambda url: fake_tree(pages)(url))
    monkeypatch.setattr(DOC, "preview", lambda url: f"PREVIEW of {url}")

    def fake_download(url, dest, **kw):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        if url.endswith(".fits"):
            src = fts
        else:
            src = euvs[int(re.search(r"_y(\d{4})_", url).group(1))]
        shutil.copy(src, dest)
        return dest

    monkeypatch.setattr(DOC, "download_file", fake_download)
    monkeypatch.chdir(tmp_path)  # anything written outside ``out`` would show up here
    return out


ARGS = [
    "-c",
    str(ROOT / "configs" / "noaa_all_chrono.yaml"),
    "--euvs-sat",
    "18",
    "--start",
    "2024-05-08",
    "--days",
    "3",
]


def test_the_whole_probe_runs_on_a_fake_network_and_writes_only_its_folder(world, capsys, tmp_path):
    before = {p for p in tmp_path.rglob("*")}
    assert DOC.main([*ARGS, "--out", str(world)]) == 0
    text = capsys.readouterr().out
    # EUVS: names, the sample, the response around flare peaks, the flags, the real coverage of the test period
    assert (
        "GOES-18: 9 files" in text
        and "test (GOES-18)" in text
        and "541 of 541 days (100 %)" in text
    )
    assert (
        "cover only 84 % of the training (GOES-16) period" in text
        and "of the test (GOES-18) period" not in text
    )
    assert "sci_euvs-l2-avg1m_g18_y2024_v1-0-6.nc" in text
    assert (
        "M/X flare peaks in the X-ray series (peak of at least 1e-05 W/m2, highest within 30 min either side): 18"
        in text
    )
    assert (
        "rises around M/X flare peaks" in text
        and "chance of that many or more beating it if it did" in text
    )
    assert "irradiance_304_flag" in text and "0: 100.0 %" in text
    assert "X-ray day files found: 3 of 3" in text
    assert "7 of 541 days have at least half of their minutes, last such day 2026-01-02" in text
    assert "2025-04" in text and "2026-09" in text
    # AIA: the hour folder read directly, cadence, volume; SUVI: one satellite found, the other reported
    assert (
        "hour folder https://jsoc1.stanford.edu/data/aia/synoptic/2024/05/10/H1200/  (60 files)"
        in text
    )
    assert (
        "median gap 120.0 s" in text
        and "hourly" in text
        and "every 2 min" in text
        and "image [64, 64]" in text
    )
    assert (
        "GOES-16: https://" in text
        and "GOES-18: cannot read" in text
        and "Summary: euvs ok, aia ok, suvi ok" in text
    )
    rep = json.loads((world / "data_options_check.json").read_text())
    assert rep["euvs"]["test_actual"]["good_days"] == 7 and rep["aia"]["image"]["shape"] == [64, 64]
    assert {r["variable"] for r in rep["euvs"]["flare_response"]} == {
        "irradiance_304",
        "irradiance_256",
        "irradiance_284",
    }
    new = {p for p in tmp_path.rglob("*")} - before
    assert all(world in p.parents or p == world for p in new), [
        str(p) for p in new if world not in p.parents
    ]


def test_the_test_period_note_appears_when_the_newest_files_are_missing(world, monkeypatch, capsys):
    limited = {
        **euvs_pages(16),
        **euvs_pages(17),
        **euvs_pages(18),
    }  # no yearly files of 2025 and 2026
    real = DOC.listing
    monkeypatch.setattr(
        DOC, "listing", lambda url: fake_tree(limited)(url) if url in limited else real(url)
    )
    assert (
        DOC.main([*ARGS, "--only", "euvs", "--out", str(world)]) == 2
    )  # part 4 has no file to read
    text = capsys.readouterr().out
    assert (
        "NOTE: science-quality EUVS names cover only 12 % of the test (GOES-18) period: a challenger could not be judged"
        in text
    )
    assert "no file within the size limit" in text


def test_the_coverage_download_can_be_skipped(world, capsys):
    assert DOC.main([*ARGS, "--only", "euvs", "--no-coverage", "--out", str(world)]) == 0
    text = capsys.readouterr().out
    assert "4. What the test (GOES-18) period really holds" not in text and not (world / "samples" / "euvs" / "sci_euvs-l2-avg1m_g18_y2025_v1-0-7.nc").exists()  # fmt: skip


def test_one_archive_can_be_checked_alone(world, capsys):
    assert DOC.main([*ARGS, "--only", "aia", "--out", str(world)]) == 0
    text = capsys.readouterr().out
    assert "GOES-R EUVS 1-minute" not in text and "Summary: aia ok" in text


def test_aia_falls_back_to_the_documented_file_name_when_the_folder_cannot_be_listed(
    world, monkeypatch, capsys
):
    real = DOC.listing
    hour = DOC.aia_hour_url(date(2024, 5, 10), 12)

    def no_index(url):
        if url == hour:
            raise SourceUnavailable(f"HTTP 404 for {url}")
        return real(url)

    monkeypatch.setattr(DOC, "listing", no_index)
    assert (
        DOC.main([*ARGS, "--only", "aia", "--out", str(world)]) == 0
    )  # the image itself is still reached
    text = capsys.readouterr().out
    assert (
        "gave no listing (HTTP 404" in text and "trying the documented file name directly" in text
    )
    assert f"PREVIEW of {hour}" in text and f"PREVIEW of {DOC.AIA_ROOT}" in text
    assert "sample AIA20240510_1200_0131.fits" in text and (world / "samples" / "aia" / "AIA20240510_1200_0131.fits").exists()  # fmt: skip


def test_aia_reports_failure_when_neither_the_listing_nor_the_file_is_there(
    world, monkeypatch, capsys
):
    def gone(url, dest, **kw):
        raise SourceUnavailable(f"HTTP 404 for {url}")

    monkeypatch.setattr(
        DOC, "listing", lambda url: (_ for _ in ()).throw(SourceUnavailable("HTTP 404"))
    )
    monkeypatch.setattr(DOC, "download_file", gone)
    assert DOC.main([*ARGS, "--only", "aia", "--out", str(world)]) == 2
    text = capsys.readouterr().out
    assert "FAILED to download or read AIA20240510_1200_0131.fits" in text
    assert (
        "the top folder is not readable either" in text
    )  # and it says what it found about the archive as a whole


def test_an_empty_suvi_listing_shows_what_the_server_returned(world, monkeypatch, capsys):
    root = DOC.SUVI_ROOT.format(sat=16, wave=131)
    real = DOC.listing
    monkeypatch.setattr(DOC, "listing", lambda url: [] if url == root else real(url))
    assert DOC.main([*ARGS, "--only", "suvi", "--out", str(world)]) == 2
    text = capsys.readouterr().out
    assert (
        "the listing showed: (nothing)" in text
        and f"what the server returned: PREVIEW of {root}" in text
    )
    assert "a web page, not a folder listing" in text


def test_a_preview_shows_the_start_of_the_page_and_its_links(monkeypatch):
    page_html = '<html><head><title>Index of /x</title></head><body><pre><a href="a.fits">a.fits</a>  2025-01-01 00:00  1M\n<a href="b/">b/</a></pre></body></html>'

    class R:
        text = page_html

    monkeypatch.setattr(DOC, "http_get", lambda *a, **k: R())
    got = DOC.preview("http://x/")
    assert (
        f"{len(page_html)} characters" in got
        and "Index of /x" in got
        and "a.fits" in got
        and "b/" in got
    )
    monkeypatch.setattr(
        DOC, "http_get", lambda *a, **k: (_ for _ in ()).throw(SourceUnavailable("HTTP 404"))
    )
    assert DOC.preview("http://x/") == "not readable (HTTP 404)"


def test_an_unreachable_network_is_reported_per_archive_and_exits_2(tmp_path, monkeypatch, capsys):
    def down(url):
        raise SourceUnavailable(f"Could not reach {url}")

    monkeypatch.setattr(DOC, "listing", down)
    monkeypatch.setattr(DOC, "preview", lambda url: "(unreachable)")
    monkeypatch.setattr(
        DOC,
        "download_file",
        lambda url, dest, **kw: (_ for _ in ()).throw(SourceUnavailable("down")),
    )
    out = tmp_path / "out"
    assert DOC.main([*ARGS, "--out", str(out)]) == 2
    text = capsys.readouterr().out
    assert "Summary: euvs NOT OK, aia NOT OK, suvi NOT OK" in text
    assert json.loads((out / "data_options_check.json").read_text())["aia"]["ok"] is False


def test_only_takes_known_names(tmp_path, capsys):
    assert DOC.main([*ARGS, "--only", "euvs,stereo", "--out", str(tmp_path / "o")]) == 2
    assert "--only takes" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()


def aia_pages(pages: dict):
    """A ``get`` for listings: a dict of url -> entries; a url that is not in it is a 404."""

    def get(url):
        if url not in pages:
            raise SourceUnavailable(f"HTTP 404 for {url}")
        return pages[url]

    return get


def folders(*names):
    return [{"name": n, "dir": True, "size": None} for n in names]


def test_the_aia_reach_check_finds_the_newest_year_the_server_really_serves():
    root = DOC.AIA_ROOT
    pages = {
        root: folders(
            "nrt/", "2016/", "2017/", "2024/", "2025/"
        ),  # the top listing names years the server does not serve
        f"{root}2017/": folders("01/", "12/"),
        f"{root}2017/12/": folders("30/", "31/"),
        f"{root}2017/12/31/": folders("H0000/", "H2300/"),
        f"{root}2017/12/31/H2300/": [
            {"name": "AIA20171231_2300_0131.fits", "dir": False, "size": 2_000_000}
        ],
    }
    r = DOC.aia_reach(aia_pages(pages))
    assert r["years"] == [2016, 2017, 2024, 2025]
    assert r["tried"][2025].startswith("not readable") and r["tried"][2024].startswith(
        "not readable"
    )
    assert r["tried"][2017] == "readable, 2 entries"  # only the newest three years are tried
    assert 2016 not in r["tried"] and r["newest_readable_year"] == 2017
    assert r["newest_folder"] == f"{root}2017/12/31/H2300/" and r["newest_has_files"] is True


def test_the_aia_reach_check_says_so_when_nothing_recent_is_served_or_the_top_is_gone(capsys):
    root = DOC.AIA_ROOT
    none = DOC.aia_reach(aia_pages({root: folders("2023/", "2024/")}))
    assert none["newest_readable_year"] is None and "newest_folder" not in none
    DOC.print_aia_reach(none)
    text = capsys.readouterr().out
    assert "none of the newest year folders can be read" in text and "test-period years missing from the listing: [2025, 2026]" in text  # fmt: skip
    gone = DOC.aia_reach(aia_pages({}))
    assert gone["top_ok"] is False and gone["years"] == []
    DOC.print_aia_reach(gone)
    assert "the top folder is not readable either" in capsys.readouterr().out
    empty_year = DOC.aia_reach(aia_pages({root: folders("2025/", "2026/"), f"{root}2026/": []}))
    assert empty_year["newest_readable_year"] == 2026 and empty_year["newest_has_files"] is False
    DOC.print_aia_reach(empty_year)
    assert "no image files found down that path" in capsys.readouterr().out
