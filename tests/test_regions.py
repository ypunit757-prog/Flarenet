"""Flare-to-region linking: the report reader, no look-ahead, region-number forms, and the feasibility script."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flarenet.sharp import fetch
from flarenet.sharp import flares as FL
from flarenet.sharp.features import clean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import region_check  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "noaa_all_chrono.yaml"


def _sharp(rows):
    """rows: (HARPNUM, NOAA_AR, LON_FWT, 'YYYY.MM.DD_HH:MM:SS_TAI')"""
    df = pd.DataFrame(rows, columns=["HARPNUM", "NOAA_AR", "LON_FWT", "T_REC"])
    return clean(df, "test")


def _region_hours(harp, ar, start, hours, lon=10.0):
    t = pd.date_range(start, periods=hours, freq="h")
    return [(harp, ar, lon, x.strftime("%Y.%m.%d_%H:%M:%S_TAI")) for x in t]


def test_csv_links_and_picking_the_mission_file():
    html = '<a href="a_1997.csv">x</a> <A HREF=\'goes_flrpt_mission.csv\'>y</A> <a href="a_1997.csv">dup</a> <a href="r.nc">n</a>'
    links = FL.csv_links(html)
    assert links == ["a_1997.csv", "goes_flrpt_mission.csv"]
    assert FL.pick_report(links) == "goes_flrpt_mission.csv"
    assert FL.pick_report(["only.csv"]) == "only.csv"
    assert FL.pick_report(["a_2017.csv", "a_2018.csv"]) is None


@pytest.mark.parametrize(
    "cols",
    [
        ("peak_time", "flare_class", "active_region"),
        ("Event Peak Time", "GOES Class", "NOAA_AR"),
    ],
)
def test_load_flare_report_reads_different_column_names(tmp_path, cols):
    raw = pd.DataFrame({
        cols[0]: ["2024-05-10T06:54:00Z", "2024-05-10T08:00:00Z", "2024-05-11T01:00:00Z", "bad"],
        cols[1]: ["X3.9", "m5.2", "C2.0", "M1.0"],
        cols[2]: [13664, 0, 13664, 13664],
    })  # fmt: skip
    path = tmp_path / "r.csv"
    raw.to_csv(path, index=False)
    f = FL.load_flare_report(path)
    assert list(f["cls"]) == ["X", "M", "C"]  # the unreadable time is dropped
    assert list(f["mag"]) == [3.9, 5.2, 2.0]
    assert f["ar"].isna().tolist() == [False, True, False]  # 0 means no region
    assert str(f["t_peak"].dt.tz) == "UTC"


def test_unrecognised_columns_are_named_in_the_error(tmp_path):
    path = tmp_path / "r.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"Columns: \['a', 'b'\]"):
        FL.load_flare_report(path)


def test_linking_uses_only_records_old_enough_and_not_too_old():
    sharp = _sharp(_region_hours(1, 13664, "2024-05-08 00:00", 70))  # hourly until 2024-05-10 21:00
    flares = pd.DataFrame({
        "t_peak": pd.to_datetime(["2024-05-10 06:54", "2024-05-10 22:00", "2024-05-14 06:00", "2024-05-10 06:54", "2024-05-10 06:54"], utc=True),
        "cls": ["X"] * 5, "mag": [3.9] * 5,
        "ar": pd.array([13664, 13664, 13664, pd.NA, 12000], dtype="Int64"),
    })  # fmt: skip
    out = FL.link_to_regions(flares, sharp, lead_min=180, window_h=72)
    assert out["linked"].tolist() == [True, True, False, False, False]
    assert out.loc[0, "last_seen_h"] == pytest.approx(
        3.9, abs=0.01
    )  # peak 06:54, usable up to 03:54 -> record 03:00
    # peak 22:00: the 20:00 and 21:00 records exist but are less than 3 h old at the peak, so they must not be used
    assert out.loc[1, "last_seen_h"] == pytest.approx(3.0, abs=0.01)
    assert out["central"].tolist() == [True, True, False, False, False]


def test_region_numbers_match_in_four_digit_and_full_form_and_the_limb_is_flagged():
    sharp = _sharp(_region_hours(1, 13664, "2024-05-08 00:00", 40, lon=80.0))
    flares = pd.DataFrame({
        "t_peak": pd.to_datetime(["2024-05-09 12:00"], utc=True), "cls": ["M"], "mag": [2.0],
        "ar": pd.array([3664], dtype="Int64"),
    })  # fmt: skip
    out = FL.link_to_regions(flares, sharp)
    assert (
        out.loc[0, "linked"] and not out.loc[0, "central"]
    )  # tied, but its patch was 80 degrees from the centre


def test_no_sharp_records_means_nothing_is_linked():
    flares = pd.DataFrame({"t_peak": pd.to_datetime(["2024-05-09 12:00"], utc=True), "cls": ["M"], "mag": [2.0],
                           "ar": pd.array([3664], dtype="Int64")})  # fmt: skip
    assert not FL.link_to_regions(flares, pd.DataFrame()).loc[0, "linked"]


def test_coverage_counts_per_year_and_in_total():
    linked = pd.DataFrame({
        "t_peak": pd.to_datetime(["2023-01-01", "2023-06-01", "2024-02-01"], utc=True),
        "ar": pd.array([1, pd.NA, 2], dtype="Int64"),
        "linked": [True, False, True], "central": [True, False, False],
    })  # fmt: skip
    t = FL.coverage(linked)
    assert t.loc[2023].tolist() == [2, 1, 1, 1]
    assert t.loc["all"].tolist() == [3, 2, 2, 1]


def _write_cache(folder: Path):
    rows = _region_hours(1, 13664, "2024-05-08 00:00", 96) + _region_hours(
        2, 13665, "2024-05-08 00:00", 96
    )
    df = pd.DataFrame(rows, columns=["HARPNUM", "NOAA_AR", "LON_FWT", "T_REC"])
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{fetch.SERIES}_2024_05.csv", index=False)


def _write_report(path: Path, ars):
    n = len(ars)
    t = pd.date_range("2024-05-09 12:00", periods=n, freq="6h")
    pd.DataFrame(
        {
            "peak_time": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "flare_class": ["M2.0"] * n,
            "active_region": ars,
        }
    ).to_csv(path, index=False)


def test_the_script_reports_enough_labels(tmp_path, capsys):
    _write_cache(tmp_path / "sharp")
    _write_report(tmp_path / "r.csv", [13664, 13665, 13664, 13665, 0])
    rc = region_check.main(
        [
            "-c",
            str(CONFIG),
            "--cache",
            str(tmp_path / "sharp"),
            "--report",
            str(tmp_path / "r.csv"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    text = capsys.readouterr().out
    assert (
        rc == 0 and "Enough labels" in text and "with a region number:                80%" in text
    )
    assert (tmp_path / "out" / "flares_linked.csv").exists() and (
        tmp_path / "out" / "region_check.md"
    ).exists()
    linked = pd.read_csv(tmp_path / "out" / "flares_linked.csv")
    assert linked["linked"].sum() == 4 and not np.isnan(linked.loc[0, "last_seen_h"])


def test_the_script_says_when_labels_are_too_sparse(tmp_path, capsys):
    _write_cache(tmp_path / "sharp")
    _write_report(tmp_path / "r.csv", [0, 0, 0, 13664, 0])
    rc = region_check.main(
        [
            "-c",
            str(CONFIG),
            "--cache",
            str(tmp_path / "sharp"),
            "--report",
            str(tmp_path / "r.csv"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 0 and "too sparse" in capsys.readouterr().out


def test_the_script_stops_with_a_clear_message(tmp_path, capsys):
    args = ["-c", str(CONFIG), "--cache", str(tmp_path / "none"), "--out", str(tmp_path / "out")]
    assert region_check.main(args) == 2 and "scripts/sharp_fetch.py" in capsys.readouterr().out
    _write_cache(tmp_path / "sharp")
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "bad.csv", index=False)
    rc = region_check.main(
        [
            "-c",
            str(CONFIG),
            "--cache",
            str(tmp_path / "sharp"),
            "--report",
            str(tmp_path / "bad.csv"),
        ]
    )
    assert rc == 2 and "Columns: ['a']" in capsys.readouterr().out


NOAA_COLUMNS = [
    "time", "start_time", "end_time", "flare_id", "xrsb_irrad", "flare_class", "xrsb_irrad_source", "background_irrad",
    "integrated_irrad_peak", "integrated_irrad_end", "flare_loc_swpc_hgs_lon", "flare_loc_swpc_hgs_lat",
    "flare_loc_swpc_source", "flare_loc_xrs_hgs_lon", "flare_loc_xrs_hgs_lat", "flare_loc_xrs_hpc_x",
    "flare_loc_xrs_hpc_y", "flare_loc_xrs_source", "sequential_flare_num", "event_id_swpc", "peak_saturated",
    "active_region",
]  # fmt: skip


def test_the_real_noaa_flare_report_layout_is_read(tmp_path):
    """Header as documented for the NCEI XRS flare report: ``time`` is the peak, the region is 1-9999 or NaN."""
    rows = [
        ["2024-05-10 06:54:00", "2024-05-10 06:27:00", "2024-05-10 07:03:00", 202405100627, 3e-4, "X3.9", "GOES-16",
         1e-6, 1.0, 2.0, 20.0, 5.0, "SWPC", 19.0, 4.0, 1.0, 2.0, "XRS", 1, 1, 0, 3664.0],
        ["2024-05-11 01:10:00", "2024-05-11 01:00:00", "2024-05-11 01:20:00", 202405110100, 2e-5, "M2.0", "GOES-16",
         1e-6, 1.0, 2.0, np.nan, np.nan, "", np.nan, np.nan, np.nan, np.nan, "", 1, 2, 0, np.nan],
    ]  # fmt: skip
    path = tmp_path / "sci_xrsf-l2-flrpt_geo_s19950103_e20261213_v1-0-1.csv"
    pd.DataFrame(rows, columns=NOAA_COLUMNS).to_csv(path, index=False)
    f = FL.load_flare_report(path)
    assert f["t_peak"].dt.strftime("%H:%M").tolist() == [
        "06:54",
        "01:10",
    ]  # the peak, not start_time or end_time
    assert f["cls"].tolist() == ["X", "M"] and f["mag"].tolist() == [3.9, 2.0]
    assert f["ar"].isna().tolist() == [False, True] and int(f.loc[0, "ar"]) == 3664


def test_picker_finds_the_start_end_file_among_the_yearly_ones():
    names = [f"sci_xrsf-l2-flrpt_geo_y{y}_v1-0-1.csv" for y in range(1995, 2027)]
    names.insert(0, "sci_xrsf-l2-flrpt_geo_s19950103_e20261213_v1-0-1.csv")
    assert FL.pick_report(names) == "sci_xrsf-l2-flrpt_geo_s19950103_e20261213_v1-0-1.csv"
    older = ["x_s19950103_e20250101_v1.csv", "x_s19950103_e20261213_v1.csv", "x_y2020_v1.csv"]
    assert FL.pick_report(older) == "x_s19950103_e20261213_v1.csv"
