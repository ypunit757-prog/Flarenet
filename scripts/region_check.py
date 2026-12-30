"""Can flares be tied to the active region that made them? The first question of a region-level forecast.

    uv run python scripts/region_check.py                      # downloads NOAA's XRS flare report, reads the SHARP cache
    uv run python scripts/region_check.py --report FILE.csv    # a report you downloaded yourself

The top flare-forecast systems (Deep Flare Net, SolarFlareNet, MAG4) model one active region at a time: the region's
magnetic history is the input, and "this region produced an M/X flare soon" is the label. That needs every flare tied to
its region. This script reads the flare report (it lists the NOAA region number SWPC assigned to each flare), the SHARP
records already cached by ``scripts/sharp_fetch.py`` (each carries the NOAA number of the region it tracks), and counts
how many M/X flares can be tied to a region that had a magnetic record at least ``--lead-min`` minutes before the peak.

It trains nothing and writes only ``runs/region_check/`` (the report file it downloads goes to ``<data_dir>/flare_report/``).
Exit code 2 when the report columns are not recognised: paste the printed column list so the reader can be fixed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from flarenet.core.config import load_config
from flarenet.sharp.features import load_cache
from flarenet.sharp.flares import coverage, fetch_report, link_to_regions, load_flare_report

ENOUGH = 0.60  # rule of thumb, set before the numbers were seen: below this share of labelled flares, region labels are too sparse


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/noaa_all_chrono.yaml")
    ap.add_argument("--cache", help="SHARP cache folder, default <data_dir>/sharp")
    ap.add_argument("--report", help="a flare report CSV you downloaded (skips the download)")
    ap.add_argument(
        "--file", help="name of the report file in the NOAA directory, when it cannot be told"
    )
    ap.add_argument("--out", default="runs/region_check")
    ap.add_argument(
        "--lead-min",
        type=float,
        default=180.0,
        help="the magnetic record must be this old at the flare peak",
    )
    ap.add_argument(
        "--window-h", type=float, default=72.0, help="and not older than this plus the lead"
    )
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    cache = Path(a.cache) if a.cache else cfg.data_dir / "sharp"
    sharp = load_cache(cache)
    if sharp.empty:
        print(f"No SHARP files in {cache}: run scripts/sharp_fetch.py first.")
        return 2
    print(
        f"SHARP cache: {len(sharp)} region records, {sharp['t'].min():%Y-%m-%d} to {sharp['t'].max():%Y-%m-%d}"
    )
    if "NOAA_AR" not in sharp:
        print("The cache has no NOAA_AR column: it was fetched without that keyword.")
        return 2

    if a.report:
        report = Path(a.report)
    else:
        report, msg = fetch_report(cfg.data_dir / "flare_report", a.file)
        print(msg)
        if report is None:
            return 2
    try:
        flares = load_flare_report(report)
    except ValueError as e:
        print(e)
        print("Paste this message so the column names can be added.")
        return 2
    print(
        f"flare report {report.name}: {len(flares)} flares, {flares['t_peak'].min():%Y-%m-%d} to {flares['t_peak'].max():%Y-%m-%d}"
    )

    major = flares[
        flares["cls"].isin(["M", "X"])
        & (flares["t_peak"] >= sharp["t"].min() + pd.Timedelta(hours=a.lead_min / 60 + 1))
        & (flares["t_peak"] <= sharp["t"].max())
    ].reset_index(drop=True)
    if major.empty:
        print("No M/X flares in the period the SHARP cache covers.")
        return 2
    linked = link_to_regions(major, sharp, a.lead_min, a.window_h)
    table = coverage(linked)
    n, with_ar, lk = (
        int(table.loc["all", c]) for c in ("major_flares", "with_region_number", "linked_to_sharp")
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    linked.to_csv(out / "flares_linked.csv", index=False)
    (out / "region_check.md").write_text("```\n" + table.to_string() + "\n```\n")

    print(f"\nM/X flares in the SHARP period: {n} ({int((major['cls'] == 'X').sum())} X-class)\n")
    print(table.to_string())
    print(f"\nwith a region number:                {with_ar / n:.0%}")
    print(
        f"tied to a SHARP record {a.lead_min:.0f}+ min earlier: {lk / n:.0%}  ({int(table.loc['all', 'linked_central'])} of them central, |lon| <= 70)"
    )
    if lk / n >= ENOUGH:
        print(
            f"\nEnough labels (rule of thumb: at least {ENOUGH:.0%}): a region-level experiment can be built. Written: {out}/"
        )
    else:
        print(
            f"\nBelow {ENOUGH:.0%}: region labels would be too sparse to train on as they are. See {out}/flares_linked.csv for which fail."
        )
    print("Paste this output.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
