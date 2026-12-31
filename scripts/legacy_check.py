"""Can the 6-hour model be trained on much more history? Check GOES-15 (2010-2020) before building on it.

    uv run python scripts/legacy_check.py

The live model trains on GOES-16 from 2017 on. NOAA also publishes reprocessed GOES 8-15 X-ray data (1995-2020, two solar
cycles) in the same two channels. Before training on it, three things must be known, and this script measures them:

  1. WHERE the files are and how they are named (the layout of the NCEI archive for GOES 8-15 is not the one of GOES-R);
  2. HOW the two channels of GOES-15 compare with GOES-16 on days both flew. NOAA's own readmes disagree about the short
     channel (XRS-A) by 30-40 %, so the factor that puts GOES-15 on the GOES-16 scale is MEASURED here, not assumed.
     The long channel (XRS-B, the one flare classes are defined on) is expected to agree;
  3. HOW MANY more M/X flares the extra years hold (from the NOAA flare report you already downloaded).

It downloads about 14 GOES-15 days (a few MB), trains nothing, and writes only ``runs/legacy_check/``:

    legacy_check.json             the numbers, and ``ready: true`` only if every check passed
    noaa_all_chrono_more.yaml     the training config with the measured layout and scales filled in (only when ready)

Exit code 0 = ready, 2 = a file or layout was not found, 3 = the two satellites do not agree well enough for one scale
factor. In both cases nothing is trained and nothing is changed: paste the output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from flarenet.core.config import SourceSpec, load_config
from flarenet.sources.base import SourceUnavailable, make_source
from flarenet.sources.nasa.goes_ncei import find_local_file
from flarenet.sources.nasa.http import http_get
from flarenet.sources.nasa.netcdf import read_goes_xrs_netcdf

ROOT = (
    "https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/science/xrs/"
    "goes{sat}/xrsf-l2-avg1m_science/"
)
EDGES = (1e-7, 1e-6, 1e-5)  # bins of the GOES-16 long-channel flux: quiet, A/B-class, C-class, M/X
BIN_NAMES = ("below 1e-7 (quiet)", "1e-7 to 1e-6 (A/B)", "1e-6 to 1e-5 (C)", "1e-5 and above (M/X)")
MIN_BIN_MINUTES = 200
NAME = {
    "soft": "long",
    "hard": "short",
}  # XRS-B (0.1-0.8 nm) and XRS-A (0.05-0.4 nm), as the printed table calls them
SOFT_RANGE, HARD_RANGE = (
    (0.8, 1.25),
    (0.7, 1.8),
)  # a factor outside these is a different problem, not a calibration
CONSISTENT = 1.15  # the factor may differ by at most 15 % between the usable flux bins
PERIOD_START, PERIOD_END = (
    "2011-01-01",
    "2017-02-06",
)  # GOES-15 is good from 2011; GOES-16 training starts 2017-03-01


# ------------------------------------------------------------------------------------------------ layout
def entries(url: str) -> list[str]:
    """Relative link targets of an Apache-style directory index (no parent or absolute links)."""
    html = http_get(url, timeout=60, retries=3).text
    return [
        h for h in re.findall(r'href="([^"?#]+)"', html) if not h.startswith(("/", ".", "http"))
    ]


def discover(root: str, get=None) -> tuple[str | None, str]:
    """The ``base_url`` template of the daily files (``{yyyy}``/``{mm}`` placeholders as in the NCEI source) and a note.

    Looks at the top listing, one year and one month, and accepts the layout in which daily files
    ``sci_xrsf-l2-avg1m_g15_dYYYYMMDD_v*.nc`` are found."""
    get = get or entries  # looked up at call time, so a test can replace it
    top = get(root)
    years = sorted(e for e in top if re.fullmatch(r"\d{4}/", e))
    if years:
        y = years[len(years) // 2]
        sub = get(root + y)
        months = sorted(e for e in sub if re.fullmatch(r"\d{2}/", e))
        if months:
            template, sample = root + "{yyyy}/{mm}/", get(root + y + months[0])
        else:
            template, sample = root + "{yyyy}/", sub
    else:
        template, sample = root, top
    daily = [e for e in sample if re.search(r"_d\d{8}_v[\w\-.]+\.nc$", e)]
    shown = ", ".join((daily or sample)[:4]) or "(nothing)"
    if not daily:
        return None, f"no daily files in the layout under {root}; the listing showed: {shown}"
    return template, f"layout {template.replace(root, '<root>/')}  e.g. {shown}"


# ------------------------------------------------------------------------------------------ calibration
def minute_series(t, x) -> pd.Series:
    s = pd.Series(
        np.asarray(x, dtype=float), index=np.rint(np.asarray(t, dtype=float) / 60.0).astype("int64")
    )
    return s[~s.index.duplicated()]


def paired_minutes(legacy, ref) -> pd.DataFrame:
    """Both satellites' channels on the minutes where all four values are positive. ``legacy`` and ``ref`` are
    ``(t_unix, soft, hard)``; the columns are ``soft15 hard15 soft16 hard16``."""
    d = pd.concat(
        {
            "soft15": minute_series(legacy[0], legacy[1]), "hard15": minute_series(legacy[0], legacy[2]),
            "soft16": minute_series(ref[0], ref[1]), "hard16": minute_series(ref[0], ref[2]),
        },
        axis=1,
        join="inner",
    )  # fmt: skip
    return d[(d > 0).all(axis=1) & np.isfinite(d).all(axis=1)]


def ratio_table(d: pd.DataFrame) -> list[dict]:
    """Per bin of the GOES-16 long-channel flux: minutes, and median (10th-90th percentile) of GOES-16 / GOES-15 for each channel."""
    bins = np.digitize(d["soft16"].to_numpy(), EDGES)
    rows = []
    for k, name in enumerate(BIN_NAMES):
        g = d[bins == k]
        row = {"bin": name, "minutes": int(len(g))}
        for ch in ("soft", "hard"):
            r = (g[f"{ch}16"] / g[f"{ch}15"]) if len(g) else pd.Series(dtype=float)
            row[ch] = (
                {"median": float(r.median()), "p10": float(r.quantile(0.1)), "p90": float(r.quantile(0.9))}
                if len(r) else None
            )  # fmt: skip
        rows.append(row)
    return rows


def suggest(d: pd.DataFrame, table: list[dict], channels=("soft", "hard")) -> dict:
    """One factor per channel from the minutes with GOES-16 long-channel flux of at least 1e-7, and whether one factor is enough
    (the bin medians within 15 % of each other, and each factor in a plausible range)."""
    use = d[d["soft16"] >= EDGES[0]]
    out: dict = {"minutes_used": int(len(use)), "ready": False, "reasons": []}
    if len(use) < MIN_BIN_MINUTES:
        out["reasons"].append(
            f"only {len(use)} matched minutes at 1e-7 or above (need {MIN_BIN_MINUTES}): use a more active overlap period"
        )
        return out
    out["soft_scale"] = float((use["soft16"] / use["soft15"]).median())
    out["hard_scale"] = float((use["hard16"] / use["hard15"]).median())
    for ch, (lo, hi) in (("soft", SOFT_RANGE), ("hard", HARD_RANGE)):
        meds = [r[ch]["median"] for r in table[1:] if r["minutes"] >= MIN_BIN_MINUTES and r[ch]]
        out[f"{ch}_bin_spread"] = float(max(meds) / min(meds)) if meds else float("nan")
        if ch not in channels:  # measured and reported, but not a condition
            continue
        if not lo <= out[f"{ch}_scale"] <= hi:
            out["reasons"].append(
                f"the {NAME[ch]} channel factor {out[f'{ch}_scale']:.3f} is outside {lo}-{hi}: not a calibration offset"
            )
        spread = out[f"{ch}_bin_spread"]
        if len(meds) >= 2 and spread > CONSISTENT:
            out["reasons"].append(
                f"the {NAME[ch]} channel ratio differs by {100 * (spread - 1):.0f} % between flux bins: one factor is not enough"
            )
    out["ready"] = not out["reasons"]
    return out


# ------------------------------------------------------------------------------------------------- flares
def flare_counts(flares: pd.DataFrame, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """M/X flares per year of the flare report, and the totals of the live training period and of the extra period."""
    mx = flares[flares["cls"].isin(["M", "X"])]
    per_year = mx.groupby(mx["t_peak"].dt.year).size().rename("M/X flares").to_frame()
    t = mx["t_peak"]
    spans = {
        "extra period (GOES-15)": (
            pd.Timestamp(start, tz="UTC"),
            pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1),
        ),
        "live training period": (
            pd.Timestamp("2017-03-01", tz="UTC"),
            pd.Timestamp("2023-06-26", tz="UTC"),
        ),
    }
    tot = pd.DataFrame(
        {k: [int(((t >= a) & (t < b)).sum())] for k, (a, b) in spans.items()}, index=["M/X flares"]
    ).T
    return per_year, tot


# --------------------------------------------------------------------------------------------------- config
def derive_config(
    template: Path,
    out: Path,
    base_url: str,
    soft: float,
    hard: float | None = None,
    source: str = "goes15_more",
) -> Path:
    """``hard=None`` leaves the short channel of the extra satellite out (``drop_hard``)."""
    raw = yaml.safe_load(template.read_text())
    for s in raw["sources"]:
        if s["name"] == source:
            s["params"].update({"base_url": base_url, "soft_scale": round(soft, 4)})
            s["params"].update(
                {"drop_hard": True, "hard_scale": None}
                if hard is None
                else {"drop_hard": False, "hard_scale": round(hard, 4)}
            )
            break
    else:
        raise KeyError(f"no source named {source} in {template}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "# Written by scripts/legacy_check.py from configs/noaa_all_chrono_more.yaml: the measured layout and scales filled in.\n"
        + yaml.safe_dump(raw, sort_keys=False)
    )
    return out


def _q(c: dict | None) -> str:
    return "n/a" if c is None else f"{c['median']:.3f} ({c['p10']:.3f}-{c['p90']:.3f})"


def _days(start: str, n: int) -> list[date]:
    d0 = date.fromisoformat(start)
    return [d0 + timedelta(days=i) for i in range(n)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/noaa_all_chrono.yaml")
    ap.add_argument("--template", default="configs/noaa_all_chrono_more.yaml")
    ap.add_argument("--satellite", type=int, default=15)
    ap.add_argument(
        "--root", help="top directory of the satellite's files (default: the NCEI archive)"
    )
    ap.add_argument("--overlap-start", default="2017-09-01",
                    help="first day of the days both satellites flew; the default holds the strong flares of early September 2017")  # fmt: skip
    ap.add_argument("--short-channel", choices=("drop", "scale"), default="drop",
                    help="drop: train GOES-15 on the long channel only (default; the short channel is not a constant multiple of "
                         "GOES-16's). scale: one factor for the short channel too, accepted only if the measurement supports it")  # fmt: skip
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--local-dir", default="data/downloads/goes15_xrs")
    ap.add_argument("--out", default="runs/legacy_check")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = a.root or ROOT.format(sat=f"{a.satellite:02d}")
    report: dict = {"satellite": a.satellite, "ready": False, "root": root}

    print(f"1. layout of {root}")
    try:
        template, note = discover(root)
    except SourceUnavailable as e:
        print(f"   cannot read the archive listing: {e}")
        (out / "legacy_check.json").write_text(json.dumps({**report, "error": str(e)}, indent=2))
        return 2
    print(f"   {note}")
    if template is None:
        (out / "legacy_check.json").write_text(json.dumps({**report, "error": note}, indent=2))
        return 2
    report["base_url"] = template.replace(f"/goes{a.satellite:02d}/", "/goes{sat}/")

    src = make_source(SourceSpec(name="legacy", kind="nasa_goes_ncei", params={
        "satellite": a.satellite, "local_dir": a.local_dir, "base_url": report["base_url"], "workers": 1,
        "soft_scale": 1.0, "hard_scale": 1.0}))  # fmt: skip
    ref_dir = Path(cfg.source("goes16_all").params.get("local_dir", "data/downloads/goes_xrs"))

    print(
        f"\n2. availability: GOES-{a.satellite} files at the start, middle and end of the period you would train on"
    )
    probes = {}
    for label, day in (("start", PERIOD_START), ("middle", "2014-05-12"), ("end", PERIOD_END)):
        d = date.fromisoformat(day)
        try:
            f = src._obtain(d)
        except SourceUnavailable as e:
            f = None
            print(f"   {day}: failed ({e})")
        probes[label] = f is not None
        print(f"   {day}: {'found ' + f.name if f else 'not found'}")
    report["availability"] = probes

    print(f"\n3. GOES-{a.satellite} against GOES-16 on {a.days} days from {a.overlap_start}")
    legacy, ref = [[], [], []], [[], [], []]
    used = 0
    for d in _days(a.overlap_start, a.days):
        f16 = find_local_file(ref_dir, 16, d)
        try:
            f15 = src._obtain(d)
        except SourceUnavailable:
            f15 = None
        if f16 is None or f15 is None:
            print(
                f"   {d}: skipped (GOES-16 file {'there' if f16 else 'missing in ' + str(ref_dir)}, GOES-{a.satellite} {'there' if f15 else 'missing'})"
            )
            continue
        t5, s5, h5 = read_goes_xrs_netcdf(f15)
        t6, s6, h6 = read_goes_xrs_netcdf(f16)
        if h5 is None or h6 is None:
            print(f"   {d}: a file has no short channel (variables not recognised): skipped")
            continue
        for lst, v in zip(legacy, (t5, s5, h5), strict=True):
            lst.append(v)
        for lst, v in zip(ref, (t6, s6, h6), strict=True):
            lst.append(v)
        used += 1
    if used == 0:
        print("   no day could be compared: nothing to measure.")
        (out / "legacy_check.json").write_text(
            json.dumps({**report, "error": "no overlap day"}, indent=2)
        )
        return 2
    pair = paired_minutes(
        tuple(np.concatenate(x) for x in legacy), tuple(np.concatenate(x) for x in ref)
    )
    table = ratio_table(pair)
    print(
        f"   {used} days, {len(pair)} matched minutes. GOES-16 / GOES-{a.satellite} (median, 10th-90th percentile):"
    )
    for r in table:
        print(
            f"   {r['bin']:<24} {r['minutes']:>7} min   long channel {_q(r['soft']):<24} short channel {_q(r['hard'])}"
        )
    drop = a.short_channel == "drop"
    sug = suggest(pair, table, channels=("soft",) if drop else ("soft", "hard"))
    report.update({"bins": table, "short_channel": a.short_channel, **sug})
    if drop and sug.get("hard_bin_spread", 1.0) > CONSISTENT:
        print(f"   The short channel ratio runs from {table[0]['hard']['median']:.1f} to {table[-1]['hard']['median']:.2f} over the bins: it is not a constant "
              "multiple, so GOES-15's short channel is left out (the model then sees only the long channel for those years).")  # fmt: skip

    print(
        "\n4. M/X flares in the NOAA flare report (class on the GOES-R scale for every satellite)"
    )
    folder = cfg.data_dir / "flare_report"
    names = sorted(p.name for p in folder.glob("*.csv")) if folder.exists() else []
    from flarenet.sharp.flares import load_flare_report, pick_report

    chosen = pick_report(names) if names else None
    if chosen is None:
        print(f"   no flare report in {folder}: run scripts/region_check.py first (skipped)")
    else:
        per_year, tot = flare_counts(load_flare_report(folder / chosen), PERIOD_START, PERIOD_END)
        print("   " + per_year.loc[2010:2026].T.to_string().replace("\n", "\n   "))
        print("   " + tot.to_string().replace("\n", "\n   "))
        report["flares"] = {k: int(v) for k, v in tot["M/X flares"].items()}

    print()
    if not all(probes.values()):
        sug["ready"] = False
        sug["reasons"].append(
            "some of the sample days were not found: the archive may have gaps there (patchy 2010 is known); check the lines in part 2"
        )
    for why in sug["reasons"]:
        print(f"   NOT READY: {why}")
    report["ready"], report["reasons"] = bool(sug["ready"]), list(sug["reasons"])
    if sug["ready"]:
        hard = None if drop else sug["hard_scale"]
        cfgfile = derive_config(
            Path(a.template),
            out / "noaa_all_chrono_more.yaml",
            report["base_url"],
            sug["soft_scale"],
            hard,
        )
        report["config"] = str(cfgfile)
        short = (
            "short channel left out" if drop else f"short channel factor {sug['hard_scale']:.3f}"
        )
        print(
            f"   READY: long channel factor {sug['soft_scale']:.3f}, {short}; config written to {cfgfile}"
        )
        print("   Next:  caffeinate -i bash scripts/try_more_data.sh")
    (out / "legacy_check.json").write_text(json.dumps(report, indent=2, default=float))
    print("\nPaste this output.")
    return 0 if sug["ready"] else 3


if __name__ == "__main__":
    sys.exit(main())
