"""Which other data could the 6-hour model use? Check what is really there before building on any of it.

    uv run python scripts/data_options_check.py

The live model sees only the two GOES X-ray channels. Three other public archives hold data taken on the same Sun:

  1. GOES-R EUVS, 1-minute irradiances in a few extreme-ultraviolet lines and the Mg II index (NetCDF, yearly files, NCEI/NGDC).
     The same satellites as the X-ray data, so the same spacecraft would serve training (GOES-16) and test (GOES-18);
  2. SDO/AIA "synoptic" images, 1024 x 1024 pixels every 2 minutes, one file per wavelength (FITS, JSOC Stanford);
  3. GOES-R SUVI level-2 composite images, 1280 x 1280 pixels every few minutes (FITS, NCEI/NGDC).

This script does NOT train anything and does NOT say whether any of it helps. It measures what can be known without a model:

  * that each archive can be reached from this computer, and how its folders and files are laid out (nothing is assumed: the
    script reads the listings, and prints what the server returned if a listing is empty or a folder is not where the
    documentation puts it);
  * for EUVS: which years each satellite has (by file NAME), what the variables are, how each irradiance line moves around
    M/X flares on one flare-rich week (below), and, from INSIDE the yearly files of the GOES-18 test period, how many days
    really hold data (a yearly file named for a year can stop early);
  * for AIA and SUVI: that an image can be reached, its size, and how much disk and time the whole period would need.

EUVS against the X-ray flux, per variable. The flare peaks are found in the X-ray series (the highest minute within 30 minutes either
side, at 1e-5 W/m2 or more). For each peak the script takes the highest value of the variable from 10 minutes before to 30
minutes after, over the median of the hour that ended an hour earlier ("flare" column). The same number is taken at up to 400
random times at least 90 minutes from every peak; the 90th percentile of those is the "control p90". "above" is the share of
flare peaks that beat the control p90: about 10 % if the variable ignores flares, and "p" is the chance (binomial, 10 %) of that
many or more doing so if it did. "Rises" needs p below 0.01 and a median rise above the control p90. The "rank corr" is the
Spearman correlation of the variable (over its UTC day's median) with log10 of the X-ray flux.

A response means the variable sees flares at all. A high correlation means its short-term changes are mostly the very flares the
X-ray channels already show, so a model that has the X-ray data gets little that is new from it. Neither is forecast skill: a
variable can only help if it carries something about the Sun BEFORE the X-ray flux moves, and that is decided by a trained
challenger judged with scripts/compare_stacks.py, not here. The flag variables of the EUVS files are counted and shown but not applied.

Downloads go under ``runs/data_options_check/samples/`` (EUVS yearly files of about 40 MB each: the sample year and the one or two
years of the test period, skipped with --no-coverage; a few X-ray day files; one AIA image), and the report is
``runs/data_options_check/data_options_check.json``. Nothing else is written or changed.

Exit code 0 = every checked archive was reachable and readable, 2 = at least one was not (the lines above say which and why).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from html import unescape
from math import comb
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd

from flarenet.core.config import SourceSpec, load_config
from flarenet.sources.base import SourceUnavailable, make_source
from flarenet.sources.nasa.http import download_file, http_get
from flarenet.sources.nasa.netcdf import TIME_VARS, cf_time_to_unix, read_goes_xrs_netcdf

NGDC = (
    "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes{sat}/l2/data/"
)
EUVS_ROOT = NGDC + "euvs-l2-avg1m_science/"
SUVI_ROOT = NGDC + "suvi-l2-ci{wave}/"
AIA_ROOT = "https://jsoc1.stanford.edu/data/aia/synoptic/"

EUVS_FILE = re.compile(
    r"^sci_euvs-l2-avg1m_g(\d\d)_(?:y(\d{4})|d(\d{8})|s(\d{8})_e(\d{8}))_v([\d\-]+)\.nc$"
)
AIA_FILE = re.compile(r"^AIA(\d{8})_(\d{4,6})_(\d{4})\.fits?$", re.IGNORECASE)
FITS_FILE = re.compile(r"\.fits?$", re.IGNORECASE)
SAMPLES = (
    (18, "2024-05-08"),
    (16, "2017-09-04"),
)  # flare-rich weeks (May 2024, September 2017), tried in this order
FLARE = 1e-5  # X-ray flux (W/m2) from which a flare peak counts as M/X
MIN_MATCHED, MIN_EVENTS = 200, 10
HALF = 30  # a peak is the highest minute within this many minutes on both sides
BASE, RESP = (
    (-120, -60),
    (-10, 30),
)  # minutes from the peak: the EUV baseline, and the window searched for the rise
CTRL_GAP, N_CONTROL = 90, 400  # control times stay this far from every peak; how many are drawn
SKIP_VARS = ("flag", "qual", "uncert", "err", "count", "num", "status", "dqf", "lat", "lon")
_UNIT = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
_SIZE = re.compile(r"\d{2}:\d{2}(?::\d{2})?\s+([\d.]+[KMGT]?|-)(?=\s|$)")


# ----------------------------------------------------------------------------------------------- listings
def parse_listing(html: str) -> list[dict]:
    """Entries of an Apache-style directory index: ``name`` (relative), ``dir``, ``size`` (bytes or None)."""
    out = []
    for chunk in re.split(r"(?=<a\s+href=)", html)[1:]:
        m = re.match(r'<a\s+href="([^"?#]+)"[^>]*>', chunk)
        if not m or m.group(1).startswith(("/", ".", "http")):
            continue
        name = unquote(m.group(1))
        text = unescape(re.sub(r"<[^>]+>", " ", chunk[m.end() :]))
        size = None
        s = _SIZE.search(text)
        if s and s.group(1) != "-":
            tok = s.group(1)
            size = int(float(tok[:-1]) * _UNIT[tok[-1]]) if tok[-1] in _UNIT else int(float(tok))
        out.append({"name": name, "dir": name.endswith("/"), "size": size})
    return out


def listing(url: str) -> list[dict]:
    return parse_listing(http_get(url, timeout=60, retries=2).text)


def preview(url: str) -> str:
    """What a server really returned, for when a listing parses as empty or a folder is not where the documentation says:
    the length, the start of the page and the first few links."""
    try:
        text = http_get(url, timeout=60, retries=1).text
    except SourceUnavailable as e:
        return f"not readable ({e})"
    flat = re.sub(r"\s+", " ", text)
    links = re.findall(r"<a [^>]*>[^<]*</a>[^<]{0,60}", flat)[:4]
    return (
        f"{len(text)} characters; start: {flat[:160]!r}; first links: {links if links else 'none'}"
    )


def descend(root: str, segments: list[str], want: re.Pattern, get=None) -> dict:
    """Walk the listings from ``root`` along ``segments`` (one folder name per level) until a listing holds files matching ``want``.

    ``ok`` is False when a folder that should exist does not, or when the end is reached without files; ``seen`` then holds
    the names of the last listing, so the person reading the output can see the layout that was really there."""
    get = get or listing
    url, trail = root, []
    for level in range(len(segments) + 1):
        entries = get(url)
        files = [e for e in entries if not e["dir"] and want.search(e["name"])]
        if files:
            return {"ok": True, "url": url, "files": files, "trail": trail}
        if level == len(segments):
            break
        nxt = segments[level]
        if nxt not in {e["name"] for e in entries}:
            break
        url, trail = url + nxt, [*trail, nxt]
    seen = [e["name"] for e in entries][:10]
    return {"ok": False, "url": url, "files": [], "trail": trail, "seen": seen}


def human(n: float | None) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return "?"


def _ymd(s: str) -> date:
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


# ------------------------------------------------------------------------------------------------- EUVS
def euvs_record(name: str, size: int | None = None, url: str = "") -> dict | None:
    """Satellite, kind (year / day / span) and the days a science-quality EUVS 1-minute file is named for; None for other files."""
    m = EUVS_FILE.match(name.split("/")[-1])
    if not m:
        return None
    sat, year, day, s, e, version = m.groups()
    if year:
        a, b, kind = date(int(year), 1, 1), date(int(year), 12, 31), "year"
    elif day:
        a = b = _ymd(day)
        kind = "day"
    else:
        a, b, kind = _ymd(s), _ymd(e), "span"
    return {"name": name, "url": url, "size": size, "sat": int(sat), "kind": kind, "start": a, "end": b, "version": version}  # fmt: skip


def euvs_files(sat: int, get=None) -> list[dict]:
    """Every EUVS 1-minute file of a satellite: the top folder and its per-year sub-folders."""
    get = get or listing
    root = EUVS_ROOT.format(sat=sat)
    top = get(root)
    recs = [r for e in top if (r := euvs_record(e["name"], e["size"], root + e["name"]))]
    for e in top:
        if e["dir"] and re.fullmatch(r"\d{4}/", e["name"]):
            recs += [
                r
                for f in get(root + e["name"])
                if (r := euvs_record(f["name"], f["size"], root + e["name"] + f["name"]))
            ]
    return recs


def covered_days(files: list[dict], start: date, end: date) -> set[date]:
    """The days of [start, end] that some file is named for (a yearly file counts as its whole year, a span file as its whole span)."""
    days: set[date] = set()
    for f in files:
        a, b = max(f["start"], start), min(f["end"], end)
        days.update(a + timedelta(days=i) for i in range((b - a).days + 1))
    return days


def coverage(files: list[dict], start: date, end: date) -> dict:
    total = (end - start).days + 1
    got = covered_days(files, start, end)
    return {"days": total, "covered": len(got), "fraction": len(got) / total, "last_day": max(got).isoformat() if got else None}  # fmt: skip


def pick_sample(files: list[dict], sat: int, day: date, max_bytes: int) -> dict | None:
    """The smallest file of the satellite that is named for ``day`` and within the download limit."""
    hits = [f for f in files if f["sat"] == sat and f["start"] <= day <= f["end"]]
    hits = [f for f in hits if f["size"] is None or f["size"] <= max_bytes]
    return min(hits, key=lambda f: (f["size"] is None, f["size"] or 0), default=None)


def read_euvs(
    path: str | Path,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], list[dict]]:
    """(t_unix, {variable: values, fill values as NaN} for the 1-D float variables on the time axis,
    {flag variable: integer values (-1 where missing)}, a description of every variable)."""
    try:
        import netCDF4
    except ImportError as e:
        raise SourceUnavailable("Reading NetCDF needs: pip install 'flarenet[netcdf]'") from e
    with netCDF4.Dataset(str(path)) as ds:
        tname = next((n for n in TIME_VARS if n in ds.variables), None)
        if tname is None:
            raise SourceUnavailable(f"{path}: no time variable among {TIME_VARS}; found {sorted(ds.variables)}")  # fmt: skip
        tv = ds.variables[tname]
        t = cf_time_to_unix(np.ma.filled(tv[:].astype(float), np.nan), getattr(tv, "units", None))
        info, data, flags = [], {}, {}
        for n, v in ds.variables.items():
            info.append({"name": n, "dims": list(v.dimensions), "shape": list(v.shape),
                         "units": str(getattr(v, "units", "")), "long_name": str(getattr(v, "long_name", ""))})  # fmt: skip
            if n == tname or v.dimensions != tv.dimensions:
                continue
            if n.endswith("_flag"):
                raw = np.ma.filled(v[:].astype("float64"), np.nan)
                flags[n] = np.where(np.isfinite(raw), raw, -1).astype("int64")
            if v.dtype.kind == "f":
                data[n] = np.ma.filled(v[:].astype("float64"), np.nan)
    return t, data, flags, info


LINE_VARS = re.compile(r"^(irr_\d|mgii|mg_)|irrad|index", re.IGNORECASE)


def candidate_vars(data: dict[str, np.ndarray]) -> list[str]:
    """The irradiance-like variables (``irr_304``, ``MgII_EXIS``, ``irradiance_...``), else every 1-D float variable that is not a flag or count."""
    names = [n for n in data if not any(k in n.lower() for k in SKIP_VARS)]
    preferred = [n for n in names if LINE_VARS.search(n)]
    return (preferred or names)[:16]


def flag_summary(
    flags: dict[str, np.ndarray], names: list[str], sel
) -> dict[str, dict[int, float]]:
    """For each compared variable that has a ``<name>_flag``: the share of the selected minutes at each flag value."""
    out = {}
    for n in names:
        f = flags.get(n + "_flag")
        if f is not None and f[sel].size:
            vals, cnt = np.unique(f[sel], return_counts=True)
            out[n] = {int(v): float(c / cnt.sum()) for v, c in zip(vals, cnt, strict=True)}
    return out


def _minutes(t, x) -> pd.Series:
    s = pd.Series(np.asarray(x, dtype=float), index=np.rint(np.asarray(t, dtype=float) / 60.0).astype("int64"))  # fmt: skip
    return s[~s.index.duplicated()]


def _max(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(a.max()) if len(a) else -np.inf


def flare_peaks(x: pd.Series, min_flux: float = FLARE, half: int = HALF) -> list[int]:
    """Minute labels of the M/X flare peaks of a minute-indexed flux series: the first minute with flux of at least ``min_flux``
    that is higher than the ``half`` minutes before it and not lower than the ``half`` after it (one peak per flare, however flat)."""
    if x.empty:
        return []
    full = x.reindex(range(int(x.index.min()), int(x.index.max()) + 1))
    v = full.to_numpy(float)
    peaks = []
    for i in np.flatnonzero(np.nan_to_num(v, nan=0.0) >= min_flux):
        if _max(v[max(0, i - half) : i]) < v[i] and _max(v[i + 1 : i + half + 1]) <= v[i]:
            peaks.append(int(full.index[i]))
    return peaks


def _rise(full: np.ndarray, i: int) -> float:
    """Highest value in the response window around position ``i`` over the median of the baseline window, minus 1; NaN without data."""
    if i + BASE[0] < 0 or i + RESP[1] >= len(full):
        return float("nan")
    base, win = full[i + BASE[0] : i + BASE[1] + 1], full[i + RESP[0] : i + RESP[1] + 1]
    if np.isfinite(base).sum() < 20 or np.isfinite(win).sum() < 10:
        return float("nan")
    return float(np.nanmax(win) / np.nanmedian(base) - 1.0)


def binom_tail(k: int, n: int, p: float = 0.1) -> float:
    """P(X >= k) for X ~ Binomial(n, p): the chance that at least ``k`` of ``n`` peaks beat the control 90th percentile when the
    variable ignores flares (each then beats it with probability 0.1)."""
    return float(sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def event_response(s: pd.Series, peaks: list[int], seed: int = 0) -> dict:
    """How the series rises around the flare peaks, against how it moves by chance.

    For each peak: the highest value from 10 minutes before to 30 minutes after, over the median of the hour that ended one hour
    earlier, minus 1. The same number is computed at up to ``N_CONTROL`` random times at least ``CTRL_GAP`` minutes from every
    peak. ``above`` is the share of peaks whose number exceeds the 90th percentile of the control times: about 0.10 when the
    series does not react to flares; ``p_above`` is the binomial chance of ``n_above`` or more of the peaks doing so then."""
    t0 = int(s.index.min())
    full = s.reindex(range(t0, int(s.index.max()) + 1)).to_numpy(float)
    ev = np.array([_rise(full, m - t0) for m in peaks], dtype=float)
    ev = ev[np.isfinite(ev)]
    out: dict = {"n_events": int(len(ev))}
    if len(ev) == 0:
        return out
    near = np.zeros(len(full), dtype=bool)
    for m in peaks:
        near[max(0, m - t0 - CTRL_GAP) : m - t0 + CTRL_GAP + 1] = True
    cand = np.flatnonzero(~near)
    if len(cand) == 0:
        return out
    pick = np.random.default_rng(seed).choice(cand, size=min(N_CONTROL, len(cand)), replace=False)
    ctrl = np.array([_rise(full, int(i)) for i in pick], dtype=float)
    ctrl = ctrl[np.isfinite(ctrl)]
    if len(ctrl) < 30:
        return out
    p90 = float(np.quantile(ctrl, 0.9))
    k = int((ev > p90).sum())
    out.update(
        resp_median=float(np.median(ev)),
        ctrl_median=float(np.median(ctrl)),
        ctrl_p90=p90,
        above=float(k / len(ev)),
        n_above=k,
        p_above=binom_tail(k, len(ev)),
        n_control=int(len(ctrl)),
    )
    return out


def euv_vs_xrs(t_euv, data: dict[str, np.ndarray], t_xrs, xrsb, seed: int = 0) -> list[dict]:
    """Per variable: valid share, matched minutes, rank correlation with log10 X-ray flux (each value over its UTC day's median),
    and the response around the M/X flare peaks of the X-ray series (``event_response``)."""
    x = _minutes(t_xrs, xrsb)
    x = x[np.isfinite(x) & (x > 0)]
    peaks = flare_peaks(x)
    rows = []
    for name, v in data.items():
        s = _minutes(t_euv, v)
        ok = s[np.isfinite(s) & (s > 0)]
        row: dict = {"variable": name, "valid_frac": float(len(ok) / max(len(s), 1)), "matched": 0}
        rows.append(row)
        if ok.empty:
            continue
        rel = ok / ok.groupby(ok.index.to_numpy() // 1440).transform("median")
        d = pd.concat({"rel": rel, "x": x}, axis=1, join="inner").dropna()
        row["matched"] = int(len(d))
        if len(d) < MIN_MATCHED:
            continue
        if (
            d["x"].nunique() > 1 and d["rel"].nunique() > 1
        ):  # a correlation needs both series to vary
            rho = d["rel"].corr(np.log10(d["x"]), method="spearman")
            if np.isfinite(rho):
                row["rho"] = float(rho)
        row.update(event_response(ok, peaks, seed))
    return rows


def reading(r: dict) -> str:
    """One plain sentence for a row of ``euv_vs_xrs`` (a judgement, not a test)."""
    if r.get("matched", 0) < MIN_MATCHED:
        return "too few matched minutes"
    n = r.get("n_events", 0)
    if n < MIN_EVENTS:
        head = f"only {n} M/X flare peaks with data: too few to read a response"
    elif "above" not in r:
        head = "too few control times to read a response"
    elif r["p_above"] < 0.01 and r["resp_median"] > r["ctrl_p90"]:
        head = "rises around M/X flare peaks"
    elif r["p_above"] < 0.01:
        head = (
            "a small rise around M/X flare peaks "
            "(beats chance, but the median rise is within the quiet-time spread)"
        )
    elif r["p_above"] < 0.05:
        head = "a weak, uncertain response around M/X flare peaks"
    else:
        head = "no clear response around M/X flare peaks"
    rho = r.get("rho")
    if rho is None:
        tail = "the X-ray flux does not vary in this sample"
    elif rho >= 0.7:
        tail = "moves with the X-ray flux (mostly the flares XRS already shows)"
    elif rho < 0.3:
        tail = "little relation to the X-ray flux"
    else:
        tail = "partly related to the X-ray flux"
    return f"{head}; {tail}"


def _cell(r: dict, key: str, percent: bool = True) -> str:
    """A number of a ``euv_vs_xrs`` row for the printed table: a percentage, or a signed number, or '-' when it was not computed."""
    if key not in r:
        return "-"
    return f"{100 * r[key]:.1f} %" if percent else f"{r[key]:+.2f}"


def actual_coverage(t, valid, start: date, end: date) -> dict:
    """Of each day of [start, end]: the share of its 1440 minutes with a valid value. Counts the days with at least half of them,
    the last such day, and the mean daily share per month."""
    idx = pd.to_datetime(np.asarray(t, dtype=float), unit="s")
    s = pd.Series(np.asarray(valid, dtype=float), index=idx)
    s = s[
        s.index.notna()
        & (s.index >= pd.Timestamp(start))
        & (s.index < pd.Timestamp(end) + pd.Timedelta(days=1))
    ]
    days = pd.date_range(start, end, freq="D")
    per_day = (s.groupby(s.index.floor("D")).sum() / 1440.0).reindex(days, fill_value=0.0)
    good = per_day[per_day >= 0.5]
    monthly = per_day.groupby(days.to_period("M")).mean()
    return {"days": int(len(days)), "good_days": int(len(good)),
            "last_good_day": good.index.max().date().isoformat() if len(good) else None,
            "monthly": {str(k): float(v) for k, v in monthly.items()}}  # fmt: skip


def coverage_files(
    files: list[dict], sat: int, start: date, end: date, max_bytes: int
) -> list[dict]:
    """One file per calendar year of [start, end]: the smallest one of the satellite that is named for the middle of that year
    (or of the part of it inside the period) and is within the download limit."""
    out: list[dict] = []
    for year in range(start.year, end.year + 1):
        a, b = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        f = pick_sample(files, sat, a + (b - a) / 2, max_bytes)
        if f and f not in out:
            out.append(f)
    return out


def xrs_sample(
    sat: int, start: date, days: int, local_dir: Path
) -> tuple[np.ndarray, np.ndarray, int]:
    """X-ray long channel (t_unix, W/m2) for ``days`` days from ``start``, downloaded into ``local_dir``; third value = days found."""
    src = make_source(SourceSpec(name="xrs", kind="nasa_goes_ncei", params={
        "satellite": sat, "local_dir": str(local_dir), "workers": 1}))  # fmt: skip
    ts, ss, found, listings = [], [], 0, {}
    for i in range(days):
        try:
            f = src._obtain(start + timedelta(days=i), listings)
        except SourceUnavailable:
            f = None
        if f is not None:
            t, soft, _ = read_goes_xrs_netcdf(f)
            ts.append(t)
            ss.append(soft)
            found += 1
    return (
        (np.concatenate(ts), np.concatenate(ss), found) if ts else (np.array([]), np.array([]), 0)
    )


def _fetch(f: dict, out: Path) -> tuple[Path, float]:
    """Download an EUVS file once into the samples folder; returns the path and the seconds taken (0 when it was already there)."""
    dest = out / "samples" / "euvs" / f["name"].split("/")[-1]
    t0 = time.time()
    if not dest.exists():
        download_file(f["url"], dest, timeout=300, retries=3)
        return dest, time.time() - t0
    return dest, 0.0


def check_euvs(a, cfg_periods: dict, out: Path, get=None) -> tuple[dict, bool]:
    print("1. GOES-R EUVS 1-minute irradiances (NetCDF, NCEI/NGDC)")
    rep: dict = {"satellites": {}}
    allfiles: dict[int, list[dict]] = {}
    for sat in (16, 17, 18):
        try:
            recs = euvs_files(sat, get)
        except SourceUnavailable as e:
            print(f"   GOES-{sat}: cannot read the listing ({e})")
            rep["satellites"][sat] = {"error": str(e)}
            continue
        allfiles[sat] = recs
        if not recs:
            print(
                f"   GOES-{sat}: the listing has no science-quality 1-minute files of the expected name"
            )
            rep["satellites"][sat] = {"files": 0}
            continue
        yearly = sorted(r["start"].year for r in recs if r["kind"] == "year")
        first, last = min(r["start"] for r in recs), max(r["end"] for r in recs)
        print(f"   GOES-{sat}: {len(recs)} files, named for {first} to {last}; yearly files: {', '.join(map(str, yearly)) or 'none'}")  # fmt: skip
        rep["satellites"][sat] = {"files": len(recs), "first": first.isoformat(), "last": last.isoformat(), "yearly": yearly}  # fmt: skip
    if not allfiles:
        return {**rep, "ok": False}, False

    print(
        "\n   Coverage of the periods the models use, by file NAMES (a yearly file counts as its whole year, so this can overstate):"
    )
    for label, (sat, s, e) in cfg_periods.items():
        cov = coverage(allfiles.get(sat, []), s, e)
        rep[label] = {**cov, "satellite": sat, "start": s.isoformat(), "end": e.isoformat()}
        last = cov["last_day"] or "no day"
        print(f"   {label:<22} GOES-{sat} {s} to {e}: {cov['covered']} of {cov['days']} days ({100 * cov['fraction']:.0f} %), last day named {last}")  # fmt: skip
    for label in cfg_periods:
        frac = rep[label]["fraction"]
        if frac < 0.95:
            what = (
                "a challenger could not be judged on the same windows as the live model"
                if label.startswith("test")
                else "the model could not be trained on the same years as the live one"
            )
            print(f"   NOTE: science-quality EUVS names cover only {100 * frac:.0f} % of the {label} period: {what} unless a later file (or the operational product) fills it.")  # fmt: skip

    cand = [(a.euvs_sat, a.start)] if a.euvs_sat else list(SAMPLES)
    sample = None
    for sat, start in cand:
        f = pick_sample(allfiles.get(sat, []), sat, date.fromisoformat(start), int(a.max_mb * 1024**2))  # fmt: skip
        if f:
            sample = (sat, date.fromisoformat(start), f)
            break
    ok = True
    if sample is None:
        print(f"\n   No file within {a.max_mb:.0f} MB covers the sample week: nothing to download (raise --max-mb or pass --euvs-sat/--start).")  # fmt: skip
        rep["sample"] = None
    else:
        sat, start, f = sample
        print(f"\n2. Sample: {f['name']} ({human(f['size'])}) for the week from {start}")
        try:
            dest, secs = _fetch(f, out)
            print(
                f"   {'downloaded in ' + format(secs, '.0f') + ' s' if secs else 'already downloaded'}"
            )
            t, data, flags, info = read_euvs(dest)
        except SourceUnavailable as e:
            print(f"   FAILED: {e}")
            return {**rep, "ok": False, "sample": f["name"], "error": str(e)}, False
        print(f"   {len(t)} minutes, {pd.Timestamp(t[0], unit='s'):%Y-%m-%d} to {pd.Timestamp(t[-1], unit='s'):%Y-%m-%d}; variables (names of the time axis):")  # fmt: skip
        for v in info:
            print(f"     {v['name']:<26} {','.join(v['dims']) or '-':<22} {str(v['shape']):<16} {v['units']:<14} {v['long_name'][:56]}")  # fmt: skip
        names = candidate_vars(data)
        rep["sample"] = {
            "file": f["name"],
            "minutes": int(len(t)),
            "variables": info,
            "compared": names,
        }
        if not names:
            print(
                "   no 1-D irradiance variable on the time axis was recognised: send the table above."
            )
            ok = False
        else:
            lo = pd.Timestamp(start, tz="UTC").timestamp()
            hi = pd.Timestamp(start + timedelta(days=a.days), tz="UTC").timestamp()
            sel = (t >= lo) & (t < hi)
            print(f"\n3. Against the GOES-{sat} X-ray flux, {a.days} days from {start}")
            tx, sx, found = xrs_sample(sat, start, a.days, out / "samples" / f"xrs_g{sat}")
            print(f"   X-ray day files found: {found} of {a.days}")
            peaks = (
                flare_peaks(_minutes(tx, sx).pipe(lambda x: x[np.isfinite(x) & (x > 0)]))
                if found
                else []
            )
            print(f"   M/X flare peaks in the X-ray series (peak of at least {FLARE:.0e} W/m2, highest within {HALF} min either side): {len(peaks)}")  # fmt: skip
            rows = euv_vs_xrs(t[sel], {n: data[n][sel] for n in names}, tx, sx) if found else []
            print("   'flare' = median rise of the variable around those peaks; 'control p90' = the rise that 90 % of random quiet times exceed;")  # fmt: skip
            print("   'above' = share of flare peaks whose rise beats the control p90: about 10 % if the variable ignores flares, and 'p' is the")  # fmt: skip
            print("   chance of that many or more beating it if it did (binomial, 10 %). Up to 16 variables are read, so one p near 0.05 means little.")  # fmt: skip
            print(f"   {'variable':<16}{'valid':>7}{'minutes':>9}{'peaks':>7}{'flare':>9}{'control p90':>13}{'above':>8}{'p':>9}{'rank corr':>11}   reading")  # fmt: skip
            for r in rows:
                r["reading"] = reading(r)
                above = "-" if "above" not in r else f"{100 * r['above']:.0f} %"
                pval = (
                    "-"
                    if "p_above" not in r
                    else f"{r['p_above']:.4f}"
                    if r["p_above"] >= 1e-4
                    else "<0.0001"
                )
                print(f"   {r['variable']:<16}{100 * r['valid_frac']:>6.0f}%{r['matched']:>9}{r.get('n_events', 0):>7}{_cell(r, 'resp_median'):>9}{_cell(r, 'ctrl_p90'):>13}{above:>8}{pval:>9}{_cell(r, 'rho', False):>11}   {r['reading']}")  # fmt: skip
            rep["flare_response"] = rows
            fl = flag_summary(flags, names, sel)
            if fl:
                print(
                    "   Flag values in the sample week (what each value means is in the EUVS readme; the flags are NOT applied here):"
                )
                for n, dist in fl.items():
                    print(f"     {n + '_flag':<20} " + ", ".join(f"{k}: {100 * v:.1f} %" for k, v in sorted(dist.items())))  # fmt: skip
            rep["flags"] = {n: {str(k): v for k, v in d.items()} for n, d in fl.items()}

    if not a.no_coverage:
        ok = _test_coverage(a, cfg_periods, allfiles, out, rep) and ok
    return {**rep, "ok": ok}, ok


def _test_coverage(a, cfg_periods: dict, allfiles: dict, out: Path, rep: dict) -> bool:
    """Read the yearly files that hold the test period and count the days that really have data (names can overstate)."""
    label = next((k for k in cfg_periods if k.startswith("test")), None)
    if label is None:
        return True
    sat, start, end = cfg_periods[label]
    picks = coverage_files(allfiles.get(sat, []), sat, start, end, int(a.max_mb * 1024**2))
    print(f"\n4. What the {label} period really holds (from inside the files, not their names): {', '.join(f['name'] for f in picks) or 'no file within the size limit'}")  # fmt: skip
    if not picks:
        return False
    ts, vs, var = [], [], None
    for f in picks:
        try:
            dest, secs = _fetch(f, out)
            t, data, _, _ = read_euvs(dest)
        except SourceUnavailable as e:
            print(f"   FAILED on {f['name']}: {e}")
            return False
        names = candidate_vars(data)
        var = var or next((n for n in names if "304" in n), names[0] if names else None)
        if var not in data:
            print(f"   {f['name']}: no variable {var}")
            return False
        ts.append(t)
        vs.append(np.isfinite(data[var]) & (data[var] > 0))
        print(f"   {f['name']}: {pd.Timestamp(t[0], unit='s'):%Y-%m-%d} to {pd.Timestamp(t[-1], unit='s'):%Y-%m-%d}" + (f" (downloaded in {secs:.0f} s)" if secs else ""))  # fmt: skip
    cov = actual_coverage(np.concatenate(ts), np.concatenate(vs), start, end)
    rep["test_actual"] = {**cov, "variable": var}
    print(f"   Valid value of {var} (finite and positive; flags not applied): {cov['good_days']} of {cov['days']} days have at least half of their minutes, last such day {cov['last_good_day']}")  # fmt: skip
    months = list(cov["monthly"].items())
    for k in range(0, len(months), 6):
        print("     " + "   ".join(f"{m} {100 * v:3.0f} %" for m, v in months[k : k + 6]))
    return True


# -------------------------------------------------------------------------------------------- AIA / SUVI
def image_summary(files: list[dict]) -> dict:
    """File count, median size, and (for AIA names) wavelengths and the median gap between images of one wavelength."""
    sizes = [f["size"] for f in files if f["size"]]
    out: dict = {"files": len(files), "median_bytes": int(np.median(sizes)) if sizes else None}
    waves: dict[str, list[float]] = {}
    for f in files:
        m = AIA_FILE.match(f["name"])
        if m:
            stamp = datetime.strptime(m.group(1) + m.group(2).ljust(6, "0"), "%Y%m%d%H%M%S")
            ts = stamp.replace(tzinfo=timezone.utc).timestamp()
            waves.setdefault(m.group(3), []).append(ts)
    if waves:
        gaps = [np.diff(sorted(v)) for v in waves.values() if len(v) > 1]
        out["wavelengths"] = {w: len(v) for w, v in sorted(waves.items())}
        out["cadence_s"] = float(np.median(np.concatenate(gaps))) if gaps else None
    return out


def read_fits_image(path: str | Path) -> dict:
    from astropy.io import fits

    with fits.open(path) as hdul:
        for h in hdul:
            if h.data is not None and getattr(h.data, "ndim", 0) == 2:
                arr = np.asarray(h.data, dtype=float)
                hd = h.header
                return {"shape": list(arr.shape), "median": float(np.nanmedian(arr)), "max": float(np.nanmax(arr)),
                        "date_obs": str(hd.get("DATE-OBS") or hd.get("T_OBS") or ""), "exptime": hd.get("EXPTIME"),
                        "wavelength": hd.get("WAVELNTH"), "quality": hd.get("QUALITY")}  # fmt: skip
    raise SourceUnavailable(f"{path}: no two-dimensional image in the file")


def volume_lines(size: int | None, days: int, label: str) -> list[dict]:
    """Disk needed for ``days`` days at a few cadences, one wavelength, from the median file size."""
    if not size:
        return []
    return [{"label": label, "cadence": c, "per_day": n, "bytes": int(size * n * days)}
            for c, n in (("every 2 min", 720), ("every 10 min", 144), ("hourly", 24))]  # fmt: skip


def aia_hour_url(day: date, hour: int) -> str:
    """Folder of one hour, as the documented hierarchy year/month/day/H<hh>00/ (the folder levels above it are not listed by the server)."""
    return f"{AIA_ROOT}{day:%Y}/{day:%m}/{day:%d}/H{hour:02d}00/"


def _newest_folder(url: str, get, max_levels: int = 4) -> tuple[str, bool]:
    """Follow the lexically last sub-folder (year, month, day, hour) from ``url``; return where it ended and whether files were there."""
    for _ in range(max_levels):
        try:
            entries = get(url)
        except SourceUnavailable:
            return url, False
        if any(not e["dir"] and FITS_FILE.search(e["name"]) for e in entries):
            return url, True
        subs = sorted(
            e["name"] for e in entries if e["dir"] and re.fullmatch(r"(\d+|H\d+)/", e["name"])
        )
        if not subs:
            return url, False
        url += subs[-1]
    return url, False


def aia_reach(get=None, n_years: int = 3) -> dict:
    """Which year folders the top listing names and how far into the newest ones the server lets us go.

    The hour folder of one chosen day can be missing for a boring reason (that year is not served at that path), so this looks
    at the newest years instead: it says whether 2025 and 2026, the test period, exist there at all."""
    get = get or listing
    try:
        top = get(AIA_ROOT)
    except SourceUnavailable as e:
        return {"top_ok": False, "error": str(e), "years": [], "tried": {}}
    years = sorted(
        int(e["name"][:4]) for e in top if e["dir"] and re.fullmatch(r"\d{4}/", e["name"])
    )
    tried: dict[int, str] = {}
    newest_ok = None
    for y in years[::-1][:n_years]:
        try:
            entries = get(f"{AIA_ROOT}{y}/")
        except SourceUnavailable as e:
            tried[y] = f"not readable ({e})"
            continue
        tried[y] = f"readable, {len(entries)} entries"
        if newest_ok is None:
            newest_ok = y
    rep = {"top_ok": True, "years": years, "tried": tried, "newest_readable_year": newest_ok}
    if newest_ok is not None:
        rep["newest_folder"], rep["newest_has_files"] = _newest_folder(
            f"{AIA_ROOT}{newest_ok}/", get
        )
    return rep


def print_aia_reach(r: dict) -> None:
    if not r["top_ok"]:
        print(f"   the top folder is not readable either ({r['error']})")
        return
    ys = r["years"]
    print(f"   the top folder names {len(ys)} year folders: {ys[0]}..{ys[-1]}" if ys else "   the top folder names no year folder")  # fmt: skip
    for y, what in r["tried"].items():
        print(f"     {y}/: {what}")
    if r.get("newest_readable_year") is None:
        print("   none of the newest year folders can be read: the archive is not served at this path for recent years (or not at all)")  # fmt: skip
    else:
        end = "files are there" if r["newest_has_files"] else "no image files found down that path"
        print(
            f"   following the newest folders from {r['newest_readable_year']}/ ends at {r['newest_folder']}: {end}"
        )
    need = [y for y in (2025, 2026) if y not in ys]
    print(f"   test-period years missing from the listing: {need}" if need else "   2025 and 2026 are both named in the listing (that alone does not show they hold data)")  # fmt: skip


def check_aia(a, days_total: int, out: Path, get=None) -> tuple[dict, bool]:
    print("\n5. SDO/AIA synoptic images, 1024 x 1024, 2-minute cadence (FITS, JSOC)")
    get = get or listing
    day = date.fromisoformat(a.aia_date)
    url, note = aia_hour_url(day, a.aia_hour), ""
    try:
        entries = get(url)
    except SourceUnavailable as e:
        entries, note = [], str(e)
    files = [e for e in entries if not e["dir"] and FITS_FILE.search(e["name"])]
    name = f"AIA{day:%Y%m%d}_{a.aia_hour:02d}00_{a.aia_wave:04d}.fits"  # the documented file name
    rep: dict = {"ok": True, "url": url}
    if files:
        summ = image_summary(files)
        print(f"   hour folder {url}  ({summ['files']} files)")
        print(f"   wavelengths and images in the hour: {summ.get('wavelengths')}; median gap {summ.get('cadence_s')} s; median size {human(summ['median_bytes'])}")  # fmt: skip
        rep["summary"] = summ
        pick = next((f for f in files if (m := AIA_FILE.match(f["name"])) and int(m.group(3)) == a.aia_wave), None)  # fmt: skip
        if pick is None:
            print(f"   no {a.aia_wave} A image in that hour: pick another with --aia-wave")
            return {**rep, "ok": False}, False
        name = pick["name"]
    else:
        print(f"   the hour folder {url} gave no listing ({note or 'no image files in it'}); trying the documented file name directly")  # fmt: skip
        print(f"   what the server returned for the folder: {preview(url)}")
        print(f"   and for the top folder: {preview(AIA_ROOT)}")
        rep["reach"] = aia_reach(get)
        print_aia_reach(rep["reach"])
    dest = out / "samples" / "aia" / name
    try:
        t0 = time.time()
        if not dest.exists():
            download_file(url + name, dest, timeout=120, retries=3)
        secs = max(time.time() - t0, 1e-3)
        img = read_fits_image(dest)
    except (SourceUnavailable, OSError, ValueError) as e:
        print(f"   FAILED to download or read {name}: {e}")
        return {**rep, "ok": False, "error": str(e)}, False
    size = dest.stat().st_size
    print(f"   sample {name}: {human(size)} in {secs:.1f} s, image {img['shape']}, DATE-OBS {img['date_obs']}, exposure {img['exptime']} s, quality flag {img['quality']}")  # fmt: skip
    rep.update(sample=name, image=img, bytes=size, seconds=secs)
    print(
        f"\n   Disk for {days_total} days (training start to end of test), one wavelength, at the size of that file:"
    )
    vols = volume_lines(size, days_total, f"{a.aia_wave} A")
    for v in vols:
        n_files = v["per_day"] * days_total
        hours = n_files * secs / 3600
        print(f"     {v['cadence']:<13} {human(v['bytes']):>9}   {n_files:>8} files, about {hours:.1f} h to download one after another at this file's speed (an upper estimate)")  # fmt: skip
    rep["volume"] = vols
    print("   Definitive files appear about 7 days after observation; the near-real-time copy (folder nrt/, 3-minute cadence, 15-20 min latency)")  # fmt: skip
    print("   is what a live forecast would have to read. Training on the definitive ones and running on the NRT ones is a mismatch to test.")  # fmt: skip
    return rep, True


def check_suvi(a, days_total: int, out: Path, get=None) -> tuple[dict, bool]:
    print(f"\n6. GOES-R SUVI level-2 composite images, {a.suvi_wave} A (FITS, NCEI/NGDC): layout and size only, nothing downloaded")  # fmt: skip
    day = date.fromisoformat(a.aia_date)
    rep: dict = {"ok": True, "satellites": {}}
    ok_all = False
    for sat in (16, 18):
        root = SUVI_ROOT.format(sat=sat, wave=a.suvi_wave)
        try:
            res = descend(root, [f"{day:%Y}/", f"{day:%m}/", f"{day:%d}/"], FITS_FILE, get)
        except SourceUnavailable as e:
            print(f"   GOES-{sat}: cannot read {root}: {e}")
            rep["satellites"][sat] = {"error": str(e)}
            continue
        if not res["ok"]:
            print(f"   GOES-{sat}: stopped at {res['url']}; the listing showed: {', '.join(res['seen']) or '(nothing)'}")  # fmt: skip
            if not res["seen"]:
                print(f"            what the server returned: {preview(res['url'])}")
                print("            that is a web page, not a folder listing: the documented layout has probably moved. SUVI shows the same Sun as AIA, so it is not pursued further here")  # fmt: skip
            rep["satellites"][sat] = {"stopped_at": res["url"], "seen": res["seen"]}
            continue
        summ = image_summary(res["files"])
        ok_all = True
        print(f"   GOES-{sat}: {res['url']}  {summ['files']} files that day, median size {human(summ['median_bytes'])}; first: {res['files'][0]['name']}")  # fmt: skip
        rep["satellites"][sat] = {"url": res["url"], "summary": summ, "volume_per_day_bytes": (summ["median_bytes"] or 0) * summ["files"]}  # fmt: skip
        if summ["median_bytes"]:
            print(f"            about {human(summ['median_bytes'] * summ['files'])} a day, {human(summ['median_bytes'] * summ['files'] * days_total)} for {days_total} days (one wavelength)")  # fmt: skip
    rep["ok"] = ok_all
    return rep, ok_all


# ------------------------------------------------------------------------------------------------- main
def _d(x) -> date:
    return date.fromisoformat(str(x)[:10])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/noaa_all_chrono.yaml")
    ap.add_argument(
        "--only", default="euvs,aia,suvi", help="comma-separated subset of euvs,aia,suvi"
    )
    ap.add_argument("--euvs-sat", type=int, help="satellite of the EUVS sample (default: GOES-18 May 2024, else GOES-16 September 2017)")  # fmt: skip
    ap.add_argument(
        "--start", default=SAMPLES[0][1], help="first day of the EUVS sample week (with --euvs-sat)"
    )
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--no-coverage", action="store_true",
                    help="skip part 4 (reads the yearly EUVS files of the test period, two downloads of about 40 MB each)")  # fmt: skip
    ap.add_argument(
        "--max-mb", type=float, default=100.0, help="largest EUVS file the script will download"
    )
    ap.add_argument("--aia-date", default="2024-05-10")
    ap.add_argument("--aia-hour", type=int, default=12)
    ap.add_argument("--aia-wave", type=int, default=131, help="AIA wavelength in angstrom (131 and 94 see flaring plasma; 193 the corona)")  # fmt: skip
    ap.add_argument("--suvi-wave", type=int, default=131)
    ap.add_argument("--out", default="runs/data_options_check")
    a = ap.parse_args(argv)
    want = {w.strip() for w in a.only.split(",") if w.strip()}
    if not want <= {"euvs", "aia", "suvi"}:
        print(f"--only takes euvs, aia, suvi; got {a.only}")
        return 2

    cfg = load_config(a.config)
    train, test = cfg.source("goes16_all").params, cfg.source("goes18_test").params
    periods = {
        "training (GOES-16)": (16, _d(train["start"]), _d(train["end"])),
        "test (GOES-18)": (18, _d(test["start"]), _d(test["end"])),
    }
    days_total = (_d(test["end"]) - _d(train["start"])).days + 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    report, oks = (
        {"periods": {k: [v[0], v[1].isoformat(), v[2].isoformat()] for k, v in periods.items()}},
        {},
    )
    for key, fn in (("euvs", lambda: check_euvs(a, periods, out)), ("aia", lambda: check_aia(a, days_total, out)),
                    ("suvi", lambda: check_suvi(a, days_total, out))):  # fmt: skip
        if key not in want:
            continue
        try:
            report[key], oks[key] = fn()
        except (
            SourceUnavailable,
            OSError,
            ValueError,
        ) as e:  # one archive failing must not hide the others
            print(f"   {key}: FAILED ({type(e).__name__}: {e})")
            report[key], oks[key] = {"ok": False, "error": str(e)}, False
    print("\nSummary: " + ", ".join(f"{k} {'ok' if v else 'NOT OK'}" for k, v in oks.items()))
    print(
        "This measured availability, layout and (EUVS) flare response only. Whether any of it forecasts better is decided by a trained"
    )
    print(
        "challenger judged with scripts/compare_stacks.py (alpha 0.01: it would be the fifth candidate scored on GOES-18)."
    )
    (out / "data_options_check.json").write_text(json.dumps(report, indent=2, default=str))
    print("\nPaste this output.")
    return 0 if all(oks.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
