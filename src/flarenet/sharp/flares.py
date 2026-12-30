"""Which M/X flares can be tied to a magnetically measured active region?

A region-level forecast needs, for every flare, the active region that produced it: the region's magnetic history is
the input, "this region flared in the next hours" the label. NOAA's GOES XRS flare report lists flares with the NOAA
active-region number that SWPC assigned; SHARP records carry the NOAA number of the region they track (``NOAA_AR``).
This module reads the flare report and counts how many major flares have a region number, and how many of those had
a SHARP record for that region at least ``lead_min`` minutes before the flare peak (what a forecast could have used).

Nothing here trains anything. It exists to find out, before any model is built, whether the labels are there.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

import numpy as np
import pandas as pd

REPORT_BASE = (
    "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/multi/l2/data/"
    "xrsf-l2-flrpt_science/csv/"
)
REPORT_PAGE = "https://www.ncei.noaa.gov/products/goes-r-extreme-ultraviolet-xray-irradiance"

_TIME = (
    "peak_time",
    "event_peak_time",
    "time_peak",
    "peak_datetime",
    "max_time",
    "maximum_time",
    "tpeak",
    "time",  # last: in NOAA's XRS flare report ``time`` IS the flare peak (start_time and end_time are separate columns)
)
_CLASS = ("flare_class", "goes_class", "class", "xray_class", "flare_class_str", "class_str")
_AR = ("active_region", "noaa_ar", "noaa_region", "region", "ar", "active_region_number", "region_number",
       "reg", "noaa_active_region", "ar_number", "noaa_ar_number")  # fmt: skip


def csv_links(html: str) -> list[str]:
    """The .csv links of a web directory listing, in page order and without repeats."""
    seen, out = set(), []
    for href in re.findall(r"""href\s*=\s*["']([^"']+?\.csv)["']""", html, flags=re.I):
        if href not in seen:
            seen.add(href)
            out.append(href)
    return out


def pick_report(links: list[str]) -> str | None:
    """The mission-length report among the links, or None when it cannot be told (the caller then lists them).

    NOAA names it ``..._s19950103_e20261213_...`` (start and end date of the whole record) next to one file per year
    ``..._y2017_...``; of several start-end files the one that ends last wins."""
    span = [(m.group(1), x) for x in links if (m := re.search(r"_s\d{8}_e(\d{8})[_.]", x))]
    if span:
        return max(span)[1]
    mission = [x for x in links if re.search(r"mission|all[_-]?years|full", x, re.I)]
    if len(mission) == 1:
        return mission[0]
    return links[0] if len(links) == 1 else None


def fetch_report(
    dest_dir, name: str | None = None, timeout: float = 60.0
) -> tuple[Path | None, str]:
    """Download the flare report into ``dest_dir``. Returns (path or None, message for the person)."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(REPORT_BASE, timeout=timeout) as r:  # noqa: S310 (fixed https address)
            links = csv_links(r.read().decode("utf-8", "replace"))
    except Exception as e:
        return None, (
            f"could not read the directory listing ({type(e).__name__}: {e}). Download the XRS flare report (CSV) "
            f"from {REPORT_PAGE}, then run again with --report <file>."
        )
    chosen = name or pick_report(links)
    if chosen is None:
        shown = "\n   ".join(links[:30]) or "(no .csv links found)"
        return (
            None,
            f"cannot tell which file is the mission-length report. Files:\n   {shown}\nPick one with --file NAME.",
        )
    target = dest_dir / Path(chosen).name
    try:
        with urlopen(urljoin(REPORT_BASE, chosen), timeout=timeout) as r:  # noqa: S310
            target.write_bytes(r.read())
    except Exception as e:
        return (
            None,
            f"download of {chosen} failed ({type(e).__name__}: {e}). Use --report <file> with a manual download.",
        )
    return target, f"downloaded {target}"


def _norm(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


def _find(
    cols: dict[str, str], exact: tuple[str, ...], contains: tuple[str, ...] = (), avoid=()
) -> str | None:
    for e in exact:
        if e in cols:
            return cols[e]
    for k, orig in cols.items():
        if all(x in k for x in contains) and contains and not any(a in k for a in avoid):
            return orig
    return None


def load_flare_report(path) -> pd.DataFrame:
    """The report as ``t_peak`` (UTC), ``cls`` (A/B/C/M/X), ``mag`` and ``ar`` (NOAA number, <NA> when none)."""
    raw = pd.read_csv(path, comment="#", low_memory=False)
    cols = {_norm(c): c for c in raw.columns}
    tc = (
        _find(cols, _TIME, ("peak", "time"))
        or _find(cols, (), ("peak", "date"))
        or _find(cols, (), ("max", "time"))
    )
    cc = _find(cols, _CLASS, ("class",), avoid=("flag", "quality"))
    ac = _find(cols, _AR, ("region",), avoid=("lat", "lon", "flag", "loc")) or _find(
        cols, (), ("noaa", "ar"), avoid=("lat", "lon")
    )
    missing = [
        n
        for n, c in (("peak time", tc), ("flare class", cc), ("active region number", ac))
        if c is None
    ]
    if missing:
        raise ValueError(
            f"cannot find the column(s) for {', '.join(missing)} in {Path(path).name}. Columns: {list(raw.columns)}"
        )
    t = pd.to_datetime(raw[tc], errors="coerce", utc=True)
    txt = raw[cc].astype(str).str.strip().str.upper()
    cls = txt.str.extract(r"^([ABCMX])")[0]
    mag = pd.to_numeric(txt.str.extract(r"^[ABCMX]\s*([0-9]*\.?[0-9]+)")[0], errors="coerce")
    ar = pd.to_numeric(raw[ac], errors="coerce")
    ar = ar.where(ar > 0).astype("Int64")
    out = pd.DataFrame({"t_peak": t, "cls": cls, "mag": mag, "ar": ar}).dropna(
        subset=["t_peak", "cls"]
    )
    return out.sort_values("t_peak", ignore_index=True)


def link_to_regions(
    flares: pd.DataFrame, sharp: pd.DataFrame, lead_min: float = 180.0, window_h: float = 72.0
) -> pd.DataFrame:
    """Add ``linked`` (a SHARP record of the flare's region existed at least ``lead_min`` before the peak and not more
    than ``window_h`` earlier than that), ``last_seen_h`` (hours between that record and the peak), and ``central``
    (that record's patch was within 70 degrees of the central meridian). Region numbers are compared modulo 10000:
    SWPC reports use four digits, SHARP the full number, and no two regions of one decade share the last four."""
    out = flares.copy()
    out["linked"], out["last_seen_h"], out["central"] = False, np.nan, False
    if sharp.empty or "NOAA_AR" not in sharp:
        return out
    s = sharp[sharp["NOAA_AR"] > 0].copy()
    s["ar4"] = (s["NOAA_AR"] % 10000).astype(int)
    by_region = {k: g.sort_values("t") for k, g in s.groupby("ar4")}
    lead = pd.Timedelta(minutes=lead_min)
    for i, row in out.iterrows():
        if pd.isna(row["ar"]) or int(row["ar"]) % 10000 not in by_region:
            continue
        g = by_region[int(row["ar"]) % 10000]
        usable = row["t_peak"] - lead
        pos = g["t"].searchsorted(usable, side="right") - 1
        if pos < 0:
            continue
        seen = g.iloc[pos]
        age = (row["t_peak"] - seen["t"]).total_seconds() / 3600.0
        if age - lead_min / 60.0 > window_h:
            continue
        out.at[i, "linked"], out.at[i, "last_seen_h"] = True, age
        lon = seen.get("LON_FWT", np.nan)
        out.at[i, "central"] = bool(np.isfinite(lon) and abs(lon) <= 70.0)
    return out


def coverage(linked: pd.DataFrame) -> pd.DataFrame:
    """Per year: major flares, how many have a region number, how many of those were linked, and were central."""
    d = linked.assign(
        year=linked["t_peak"].dt.year,
        has=linked["ar"].notna(),
        both=linked["linked"] & linked["central"],
    )
    g = d.groupby("year")
    t = pd.DataFrame({
        "major_flares": g.size(), "with_region_number": g["has"].sum(),
        "linked_to_sharp": g["linked"].sum(), "linked_central": g["both"].sum(),
    }).astype(int)  # fmt: skip
    total = t.sum()
    total.name = "all"
    return pd.concat([t, total.to_frame().T]).astype(int)
