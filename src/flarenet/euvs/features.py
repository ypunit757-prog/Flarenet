"""From EUVS yearly files to a few numbers per forecast time, built only from data at least ``latency_min`` old.

Every feature is RELATIVE (a change, or a level against the line's own last 24 hours), never an absolute irradiance: the
training years come from GOES-16 and the test years from GOES-18, two instruments whose absolute calibrations differ, and
a tree model that learned an absolute level on one would be wrong on the other. Each satellite's features are computed from
that satellite's own series, so no cross-instrument offset enters. For each line (log10 of the irradiance):

    euv_<line>_rel24   mean of the last 10 minutes minus the median of the last 24 hours
    euv_<line>_d30     mean of the last 10 minutes minus the same mean 30 minutes earlier
    euv_<line>_d180    the same, 180 minutes earlier
    euv_<line>_max90   highest minute of the last 90 minutes minus the median of the last 24 hours

A value that is missing, not positive or flagged (flag other than 0) is treated as missing: a gap gives NaN, never an
old value presented as new. Caveat: these are the SCIENCE-quality files, reprocessed after the fact; a live forecast would
read the operational product, which can differ (a gain found here must be re-checked on that before going live).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from flarenet.sources.base import SourceUnavailable
from flarenet.sources.nasa.netcdf import TIME_VARS, cf_time_to_unix

LINES = (
    "irr_256", "irr_284", "irr_304", "irr_1175", "irr_1216", "irr_1335", "irr_1405", "MgII_standard",
)  # fmt: skip
FILE = re.compile(r"^sci_euvs-l2-avg1m_g(\d\d)_y(\d{4})_v([\d\-]+)\.nc$")
CUR_MIN, BASE_MIN, MAX_MIN = 10, 24 * 60, 90
SHIFTS = (30, 180)


def feature_names(lines=LINES) -> list[str]:
    return [f"euv_{ln}_{k}" for ln in lines for k in ("rel24", *(f"d{m}" for m in SHIFTS), "max90")]


def version_key(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("-") if x.isdigit())


def cached_files(cache_dir, sat: int) -> dict[int, Path]:
    """Year -> file of the satellite in ``cache_dir``; when a year has two versions, the newest."""
    best: dict[int, tuple[tuple[int, ...], Path]] = {}
    for f in Path(cache_dir).glob("sci_euvs-l2-avg1m_g*_y*_v*.nc"):
        m = FILE.match(f.name)
        if m and int(m.group(1)) == sat:
            year, ver = int(m.group(2)), version_key(m.group(3))
            if year not in best or ver > best[year][0]:
                best[year] = (ver, f)
    return {y: p for y, (_, p) in sorted(best.items())}


def _flag_name(line: str) -> str:
    return "MgII_flag" if line.lower().startswith("mgii") else f"{line}_flag"


def read_year(path, lines=LINES, apply_flag: bool = True) -> tuple[pd.DataFrame, dict]:
    """One yearly file: a frame indexed by UTC minute with one column per line (NaN where missing, not positive or flagged),
    and what was found: ``missing`` lines, and per line how many flagged minutes still had a value."""
    try:
        import netCDF4
    except ImportError as e:
        raise SourceUnavailable("Reading NetCDF needs: pip install 'flarenet[netcdf]'") from e
    with netCDF4.Dataset(str(path)) as ds:
        tname = next((n for n in TIME_VARS if n in ds.variables), None)
        if tname is None:
            raise SourceUnavailable(
                f"{path}: no time variable among {TIME_VARS}; found {sorted(ds.variables)}"
            )
        tv = ds.variables[tname]
        t = cf_time_to_unix(np.ma.filled(tv[:].astype(float), np.nan), getattr(tv, "units", None))
        cols, missing, flagged = {}, [], {}
        for line in lines:
            if line not in ds.variables:
                missing.append(line)
                continue
            v = np.ma.filled(ds.variables[line][:].astype("float64"), np.nan)
            v = np.where(np.isfinite(v) & (v > 0), v, np.nan)
            fname = _flag_name(line)
            if apply_flag and fname in ds.variables:
                f = np.ma.filled(ds.variables[fname][:].astype("float64"), np.nan)
                bad = ~(f == 0)  # a missing flag is not a good one
                flagged[line] = int((bad & np.isfinite(v)).sum())
                v = np.where(bad, np.nan, v)
            cols[line] = v
    idx = pd.to_datetime(np.rint(t / 60.0) * 60.0, unit="s", utc=True)
    df = pd.DataFrame(cols, index=idx)
    df = df[df.index.notna() & ~df.index.duplicated()].sort_index()
    return df, {"missing": missing, "flagged_with_value": flagged}


def load_satellite(
    cache_dir, sat: int, lines=LINES, apply_flag: bool = True
) -> tuple[pd.DataFrame, list[dict]]:
    """Every cached yearly file of a satellite as one frame, and one info dict per file (name, rows, missing lines, ...)."""
    frames, infos = [], []
    for year, path in cached_files(cache_dir, sat).items():
        df, info = read_year(path, lines, apply_flag)
        frames.append(df)
        infos.append({"file": path.name, "year": year, "minutes": int(len(df)), **info})
    if not frames:
        return pd.DataFrame(columns=list(lines), index=pd.DatetimeIndex([], tz="UTC")), infos
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated()], infos


def minute_features(df: pd.DataFrame, lines=LINES) -> pd.DataFrame:
    """The features of the module docstring at every minute of ``df`` (one satellite). Each row uses only that minute and earlier."""
    if df.empty:
        return pd.DataFrame(index=df.index)
    grid = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="min"))
    out = {}
    for ln in lines:
        if ln not in grid:
            continue
        lg = np.log10(grid[ln])
        cur = lg.rolling(CUR_MIN, min_periods=3).mean()
        base = lg.rolling(BASE_MIN, min_periods=BASE_MIN // 2).median()
        out[f"euv_{ln}_rel24"] = cur - base
        for m in SHIFTS:
            out[f"euv_{ln}_d{m}"] = cur - cur.shift(m)
        out[f"euv_{ln}_max90"] = lg.rolling(MAX_MIN, min_periods=30).max() - base
    return pd.DataFrame(out)


def attach(
    features: dict[int, pd.DataFrame],
    segments: list[tuple[pd.Timestamp | None, int]],
    times: pd.DatetimeIndex,
    latency_min: float = 10.0,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """The feature row each forecast time could have known, aligned to ``times`` (a UTC DatetimeIndex).

    ``segments`` says which satellite serves which times: ``[(None, 16), (switch, 18)]`` means GOES-16 before ``switch`` and
    GOES-18 from it on. The row used is the one of the minute ``latency_min`` before the forecast time."""
    times = pd.DatetimeIndex(times)
    cols = columns or sorted({c for f in features.values() for c in f.columns})
    arr = np.full((len(times), len(cols)), np.nan)
    if len(times) and features:
        q = (times - pd.Timedelta(minutes=latency_min)).floor("min")
        seg = np.zeros(len(q), dtype=int)
        for k, (start, _) in enumerate(segments):
            if start is not None:
                seg[np.asarray(q >= start)] = k
        for k, (_, sat) in enumerate(segments):
            sel = np.flatnonzero(seg == k)
            f = features.get(sat)
            if len(sel) and f is not None and not f.empty:
                arr[sel] = f.reindex(q[sel]).reindex(columns=cols).to_numpy(float)
    return pd.DataFrame(arr, index=times, columns=cols)
