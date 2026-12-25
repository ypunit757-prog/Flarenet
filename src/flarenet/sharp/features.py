"""From SHARP records to a few numbers per hour that describe the whole visible disk, and to the rows of a forecast.

One row of the cache is one active-region patch at one time. A full-disk 6-hour forecast needs one set of numbers per
time, so the patches are summarised: how many are on the disk, the total and the largest unsigned magnetic flux, free
energy, shear and so on, and how those totals changed over the last day (flux emergence is the physical warning).
Patches near the limb are left out of the totals (projection effects make their fields unreliable; Bobra and Couvidat
use the central 68 degrees); they are still counted in ``m_n_all``.

What a forecast issued at time t may use: only records at least ``latency_min`` older than t (the definitive series
is not available that quickly, the near-real-time one is, with an unknown lag: measure it with ``scripts/sharp_check.py``
before trusting this experiment for a live forecast), and nothing older than ``max_age_h`` (a gap in HMI data gives
NaN, never an old value presented as new).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from flarenet.sharp.fetch import SERIES, parse_trec

MAX_LON = 70.0  # degrees from the central meridian
# feature -> (SHARP keyword, how to combine the patches of one time)
AGG = {
    "m_usflux_sum": ("USFLUX", "sum"), "m_usflux_max": ("USFLUX", "max"),
    "m_totpot_sum": ("TOTPOT", "sum"), "m_totpot_max": ("TOTPOT", "max"),
    "m_totusjh_max": ("TOTUSJH", "max"), "m_totusjz_max": ("TOTUSJZ", "max"),
    "m_savncpp_max": ("SAVNCPP", "max"), "m_shrgt45_max": ("SHRGT45", "max"),
    "m_meanshr_max": ("MEANSHR", "max"), "m_meangam_max": ("MEANGAM", "max"),
    "m_rvalue_max": ("R_VALUE", "max"),
    "m_area_sum": ("AREA_ACR", "sum"), "m_area_max": ("AREA_ACR", "max"),
}  # fmt: skip
CHANGE = (
    "m_usflux_sum",
    "m_totpot_sum",
    "m_rvalue_max",
)  # their change over the last 24 hours is also a feature
COLUMNS = ["m_n", "m_n_all", *AGG, *[f"{c}_d24" for c in CHANGE]]


def clean(df: pd.DataFrame, where: str = "records") -> pd.DataFrame:
    """Raw keyword records (one row per region and time, any column case) to the form the rest of this module uses:
    upper-case names, ``t`` as UTC time, numbers as numbers, one row per (time, region), sorted by time."""
    df = df.copy()
    df.columns = [str(c).upper() if str(c).lower() != "t" else "t" for c in df.columns]
    if "T_REC" not in df or "HARPNUM" not in df:
        raise ValueError(f"{where}: no T_REC/HARPNUM columns ({list(df.columns)[:8]}...)")
    df["t"] = parse_trec(df["T_REC"])
    if df["t"].isna().all():
        raise ValueError(
            f"{where}: no T_REC value could be read as a time, e.g. {df['T_REC'].iloc[0]!r}"
        )
    df = df.dropna(subset=["t"]).drop_duplicates(subset=["t", "HARPNUM"])
    for c in df.columns:
        if c not in ("T_REC", "t", "DATE"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("t", ignore_index=True)


def load_cache(cache_dir, series: str = SERIES) -> pd.DataFrame:
    """Every cached month, with ``t`` (UTC) and numeric keywords. Empty frame if nothing is cached."""
    month_file = re.compile(
        rf"{re.escape(series)}_\d{{4}}_\d{{2}}\.csv"
    )  # not the "_nrt_" files of a longer name
    files = sorted(
        f for f in Path(cache_dir).glob(f"{series}_*.csv") if month_file.fullmatch(f.name)
    )
    if not files:
        return pd.DataFrame()
    return clean(pd.concat([pd.read_csv(f) for f in files], ignore_index=True), str(cache_dir))


def _agg(s: pd.Series, how: str) -> float:
    s = s.dropna()
    if not len(s):
        return np.nan
    return float(s.sum() if how == "sum" else s.max())


def disk_summary(df: pd.DataFrame, max_lon: float = MAX_LON) -> pd.DataFrame:
    """One row per record time (index ``t``): the ``COLUMNS`` above. Times are hourly if the cache is."""
    if df.empty:
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="t"))
    lon = df["LON_FWT"] if "LON_FWT" in df else pd.Series(0.0, index=df.index)
    central = df[lon.abs() <= max_lon]
    rows = {}
    for t, g in central.groupby("t"):
        r = {"m_n": float(len(g))}
        for name, (col, how) in AGG.items():
            r[name] = _agg(g[col], how) if col in g else np.nan
        rows[t] = r
    out = pd.DataFrame.from_dict(rows, orient="index", columns=["m_n", *AGG])
    n_all = df.groupby("t").size().astype(float)
    out = out.reindex(
        n_all.index
    )  # a time with only limb patches: no central regions, parameters NaN
    out["m_n"] = out["m_n"].fillna(0.0)
    out.insert(1, "m_n_all", n_all)
    out.index.name = "t"
    prev = out.reindex(out.index - pd.Timedelta(hours=24))
    for c in CHANGE:
        out[f"{c}_d24"] = out[c].to_numpy() - prev[c].to_numpy()
    return out[COLUMNS].sort_index()


def attach(
    summary: pd.DataFrame,
    times: pd.DatetimeIndex,
    latency_min: float = 180.0,
    max_age_h: float = 6.0,
) -> pd.DataFrame:
    """The summary row each forecast time could have known, aligned to ``times`` (a UTC DatetimeIndex)."""
    times = pd.DatetimeIndex(times)
    out = pd.DataFrame(np.nan, index=times, columns=COLUMNS)
    if summary.empty or len(times) == 0:
        return out
    # the available record is the latest one stamped at or before (t - latency)
    q = pd.DataFrame({"q": times - pd.Timedelta(minutes=latency_min), "pos": np.arange(len(times))})
    q = q.sort_values("q")
    s = summary.reset_index().rename(columns={"t": "rec"}).sort_values("rec")
    m = pd.merge_asof(
        q, s, left_on="q", right_on="rec", direction="backward",
        tolerance=pd.Timedelta(hours=max_age_h),
    )  # fmt: skip
    m = m.sort_values("pos")
    return pd.DataFrame(m[COLUMNS].to_numpy(float), index=times, columns=COLUMNS)


def _hourly(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    s.index = s.index.round("h")
    return s[~s.index.duplicated()]


def compare_summaries(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """How much do two ``disk_summary`` tables (the definitive and the near-real-time series, say) differ at the hours
    both have? One row per feature: how many hours, the rank correlation (what a tree model sees), the median and
    90th-percentile relative difference ``(b - a) / |a|``, its signed median (a systematic bias) and the number of hours
    where only one of them has a value. Matching is by hour, not by region: the two series number their regions
    differently, and the model only ever uses the disk totals."""
    a, b = _hourly(a), _hourly(b)
    common = a.index.intersection(b.index)
    rows = []
    for c in COLUMNS:
        x, y = a.loc[common, c], b.loc[common, c]
        ok = x.notna() & y.notna()
        varies = (
            ok.sum() > 2 and x[ok].nunique() > 1 and y[ok].nunique() > 1
        )  # rank correlation needs spread
        rel = ((y[ok] - x[ok]) / x[ok].abs().where(x[ok].abs() > 1e-9)).dropna()
        rows.append({
            "feature": c, "hours": int(ok.sum()),
            "spearman": float(x[ok].corr(y[ok], method="spearman")) if varies else np.nan,
            "bias": float(rel.median()) if len(rel) else np.nan,
            "abs_median": float(rel.abs().median()) if len(rel) else np.nan,
            "abs_p90": float(rel.abs().quantile(0.9)) if len(rel) else np.nan,
            "one_sided": int((x.notna() ^ y.notna()).sum()),
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("feature"), len(common)
