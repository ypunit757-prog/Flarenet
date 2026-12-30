"""A region-level 6-hour forecast: one probability per active region, combined into one probability for the disk.

The full-disk models of this project see the whole Sun as one X-ray curve. The systems that do best in the literature
(Deep Flare Net, SolarFlareNet, MAG4) work one active region at a time: the region's own magnetic measurements are the
input, and "this region produces an M/X flare in the next 6 hours" is the label. This module builds that table and the
pieces around it. The orchestration (live stack, validation blend, output folder) is in
``flarenet.sharp.region_model``.

One row is one region at one record time ``s``. What a forecast issued at ``t_issue = s + lead`` may know:

* the region's SHARP record at ``s`` (``lead`` = 180 min: the near-real-time series is not available sooner) and the same
  region 24 hours earlier, for the change;
* flares already reported for the region: peak at or before ``t_issue - FLARE_LAG_MIN`` (an event is listed a few
  minutes after its peak);
* nothing else. The label looks forward only: an M/X flare of this region (NOAA number matched modulo 10000, as in
  ``flares.link_to_regions``) with its peak in ``(t_issue, t_issue + horizon]``.

A flare without a region number (about 11 % of M/X flares) or one that cannot be tied to a SHARP region labels no row.
That understates the region-level base rate; it is a constant bias that the validation blend absorbs, and the disk
total is only ever used together with the full-disk forecast.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from flarenet.gbm6h.stack import EPS, _logit

LEAD_MIN = 180.0
HORIZON_H = 6.0
FLARE_LAG_MIN = 15.0
MAX_AGE_H = 6.0  # a window may use a disk probability this old at most; older gaps fall back to the full-disk forecast
PARAMS = (
    "USFLUX", "TOTPOT", "TOTUSJH", "TOTUSJZ", "SAVNCPP", "SHRGT45", "MEANSHR", "MEANGAM", "MEANGBT",
    "MEANGBZ", "MEANGBH", "MEANJZD", "MEANALP", "MEANJZH", "ABSNJZH", "MEANPOT", "R_VALUE", "AREA_ACR",
)  # fmt: skip
CHANGE = (
    "USFLUX",
    "TOTPOT",
    "TOTUSJH",
    "R_VALUE",
    "AREA_ACR",
)  # their change over the last 24 hours is a feature
HISTORY = ("r_c_24h", "r_mx_24h", "r_mx_72h", "r_last_flare_h")
FEATURES = [
    *[f"r_{p.lower()}" for p in PARAMS],
    *[f"r_{p.lower()}_d24" for p in CHANGE],
    "r_abs_lon", "r_abs_lat", "r_age_h",
    *HISTORY,
]  # fmt: skip
LAST_FLARE_CAP_H = 168.0


def _ns(t) -> np.ndarray:
    """UTC times as int64 nanoseconds (comparable and searchable)."""
    return pd.DatetimeIndex(t).tz_convert("UTC").as_unit("ns").asi8


def _count(sorted_ns: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """How many of ``sorted_ns`` fall in (lo, hi], for each pair."""
    return np.searchsorted(sorted_ns, hi, side="right") - np.searchsorted(
        sorted_ns, lo, side="right"
    )


def _flare_columns(
    rows: pd.DataFrame, flares: pd.DataFrame, horizon_h: float, lag_min: float
) -> pd.DataFrame:
    """History features and the label of every row, looked up in the flares of the row's own region."""
    n = len(rows)
    hist = {c: np.zeros(n) for c in HISTORY}
    hist["r_last_flare_h"] = np.full(n, np.nan)
    label = np.zeros(n, dtype=int)
    if flares.empty or "ar" not in flares:
        return pd.DataFrame({**hist, "y": label}, index=rows.index)
    f = flares[flares["ar"].notna() & flares["cls"].isin(["C", "M", "X"])].copy()
    f["ar4"] = (f["ar"].astype("int64") % 10000).astype(int)
    hour, lag = int(pd.Timedelta(hours=1).value), pd.Timedelta(minutes=lag_min)
    ahead = int(pd.Timedelta(hours=horizon_h).value)
    has_ar = rows["ar4"].notna().to_numpy()
    base = np.flatnonzero(has_ar)
    sub = rows.loc[has_ar, ["ar4", "t_issue"]]
    for ar4, loc in sub.groupby("ar4").indices.items():
        g = f[f["ar4"] == int(ar4)]
        if g.empty:
            continue
        idx = base[loc]
        t = rows["t_issue"].iloc[idx]
        t_ns, known_to = _ns(t), _ns(t - lag)
        tc = np.sort(_ns(g.loc[g["cls"] == "C", "t_peak"]))
        tm = np.sort(_ns(g.loc[g["cls"].isin(["M", "X"]), "t_peak"]))
        tall = np.sort(np.concatenate([tc, tm]))
        hist["r_c_24h"][idx] = _count(tc, known_to - 24 * hour, known_to)
        hist["r_mx_24h"][idx] = _count(tm, known_to - 24 * hour, known_to)
        hist["r_mx_72h"][idx] = _count(tm, known_to - 72 * hour, known_to)
        if len(tall):
            last = np.searchsorted(tall, known_to, side="right") - 1
            ok = last >= 0
            ago = np.full(len(idx), np.nan)
            ago[ok] = (known_to[ok] - tall[last[ok]]) / float(hour)
            ago[ago > LAST_FLARE_CAP_H] = np.nan
            hist["r_last_flare_h"][idx] = ago
        label[idx] = (_count(tm, t_ns, t_ns + ahead) > 0).astype(int)
    return pd.DataFrame({**hist, "y": label}, index=rows.index)


def region_rows(
    sharp: pd.DataFrame,
    flares: pd.DataFrame,
    lead_min: float = LEAD_MIN,
    horizon_h: float = HORIZON_H,
    lag_min: float = FLARE_LAG_MIN,
) -> pd.DataFrame:
    """One row per (region record, hour): ``t_rec``, ``t_issue``, ``HARPNUM``, ``ar4``, the ``FEATURES`` and the label ``y``.

    ``sharp`` is the cleaned cache (``flarenet.sharp.features.load_cache``), ``flares`` the output of
    ``flarenet.sharp.flares.load_flare_report``. Rows are sorted by ``t_issue``."""
    if sharp.empty:
        return pd.DataFrame(columns=["t_rec", "t_issue", "HARPNUM", "ar4", *FEATURES, "y"])
    s = sharp.copy()
    s["hour"] = s["t"].dt.round("h")
    s = s.drop_duplicates(["hour", "HARPNUM"]).sort_values(["HARPNUM", "hour"], ignore_index=True)
    out = pd.DataFrame({
        "t_rec": s["hour"], "t_issue": s["hour"] + pd.Timedelta(minutes=lead_min),
        "HARPNUM": s["HARPNUM"].astype(int),
    })  # fmt: skip
    ar = s["NOAA_AR"] if "NOAA_AR" in s else pd.Series(np.nan, index=s.index)
    out["ar4"] = (ar.where(ar > 0) % 10000).to_numpy(float)
    for p in PARAMS:
        out[f"r_{p.lower()}"] = pd.to_numeric(s[p], errors="coerce") if p in s else np.nan
    key = pd.MultiIndex.from_arrays([s["HARPNUM"], s["hour"]])
    before = pd.MultiIndex.from_arrays([s["HARPNUM"], s["hour"] - pd.Timedelta(hours=24)])
    for p in CHANGE:
        col = f"r_{p.lower()}"
        lookup = pd.Series(out[col].to_numpy(), index=key)
        out[f"{col}_d24"] = out[col].to_numpy() - lookup.reindex(before).to_numpy()
    out["r_abs_lon"] = s["LON_FWT"].abs().to_numpy() if "LON_FWT" in s else np.nan
    out["r_abs_lat"] = s["LAT_FWT"].abs().to_numpy() if "LAT_FWT" in s else np.nan
    first = s.groupby("HARPNUM")["hour"].transform("min")
    out["r_age_h"] = ((s["hour"] - first).dt.total_seconds() / 3600.0).to_numpy()
    out = out.sort_values(["t_issue", "HARPNUM"], ignore_index=True)
    fl = _flare_columns(out, flares, horizon_h, lag_min)
    return pd.concat([out, fl], axis=1)


@dataclass
class RegionModel:
    cols: list[str]
    clf: object

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(rows.reindex(columns=self.cols).to_numpy(float))[:, 1]


def fit_region_model(rows: pd.DataFrame, mask: np.ndarray, seed: int = 0) -> RegionModel:
    """A small, strongly regularised tree ensemble on the rows picked by ``mask``. Settings are fixed in advance (no search
    on any forecast data): 3 levels, 200 rounds at rate 0.05, at least 200 rows per leaf. A feature that is empty or
    constant in the training rows (a keyword the cache lacks, say) carries nothing and is left out."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    train = rows.loc[mask]
    cols = [c for c in FEATURES if train[c].nunique(dropna=True) >= 2]
    clf = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=200, l2_regularization=1.0,
        random_state=seed,
    )  # fmt: skip
    clf.fit(train[cols].to_numpy(float), train["y"].to_numpy(int))
    return RegionModel(cols, clf)


def predict_region(model: RegionModel, rows: pd.DataFrame) -> np.ndarray:
    return model.predict(rows)


def disk_probability(rows: pd.DataFrame, p: np.ndarray) -> pd.Series:
    """The chance that at least one region flares, if regions flare independently: ``1 - prod(1 - p_r)``, one value per
    ``t_issue``. Independence is an approximation (regions share a Sun); the validation blend corrects the scale."""
    d = pd.DataFrame(
        {"t_issue": rows["t_issue"].to_numpy(), "l": np.log1p(-np.clip(p, 0.0, 1 - EPS))}
    )
    s = d.groupby("t_issue")["l"].sum()
    out = 1.0 - np.exp(s)
    out.name = "p_disk"
    return out


def attach_disk(
    p_disk: pd.Series, times: pd.DatetimeIndex, max_age_h: float = MAX_AGE_H
) -> np.ndarray:
    """The disk probability each forecast time could have known: the newest ``t_issue`` at or before it, at most
    ``max_age_h`` old. NaN where there is none (a data gap): the caller keeps the full-disk forecast there."""
    times = pd.DatetimeIndex(times)
    if p_disk.empty or len(times) == 0:
        return np.full(len(times), np.nan)
    q = pd.DataFrame({"q": times.as_unit("ns"), "pos": np.arange(len(times))}).sort_values("q")
    s = p_disk.rename("p").reset_index().rename(columns={"t_issue": "rec"}).sort_values("rec")
    s["rec"] = pd.DatetimeIndex(s["rec"]).as_unit("ns")
    m = pd.merge_asof(
        q, s, left_on="q", right_on="rec", direction="backward", tolerance=pd.Timedelta(hours=max_age_h)
    )  # fmt: skip
    return m.sort_values("pos")["p"].to_numpy(float)


@dataclass
class Blend:
    """Logistic regression on the logits of the full-disk forecast and the region-level disk probability."""

    a_live: float
    a_region: float
    b: float

    def predict(self, p_live, p_disk) -> np.ndarray:
        z_live, z_disk = _inputs(p_live, p_disk)
        return 1.0 / (1.0 + np.exp(-(self.a_live * z_live + self.a_region * z_disk + self.b)))

    def share_region(self) -> float:
        return float(self.a_region / (self.a_live + self.a_region))

    def to_dict(self) -> dict:
        return asdict(self)


def _inputs(p_live, p_disk) -> tuple[np.ndarray, np.ndarray]:
    """Logits of the two probabilities, the disk one clipped so that an empty disk does not outweigh everything."""
    return _logit(p_live), np.clip(_logit(p_disk), -9.2, 9.2)


def fit_blend(y, p_live, p_disk, min_positives: int = 20) -> Blend | None:
    """Fit on validation windows only. None when either weight is not positive (the region model then works against the
    full-disk forecast or adds nothing) or the windows are too few: keep the live forecast."""
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y).astype(int)
    pl, pd_ = np.asarray(p_live, dtype=float), np.asarray(p_disk, dtype=float)
    ok = np.isfinite(pl) & np.isfinite(pd_)
    y, pl, pd_ = y[ok], pl[ok], pd_[ok]
    if y.sum() < min_positives or (1 - y).sum() < min_positives:
        return None
    zl, zd = _inputs(pl, pd_)
    m = LogisticRegression(C=1e4, max_iter=2000).fit(np.column_stack([zl, zd]), y)
    a, g, b = float(m.coef_[0, 0]), float(m.coef_[0, 1]), float(m.intercept_[0])
    if not all(np.isfinite([a, g, b])) or a <= 0 or g <= 0:
        return None
    return Blend(a, g, b)
