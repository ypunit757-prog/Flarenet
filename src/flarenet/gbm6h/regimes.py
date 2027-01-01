"""How the 6-hour stack behaves after large flares, after small ones and on a quiet Sun.

An independent verification of NOAA's own flare forecast (Camporeale and Berger, 2025) reports that it is poorly
calibrated, gives excessive false alarms, identifies true all-clear days badly and is poor at the first flare after an
extended quiet period. This module asks the same kind of question of the stack that is running: are its probabilities
believable in each situation, does it still rank flare windows above the rest, and how often is an all-clear followed
by a flare. It trains nothing and changes nothing: it reads the saved final probabilities of a ``gbm_6h.py`` run and the
NOAA flare report.

Each forecast time is put into exactly one situation, from flares whose peak was known at least ``LAG_MIN`` minutes
before the forecast (the same rule the region model uses, so no peak from the window being predicted leaks in):

1. an M/X flare peaked in the last 6 hours,
2. an M/X flare peaked 6 to 24 hours ago (the "all-clear" question: has the Sun settled?),
3. a C flare in the last 24 hours and no M/X,
4. no C-class or larger flare in the last 24 hours (the "storm after the calm" case).

Rules for reading the numbers, fixed before any result was seen:

* Intervals are 95 % intervals from resampling whole 72-hour blocks of forecast times (neighbouring times overlap and
  flares cluster), over all situations together, so the situations stay comparable.
* A situation with fewer than ``MIN_FLARE`` flare windows or fewer than ``MIN_FLARE`` non-flare windows gets numbers but
  no reading: the interval would say nothing.
* Calibration: observed flare rate divided by mean forecast probability. An interval entirely below 1 means the stack
  over-forecasts there, entirely above 1 that it under-forecasts, otherwise the probabilities are consistent with what
  happened.
* Ranking: the AUC inside the situation. An interval whose lower end is above 0.5 means the stack separates flare windows
  from other windows there; otherwise no ranking skill is established there.
* An "all-clear" is a forecast below the alert threshold fixed on validation. The miss rate after an all-clear is the
  share of those windows that were followed by an M/X flare within 6 hours. It is reported next to the flare rate of the
  whole situation, so an all-clear that is no safer than not forecasting shows up as such.

The numbers describe this stack on these windows and say nothing about NOAA's forecast: NOAA's published all-clear and
false-alarm figures are for whole days, these are for 6-hour windows, so no row here is a head-to-head result.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from flarenet.pipelines.evaluation.metrics import safe_auc

NAN = float("nan")
LAG_MIN = 15.0
MIN_FLARE = 30
NS_PER_H = 3.6e12
REGIMES = (
    ("recent_major", "an M/X flare peaked in the last 6 h"),
    ("major_1d", "an M/X flare peaked 6 to 24 h ago"),
    ("c_only", "a C flare in the last 24 h, no M/X"),
    ("quiet", "no C or larger flare in the last 24 h"),
)
KEYS = ("rate", "mean_p", "ratio", "brier", "auc", "pod", "far", "miss")


def _ns(t) -> np.ndarray:
    """UTC times as int64 nanoseconds (a naive time is taken to be UTC)."""
    idx = pd.DatetimeIndex(t)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return idx.as_unit("ns").asi8


def _age_h(peaks_ns: np.ndarray, known_ns: np.ndarray) -> np.ndarray:
    """Hours since the latest peak at or before each time (inf when there is none)."""
    pos = np.searchsorted(peaks_ns, known_ns, side="right") - 1
    age = np.full(len(known_ns), np.inf)
    ok = pos >= 0
    age[ok] = (known_ns[ok] - peaks_ns[pos[ok]]) / NS_PER_H
    return age


def assign_regimes(t_issue, flares: pd.DataFrame, lag_min: float = LAG_MIN) -> np.ndarray:
    """The situation (index into ``REGIMES``) of each forecast time, from flares known ``lag_min`` minutes earlier.

    ``flares`` needs ``t_peak`` (UTC) and ``cls`` (A/B/C/M/X), as ``flarenet.sharp.flares.load_flare_report`` gives."""
    cls = flares["cls"].astype(str)
    mx = np.sort(_ns(flares.loc[cls.isin(["M", "X"]), "t_peak"]))
    cp = np.sort(_ns(flares.loc[cls.isin(["C", "M", "X"]), "t_peak"]))
    known = _ns(t_issue) - int(round(lag_min * 60e9))
    a_mx, a_c = _age_h(mx, known), _age_h(cp, known)
    reg = np.full(
        len(known), 3, dtype=int
    )  # lowest priority first, so the strongest situation wins
    reg[a_c <= 24.0] = 2
    reg[a_mx <= 24.0] = 1
    reg[a_mx <= 6.0] = 0
    return reg


def stats(y, p, thr: float) -> dict:
    """Counts and scores of one set of windows. Undefined numbers are NaN, never 0."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    n, pos = len(y), int(y.sum())
    out = {"n": n, "flare_windows": pos} | dict.fromkeys(KEYS, NAN)
    out |= {"alert_rate": NAN, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    if n == 0:
        return out
    out["rate"], out["mean_p"] = pos / n, float(p.mean())
    out["ratio"] = out["rate"] / out["mean_p"] if out["mean_p"] > 0 else NAN
    out["brier"] = float(np.mean((p - y) ** 2))
    if 0 < pos < n:
        out["auc"] = safe_auc(y, p)
    a = p >= thr
    tp, fp = int(np.sum(a & (y == 1))), int(np.sum(a & (y == 0)))
    fn, tn = int(np.sum(~a & (y == 1))), int(np.sum(~a & (y == 0)))
    out |= {"alert_rate": float(a.mean()), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    out["pod"] = tp / (tp + fn) if tp + fn else NAN
    out["far"] = fp / (tp + fp) if tp + fp else NAN
    out["miss"] = fn / (fn + tn) if fn + tn else NAN  # share of all-clears followed by an M/X flare
    return out


def audit(
    y, p, t_end_min, regime, thr: float, n_boot: int = 1000, block_hours: float = 72.0,
    seed: int = 0, alpha: float = 0.05,
) -> dict:  # fmt: skip
    """Scores of every situation and of all windows, each with an interval from a block bootstrap.

    ``t_end_min`` is the window end in minutes (any origin); ``regime`` the index from :func:`assign_regimes`."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    t, regime = np.asarray(t_end_min, dtype=float), np.asarray(regime)
    if not (len(y) == len(p) == len(t) == len(regime)):
        raise ValueError("y, p, t_end_min and regime must have the same length")
    names = [r[0] for r in REGIMES] + ["all"]
    masks = {r[0]: regime == i for i, r in enumerate(REGIMES)} | {"all": np.ones(len(y), bool)}
    out = {k: stats(y[m], p[m], thr) | {"ci": {}} for k, m in masks.items()}
    total = max(1, out["all"]["flare_windows"])
    for k in out:
        out[k]["share_of_flares"] = out[k]["flare_windows"] / total
    if n_boot <= 0 or len(y) < 2:
        return out
    blocks = np.floor((t - t.min()) / (block_hours * 60.0)).astype(int)
    order = np.argsort(blocks, kind="stable")
    cuts = np.flatnonzero(np.diff(blocks[order])) + 1
    groups = np.split(order, cuts)
    rng = np.random.default_rng(seed)
    draws = {k: {m: [] for m in KEYS} for k in names}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_boot):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            yi, pi, ri = y[idx], p[idx], regime[idx]
            for i, k in enumerate(names):
                sel = np.ones(len(idx), bool) if k == "all" else ri == i
                s = stats(yi[sel], pi[sel], thr)
                for m in KEYS:
                    draws[k][m].append(s[m])
    for k in names:
        for m in KEYS:
            v = np.asarray(draws[k][m], dtype=float)
            v = v[np.isfinite(v)]
            if len(v) >= max(10, n_boot // 4):
                out[k]["ci"][m] = [
                    float(np.percentile(v, 100 * alpha / 2)),
                    float(np.percentile(v, 100 * (1 - alpha / 2))),
                ]
    return out


def audit_dataset(
    df: pd.DataFrame, t_issue, flares: pd.DataFrame, thr: float, n_boot: int = 1000,
    block_hours: float = 72.0, seed: int = 0, lag_min: float = LAG_MIN,
) -> dict:  # fmt: skip
    """One dataset: ``df`` has ``t_end`` (minutes), ``y`` and ``p_stack``; ``t_issue`` is the same times in UTC."""
    need = {"t_end", "y", "p_stack"} - set(df.columns)
    if need:
        raise ValueError(f"the predictions lack column(s) {sorted(need)}")
    if len(df) != len(t_issue):
        raise ValueError(f"{len(df)} predictions but {len(t_issue)} issue times")
    ok = np.isfinite(df["p_stack"].to_numpy(dtype=float))
    d = df[ok].reset_index(drop=True)
    ti = pd.DatetimeIndex(t_issue)[ok]
    regime = assign_regimes(ti, flares, lag_min)
    res = audit(d["y"], d["p_stack"], d["t_end"], regime, thr, n_boot, block_hours, seed)
    return {"threshold": thr, "windows": int(len(d)), "situations": res}


def readings(situations: dict) -> list[str]:
    """One sentence per finding, by the rules in the module docstring."""
    out = []
    for key, desc in REGIMES:
        s = situations[key]
        head = (
            f"**{desc}** ({s['n']} windows, {s['flare_windows']} followed by an M/X flare, "
            f"{100 * s['share_of_flares']:.0f} % of all flare windows)"
        )
        if not enough(s):
            out.append(f"{head}: too few windows of one kind for a reading.")
            continue
        ci = s["ci"]
        parts = []
        lo, hi = ci.get("ratio", [NAN, NAN])
        if np.isfinite(lo) and np.isfinite(hi):
            if hi < 1:
                parts.append(
                    f"over-forecasts (flares at {s['ratio']:.2f} times the forecast, interval {lo:.2f} to {hi:.2f})"
                )
            elif lo > 1:
                parts.append(
                    f"under-forecasts (flares at {s['ratio']:.2f} times the forecast, interval {lo:.2f} to {hi:.2f})"
                )
            else:
                parts.append(
                    f"probabilities consistent with what happened (observed over forecast {s['ratio']:.2f}, interval {lo:.2f} to {hi:.2f})"
                )
        lo, hi = ci.get("auc", [NAN, NAN])
        if np.isfinite(lo) and np.isfinite(hi):
            if lo > 0.5:
                parts.append(
                    f"separates flare windows from the rest (AUC {s['auc']:.3f}, interval {lo:.3f} to {hi:.3f})"
                )
            else:
                parts.append(
                    f"no ranking skill established here (AUC {s['auc']:.3f}, interval {lo:.3f} to {hi:.3f})"
                )
        if np.isfinite(s["miss"]):
            lo, hi = ci.get("miss", [NAN, NAN])
            span = f", interval {100 * lo:.1f} to {100 * hi:.1f} %" if np.isfinite(lo) else ""
            parts.append(
                f"an all-clear was followed by an M/X flare in {100 * s['miss']:.1f} % of windows{span}, "
                f"against {100 * s['rate']:.1f} % of all windows here"
            )
        else:
            parts.append(
                "the stack gave no all-clear here (every window at or above the alert threshold)"
            )
        out.append(f"{head}: " + "; ".join(parts) + ".")
    return out


def _f(v, d=3) -> str:
    return "n/a" if v is None or v != v else f"{v:.{d}f}"


def enough(s: dict) -> bool:
    """Whether a situation has the flare and non-flare windows its intervals need (the rule of ``readings``)."""
    return s["flare_windows"] >= MIN_FLARE and s["n"] - s["flare_windows"] >= MIN_FLARE


def _cell(s: dict, key: str, d: int = 3, pct: bool = False) -> str:
    if not enough(s):  # an interval of 0.00 to 0.00 from no events would look like certainty
        return "too few"
    v = s[key]
    lo, hi = s["ci"].get(key, [NAN, NAN])
    k = 100.0 if pct else 1.0
    txt = _f(v * k if v == v else v, 1 if pct else d)
    if np.isfinite(lo) and np.isfinite(hi):
        txt += f" [{_f(lo * k, 1 if pct else d)}, {_f(hi * k, 1 if pct else d)}]"
    return txt


def render(rep: dict) -> str:
    L = ["# The 6-hour stack in four situations", ""]
    L += [
        f"Final stack probabilities of `{rep['run']}`; alert threshold {_f(rep['threshold'], 3)} (fixed on validation, "
        f"not re-tuned). Intervals are 95 %, from resampling 72-hour blocks. Rules for reading: `flarenet/gbm6h/regimes.py`.",
        "",
    ]
    for name, ds in rep["datasets"].items():
        if isinstance(ds, str):
            L += [f"## {name}", "", f"Not audited: {ds}", ""]
            continue
        sit = ds["situations"]
        L += [f"## {name}: {ds['windows']} windows", "",
              "| situation | windows | flare windows (share) | flare rate % | mean forecast % | observed / forecast | AUC |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
        for key, desc in [*REGIMES, ("all", "all windows")]:
            s = sit[key]
            L.append(
                f"| {desc} | {s['n']} | {s['flare_windows']} ({100 * s['share_of_flares']:.0f} %) | "
                f"{_f(100 * s['rate'], 1)} | {_f(100 * s['mean_p'], 1)} | {_cell(s, 'ratio', 2)} | {_cell(s, 'auc')} |"
            )
        L += ["", "At the alert threshold:", "",
              "| situation | windows alerted % | POD | FAR | M/X flare after an all-clear % |",
              "|---|---|---|---|---|"]  # fmt: skip
        for key, desc in [*REGIMES, ("all", "all windows")]:
            s = sit[key]
            L.append(
                f"| {desc} | {_f(100 * s['alert_rate'], 1)} | {_cell(s, 'pod', 2)} | {_cell(s, 'far', 2)} | "
                f"{_cell(s, 'miss', 1, pct=True)} |"
            )
        L += ["", "Readings:", ""] + [f"- {x}" for x in readings(sit)] + [""]
    L += [
        "These are windows of 6 hours, scored against this project's flare labels. NOAA's published all-clear and "
        "false-alarm figures are for whole days against NOAA's own flare list, so no row above is a comparison with NOAA.",
        "",
    ]
    return "\n".join(L)
