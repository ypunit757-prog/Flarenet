"""Why does the 6-hour forecast stop where it does?  Five checks on the models that are already trained.

Nothing here trains or changes the network, and nothing is written outside ``out``.  The checks and the rules
for reading them are fixed here, before any number is seen:

1. **Gap.**  AUC of the network and of the tree model on training windows (in sample), on validation and on the
   windows no choice was made on.  A big drop from training to unseen data is the usual sign of overfitting.  A tree
   model is nearly perfect in sample whatever it does, so for trees the next two checks decide.
2. **Learning curve (tree model).**  Refit on random 72-hour blocks of 25 / 50 / 75 / 100 % of the training windows
   and score the same unseen windows.  Still rising at 100 %: more data of this kind would help.  Flat: it would not.
3. **Capacity (tree model).**  Refit with simpler and with more flexible trees.  If a simpler model scores better
   on unseen windows, the default overfits; if it does not, flexibility is not the problem.
4. **Persistence.**  AUC of "the highest X-ray level of the last 6 hours" alone.  What the models add over it is
   their real skill.
5. **Quiet Sun.**  AUC inside bands of the last 6 hours' peak level (below C1, C level, M or above) and the share of
   flare windows in each band.  A flare that follows a Sun that showed nothing above C1 can only be foreseen from
   something other than the X-ray record.

The network's own capacity (width, dropout) and its learning curve need retraining and are left to
``scripts/challenger_6h.py``; the tree model, which sees the same information, is the cheap probe here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from flarenet.core.utils import get_logger
from flarenet.daily.model import GBM_CONFIGS, DailyParams
from flarenet.gbm6h.features import set_features
from flarenet.gbm6h.model import HourlyGBM
from flarenet.gbm6h.pipeline import drop_features
from flarenet.pipelines.evaluation.baselines import flux_features
from flarenet.pipelines.evaluation.metrics import safe_auc
from flarenet.pipelines.evaluation.pipeline import align_channels
from flarenet.pipelines.evaluation.scoring import infer

log = get_logger(__name__)

# bands of log10(peak soft X-ray flux of the last 6 h): below C1, C level, M or above (an M/X flare in progress)
STRATA = (
    ("below C1", -np.inf, -6.0),
    ("C level", -6.0, -5.0),
    ("M or above", -5.0, np.inf),
)
RISE = 0.005  # an AUC change smaller than this is not read as a change
TRAIN_NAME = "training windows (in sample)"


@dataclass
class Held:
    """Windows of one dataset with everything the checks need, computed once."""

    name: str
    y: np.ndarray
    tab: pd.DataFrame
    p_cnn: np.ndarray
    m6: np.ndarray  # log10 of the highest soft X-ray flux in the 6 h before the forecast


def _brier(y, p) -> float:
    ok = np.isfinite(p)
    return float(np.mean((np.asarray(p)[ok] - np.asarray(y)[ok]) ** 2)) if ok.any() else np.nan


def _auc(y, score) -> float:
    ok = np.isfinite(score)
    y = np.asarray(y)[ok]
    return safe_auc(y, np.asarray(score)[ok]) if len(np.unique(y)) > 1 else np.nan


def _held(name, tab, sub, bundles, lm, device) -> Held:
    y = np.asarray(sub.y_fc).astype(int)
    probs = infer(
        lm.model,
        align_channels(sub, lm.channels).X,
        lm.mu,
        lm.sg,
        device,
        calibration=lm.calibration,
    )[2]
    return Held(name, y, tab, np.asarray(probs, dtype=float), flux_features(sub, bundles)[1])


def _block_sample(index: pd.DatetimeIndex, frac: float, block_hours: float, rng) -> np.ndarray:
    """Row positions of a random ``frac`` of the ``block_hours``-long blocks of the index (whole blocks only)."""
    if frac >= 1.0:
        return np.arange(len(index))
    span = np.asarray((index - index.min()) / pd.Timedelta(hours=block_hours))
    block = np.floor(span).astype(int)
    ids = np.unique(block)
    keep = rng.random(len(ids)) < frac
    if not keep.any():
        keep[rng.integers(len(ids))] = True
    return np.flatnonzero(np.isin(block, ids[keep]))


def _fit(tab, y, idx, seed, configs, min_positives) -> HourlyGBM | None:
    """A tree model fitted on rows ``idx``; None when those rows hold too few flares (or the fit fails)."""
    yy = y[idx]
    if yy.sum() < min_positives or (len(yy) - yy.sum()) < min_positives:
        return None
    try:
        params = DailyParams(seed=seed, gbm_configs=configs)
        return HourlyGBM(params).fit(tab.iloc[idx], yy)
    except Exception as exc:  # a diagnostic must not die on one small refit
        log.warning("tree refit skipped (%s: %s)", type(exc).__name__, str(exc)[:120])
        return None


def _variants() -> dict[str, list]:
    base = [tuple(c) for c in GBM_CONFIGS]
    return {
        "simpler": [(min(d, 2), lr, max(20, it // 2), leaf * 4, l2 * 5) for d, lr, it, leaf, l2 in base],
        "default": base,
        "more flexible": [
            (d + 2, lr, it * 2, max(5, leaf // 3), l2 / 2) for d, lr, it, leaf, l2 in base
        ],
    }  # fmt: skip


def _aucs(gbm: HourlyGBM | None, held: list[Held]) -> dict[str, float]:
    if gbm is None:
        return {h.name: np.nan for h in held}
    return {h.name: _auc(h.y, gbm.predict_proba(h.tab)) for h in held}


def gap_table(gbm: HourlyGBM, sets: list[Held]) -> list[dict]:
    rows = []
    for h in sets:
        p_gbm = gbm.predict_proba(h.tab)
        rows.append({
            "dataset": h.name, "windows": int(len(h.y)), "positives": int(h.y.sum()),
            "base_rate": float(h.y.mean()),
            "auc_cnn": _auc(h.y, h.p_cnn), "auc_gbm": _auc(h.y, p_gbm), "auc_persistence": _auc(h.y, h.m6),
            "brier_cnn": _brier(h.y, h.p_cnn), "brier_gbm": _brier(h.y, p_gbm),
        })  # fmt: skip
    return rows


def quiet_sun_table(gbm: HourlyGBM, sets: list[Held]) -> list[dict]:
    rows = []
    for h in sets:
        p_gbm = gbm.predict_proba(h.tab)
        total = max(int(h.y.sum()), 1)
        for label, lo, hi in STRATA:
            m = np.isfinite(h.m6) & (h.m6 >= lo) & (h.m6 < hi)
            if not m.any():
                continue
            rows.append({
                "dataset": h.name, "band": label, "windows": int(m.sum()), "positives": int(h.y[m].sum()),
                "share_of_flare_windows": float(h.y[m].sum() / total),
                "auc_cnn": _auc(h.y[m], h.p_cnn[m]), "auc_gbm": _auc(h.y[m], p_gbm[m]),
                "auc_persistence": _auc(h.y[m], h.m6[m]),
            })  # fmt: skip
    return rows


def learning_curve(
    tab, y, held, fractions, n_seeds, block_hours, full: HourlyGBM, min_positives
) -> dict:
    """{fraction: {dataset: {mean, sd, n}}}: tree-model AUC on the unseen sets against the share of training used."""
    out: dict = {}
    for f in fractions:
        per: dict[str, list[float]] = {h.name: [] for h in held}
        if f >= 1.0:
            runs = [full]
        else:
            runs = []
            for s in range(n_seeds):
                rng = np.random.default_rng(1000 + s)
                idx = _block_sample(tab.index, f, block_hours, rng)
                runs.append(_fit(tab, y, idx, s, [tuple(c) for c in GBM_CONFIGS], min_positives))
        for g in runs:
            for k, v in _aucs(g, held).items():
                per[k].append(v)
        out[str(f)] = {
            k: {"mean": float(np.nanmean(v)) if np.isfinite(v).any() else np.nan,
                "sd": float(np.nanstd(v)) if np.isfinite(v).sum() > 1 else 0.0,
                "n": int(np.isfinite(v).sum())}
            for k, v in per.items()
        }  # fmt: skip
    return out


def capacity_sweep(tab, y, held, full: HourlyGBM, min_positives) -> dict:
    out = {}
    all_rows = np.arange(len(y))
    for name, cfgs in _variants().items():
        g = full if name == "default" else _fit(tab, y, all_rows, 0, cfgs, min_positives)
        out[name] = _aucs(g, held)
    return out


def _fmt(v, d=3) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def readings(rep: dict) -> list[str]:
    """One plain sentence per check, from fixed rules; ``primary`` is the dataset no choice was ever made on."""
    prim = rep["primary"]
    out = []
    rows = {r["dataset"]: r for r in rep["gap"]}
    tr, pr, va = rows.get(TRAIN_NAME), rows.get(prim), rows.get("validation")
    if tr and pr:

        def size(d):
            return "large" if d >= 0.10 else "small" if d < 0.05 else "moderate"

        dp = tr["auc_cnn"] - pr["auc_cnn"]
        dv = tr["auc_cnn"] - va["auc_cnn"] if va else np.nan
        out.append(
            f"Gap: the network scores AUC {_fmt(tr['auc_cnn'])} on windows it trained on, {_fmt(va['auc_cnn']) if va else 'n/a'} "
            f"on validation (difference {_fmt(dv)}, {size(dv) if np.isfinite(dv) else 'n/a'}) and {_fmt(pr['auc_cnn'])} on "
            f"{prim} (difference {_fmt(dp)}, {size(dp)}). A drop from training to unseen windows counts as overfitting only "
            f"if a simpler model does better there (the capacity check) and the unseen period is not simply harder or a "
            f"different instrument; tree models are near-perfect in sample either way."
        )  # fmt: skip
    fr = rep["fractions"]
    if len(fr) >= 2:
        a, b = (
            rep["learning_curve"][str(fr[-1])].get(prim),
            rep["learning_curve"][str(fr[-2])].get(prim),
        )
        if a and b and np.isfinite(a["mean"]) and np.isfinite(b["mean"]):
            gain, tol = a["mean"] - b["mean"], max(RISE, 2 * b["sd"])
            what = (
                "still rising: more data of this kind would probably help" if gain >= tol
                else "falling: more data from the same years made it worse" if gain <= -tol
                else "flat within noise: more data from the same years is unlikely to help"
            )  # fmt: skip
            out.append(
                f"Learning curve (tree model, {prim}): AUC {_fmt(b['mean'])} with {fr[-2]:.0%} of the training data, "
                f"{_fmt(a['mean'])} with all of it (change {gain:+.3f}, noise {_fmt(b['sd'])}): {what}."
            )  # fmt: skip
    cap = rep["capacity"]
    if {"simpler", "default", "more flexible"} <= set(cap):
        dp = {k: cap[k][prim] - cap["default"][prim] for k in ("simpler", "more flexible")}
        dv = {k: cap[k]["validation"] - cap["default"]["validation"] for k in dp}
        if min(dp["simpler"], dv["simpler"]) >= RISE:
            s = "a simpler tree model scored better on both: the default is over-flexible, a fixable overfit"
        elif max(dp["simpler"], dv["simpler"]) <= -RISE:
            s = "a simpler tree model scored worse on both: flexibility is not causing an overfit"
        else:
            s = "a simpler tree model made no measurable difference: flexibility is not the problem"
        if min(dp["more flexible"], dv["more flexible"]) >= RISE:
            s += "; a more flexible one scored better on both, so the default may under-fit"
        out.append(
            f"Capacity: simpler {dp['simpler']:+.3f} ({prim}) / {dv['simpler']:+.3f} (validation) against the default, "
            f"more flexible {dp['more flexible']:+.3f} / {dv['more flexible']:+.3f}: {s}."
        )  # fmt: skip
    if pr:
        out.append(
            f"Persistence: the last 6 hours' peak X-ray level alone scores AUC {_fmt(pr['auc_persistence'])} on {prim}; "
            f"the network {_fmt(pr['auc_cnn'])} and the tree model {_fmt(pr['auc_gbm'])}. "
            f"What they add over persistence is {_fmt(pr['auc_cnn'] - pr['auc_persistence'])} and "
            f"{_fmt(pr['auc_gbm'] - pr['auc_persistence'])}."
        )  # fmt: skip
    quiet = next(
        (r for r in rep["quiet_sun"] if r["dataset"] == prim and r["band"] == "below C1"), None
    )
    if quiet:
        got = np.isfinite(quiet["auc_cnn"]) or np.isfinite(quiet["auc_gbm"])
        skill = (
            f"There the network scores AUC {_fmt(quiet['auc_cnn'])} and the tree model {_fmt(quiet['auc_gbm'])} "
            f"(0.5 is chance)."
            if got
            else "Too few flare windows there to score."
        )
        out.append(
            f"Quiet Sun ({prim}): {quiet['share_of_flare_windows']:.0%} of the windows followed by an M/X flare came after "
            f"6 hours with nothing above C1. {skill}"
        )  # fmt: skip
    return out


def render(rep: dict) -> str:
    L = ["# Why the 6-hour forecast stops where it does", ""]
    L += [f"checkpoint run `{rep['run']}`, {rep['train_windows']} training windows "
          f"({rep['train_positives']} flare-positive; neighbouring windows share flares, so the number of independent "
          f"flare episodes is far smaller), features left out: {', '.join(rep['features_dropped']) or 'none'}.", ""]  # fmt: skip
    L += ["## Reading (rules fixed before the numbers were seen)", ""]
    L += [f"- {s}" for s in rep["readings"]] + [""]
    L += ["## 1 and 4. Gap and persistence: AUC (Brier)", "",
          "| dataset | windows | flare share | network | tree model | persistence |", "|---|---|---|---|---|---|"]  # fmt: skip
    for r in rep["gap"]:
        L.append(f"| {r['dataset']} | {r['windows']} | {r['base_rate']:.1%} | {_fmt(r['auc_cnn'])} ({_fmt(r['brier_cnn'], 4)}) "
                 f"| {_fmt(r['auc_gbm'])} ({_fmt(r['brier_gbm'], 4)}) | {_fmt(r['auc_persistence'])} |")  # fmt: skip
    L += [
        "",
        "## 2. Learning curve of the tree model: AUC on unseen data (mean over seeds, sd)",
        "",
    ]
    names = list(next(iter(rep["learning_curve"].values())))
    L += ["| share of training data | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for f, per in rep["learning_curve"].items():
        L.append(f"| {float(f):.0%} | " + " | ".join(f"{_fmt(per[n]['mean'])} ({_fmt(per[n]['sd'])})" for n in names) + " |")  # fmt: skip
    L += ["", "## 3. Capacity of the tree model: AUC on unseen data", ""]
    cols = list(next(iter(rep["capacity"].values())))
    L += ["| trees | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, per in rep["capacity"].items():
        L.append(f"| {k} | " + " | ".join(_fmt(per[c]) for c in cols) + " |")
    L += ["", "## 5. Quiet Sun: AUC inside bands of the last 6 hours' peak X-ray level", "",
          "| dataset | band | windows | flare windows | share of all flare windows | network | tree model | persistence |",
          "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rep["quiet_sun"]:
        L.append(f"| {r['dataset']} | {r['band']} | {r['windows']} | {r['positives']} | {r['share_of_flare_windows']:.0%} "
                 f"| {_fmt(r['auc_cnn'])} | {_fmt(r['auc_gbm'])} | {_fmt(r['auc_persistence'])} |")  # fmt: skip
    L += ["", "Neither network nor tree model was retrained or changed; datasets other than the training windows are "
          "ones the models never fitted. The network's own capacity and learning curve need retraining: "
          "`scripts/challenger_6h.py`.", ""]  # fmt: skip
    return "\n".join(L)


def diagnose(
    cfg, splits: dict, bundles: dict, lm, device, out: Path, *, train_stride: int = 60,
    fractions=(0.25, 0.5, 0.75, 1.0), n_seeds: int = 3, block_hours: float = 72.0,
    max_train_eval: int = 20000, drop: tuple[str, ...] = (), min_positives: int = 20,
) -> dict:  # fmt: skip
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    horizon = cfg.data.horizon_min
    ws = splits["train"]
    tab, rows = set_features(ws, bundles, horizon, train_stride)
    tr_sub = ws.subset(rows)
    y_tr = np.asarray(tr_sub.y_fc).astype(int)
    tab, dropped = drop_features(tab, drop)
    log.info("training table: %d windows, %d flare-positive", len(y_tr), int(y_tr.sum()))
    full = HourlyGBM().fit(tab, y_tr)

    pick = np.linspace(0, len(y_tr) - 1, min(len(y_tr), max_train_eval)).astype(int)
    train_held = _held(TRAIN_NAME, tab.iloc[pick], tr_sub.subset(pick), bundles, lm, device)

    def held_from(name, w) -> Held:
        t, r = set_features(w, bundles, horizon, 0)
        return _held(name, t, w.subset(r), bundles, lm, device)

    unseen = [held_from("validation", splits["val"])]
    unseen += [
        held_from(f"{k} (later part of a training source)", w)
        for k, w in splits.get("test", {}).items()
    ]
    unseen += [held_from(k, w) for k, w in splits.get("eval", {}).items()]
    primary = unseen[-1].name  # an eval source (GOES-18) when there is one, else the last test part

    rep: dict = {
        "run": cfg.run_name, "train_windows": int(len(y_tr)), "train_positives": int(y_tr.sum()),
        "features_dropped": dropped, "primary": primary, "fractions": list(fractions),
        "gap": gap_table(full, [train_held, *unseen]),
        "learning_curve": learning_curve(tab, y_tr, unseen, fractions, n_seeds, block_hours, full, min_positives),
        "capacity": capacity_sweep(tab, y_tr, unseen, full, min_positives),
        "quiet_sun": quiet_sun_table(full, unseen),
    }  # fmt: skip
    rep["readings"] = readings(rep)
    (out / "diagnose_6h.json").write_text(json.dumps(rep, indent=2, default=float))
    (out / "diagnose_6h.md").write_text(render(rep))
    return rep
