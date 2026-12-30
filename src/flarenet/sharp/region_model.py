"""The region-level challenger: fit, blend on validation, write a folder ``scripts/compare_stacks.py`` can judge.

What is read: the live network and the live tree model + stack (the run folder of ``gbm_6h.py --live-compatible``), the
SHARP cache, the NOAA flare report. What is written: only ``out`` (a folder under ``runs/``). ``models/`` is never
touched; the live forecast does not change.

The rules, all fixed before any result was seen:

* the region model is fitted on regions of ``train_start`` up to the start of the validation period (region labels exist
  from 2021: earlier flares mostly lack a region number), the last ``horizon`` hours before validation left out;
* the blend (two logits and an intercept) is fitted on the validation windows, the same windows that fit the live stack;
* nothing of the later GOES-16 period or of GOES-18 is used for any choice, exactly as for the live stack;
* a window without a recent enough SHARP record keeps the live probability.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from flarenet.core.utils import get_logger
from flarenet.gbm6h.pipeline import _metrics, scored
from flarenet.pipelines.evaluation.metrics import best_threshold, safe_auc
from flarenet.sharp import regions as R

log = get_logger(__name__)


def held_out(splits: dict) -> dict:
    """The held-out window sets under the names and file stems ``gbm_6h.py`` uses."""
    named = {
        f"{k} (later period of a training source)": v for k, v in splits.get("test", {}).items()
    }
    named.update(splits.get("eval", {}))
    return {name.split(" ")[0]: ws for name, ws in named.items()}


def _score(ws, bundles, lm, live, device, horizon: int) -> dict:
    sub, tab, p_cnn, p_gbm = scored(ws, bundles, lm, live.gbm, device, horizon)
    return {
        "t_end": np.asarray(sub.t_end), "t_issue": pd.DatetimeIndex(tab.index),
        "y": np.asarray(sub.y_fc).astype(int), "p_live": live.stack.predict(p_cnn, p_gbm),
    }  # fmt: skip


def _check_against(current: Path | None, stem: str, d: dict) -> str | None:
    """None when the live stack reproduces the saved predictions of its run folder (so the paired comparison is between
    the stack that is running and the candidate), else why not."""
    if current is None:
        return None
    f = current / f"gbm6h_predictions_{stem}.csv"
    if not f.exists():
        return f"{f} is missing"
    ref = pd.read_csv(f)
    if len(ref) != len(d["y"]) or not np.allclose(ref["t_end"], d["t_end"]):
        return f"{f.name}: other windows than the ones scored now ({len(ref)} vs {len(d['y'])})"
    if "p_stack" not in ref or not np.allclose(
        ref["p_stack"], d["p_live"], atol=1e-4, equal_nan=True
    ):
        return (
            f"{f.name}: the stack in use gives other probabilities than the ones saved in {current}"
        )
    return None


def _auc(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    return (
        float(safe_auc(y[ok], p[ok])) if ok.sum() and 0 < y[ok].sum() < ok.sum() else float("nan")
    )


def run_region_candidate(
    cfg, splits, bundles, lm, live, device, sharp: pd.DataFrame, flares: pd.DataFrame, out: Path,
    current: Path | None = None, train_start: str = "2021-01-01", min_positives: int = 20,
) -> dict:  # fmt: skip
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    horizon = cfg.data.horizon_min
    t0 = time.time()
    val = _score(splits["val"], bundles, lm, live, device, horizon)
    held = {k: _score(ws, bundles, lm, live, device, horizon) for k, ws in held_out(splits).items()}
    for stem, d in held.items():
        why = _check_against(current, stem, d)
        if why:
            return {"error": why}
    log.info("windows scored in %.1f min", (time.time() - t0) / 60)

    rows = R.region_rows(sharp, flares, horizon_h=horizon / 60.0)
    val_start = val["t_issue"].min()
    lo = pd.Timestamp(train_start, tz="UTC")
    train = (
        (rows["t_issue"] >= lo) & (rows["t_issue"] + pd.Timedelta(minutes=horizon) <= val_start)
    ).to_numpy()
    n_pos = int(rows.loc[train, "y"].sum())
    report: dict = {
        "region_rows": int(len(rows)), "train_rows": int(train.sum()), "train_positive_rows": n_pos,
        "train_start": train_start, "validation_start": str(val_start), "blend": None,
        "thresholds_from_validation": {}, "datasets": {},
    }  # fmt: skip
    if n_pos < min_positives:
        report["note"] = (
            f"only {n_pos} positive region rows to train on (need {min_positives}): no region model"
        )
        _write(out, report)
        return report
    model = R.fit_region_model(rows, train)
    p_row = R.predict_region(model, rows)
    rows["p"] = p_row
    p_disk = R.disk_probability(rows, p_row)
    t_all = rows["t_issue"]

    def between(lo, hi) -> np.ndarray:
        return ((t_all >= lo) & (t_all <= hi)).to_numpy()

    y_row = rows["y"].to_numpy()
    report["region_features_used"] = list(model.cols)
    report["region_auc_rows"] = {"training (in-sample)": _auc(y_row[train], p_row[train])}
    m = between(val_start, val["t_issue"].max())
    report["region_auc_rows"]["validation period"] = _auc(y_row[m], p_row[m])
    for stem, d in held.items():
        m = between(d["t_issue"].min(), d["t_issue"].max())
        report["region_auc_rows"][stem] = _auc(y_row[m], p_row[m])

    val["p_disk"] = R.attach_disk(p_disk, val["t_issue"])
    for d in held.values():
        d["p_disk"] = R.attach_disk(p_disk, d["t_issue"])
    blend = R.fit_blend(val["y"], val["p_live"], val["p_disk"], min_positives)
    report["validation_windows"] = int(len(val["y"]))
    report["validation_windows_with_regions"] = int(np.isfinite(val["p_disk"]).sum())
    report["validation_auc"] = {
        "live": _auc(val["y"], val["p_live"]),
        "disk_alone": _auc(val["y"], val["p_disk"]),
    }
    if blend is None:
        report["note"] = (
            "the blend gave the region model no positive weight (or there were too few validation windows): "
            "it adds nothing the live stack lacks. Keep the live model."
        )
        _write(out, report)
        return report

    def final(d: dict) -> np.ndarray:
        p = d["p_live"].copy()
        ok = np.isfinite(d["p_disk"]) & np.isfinite(p)
        p[ok] = blend.predict(d["p_live"][ok], d["p_disk"][ok])
        return p

    val_final = final(val)
    thr = float(best_threshold(val["y"], val_final, smooth=2)[0])
    report["blend"], report["blend_region_share"] = blend.to_dict(), blend.share_region()
    report["thresholds_from_validation"] = {"stack": thr, "live": float(live.thresholds["stack"])}
    report["validation_auc"]["candidate"] = _auc(val["y"], val_final)
    for stem, d in held.items():
        p = final(d)
        report["datasets"][stem] = {
            "windows": int(len(d["y"])), "flare_windows": int(d["y"].sum()),
            "windows_with_regions": int(np.isfinite(d["p_disk"]).sum()),
            "metrics": {
                "live": _metrics(d["y"], d["p_live"], float(live.thresholds["stack"])),
                "disk_alone": {"AUC": _auc(d["y"], d["p_disk"])},  # uncalibrated by construction: AUC only
                "candidate": _metrics(d["y"], p, thr),
            },
        }  # fmt: skip
        pd.DataFrame(
            {
                "t_end": d["t_end"],
                "y": d["y"],
                "p_stack": p,
                "p_live": d["p_live"],
                "p_disk": d["p_disk"],
            }
        ).to_csv(out / f"gbm6h_predictions_{stem}.csv", index=False)
    _write(out, report)
    return report


def _f(v, d=3) -> str:
    return "n/a" if v is None or v != v else f"{v:.{d}f}"


def render(rep: dict) -> str:
    L = ["# Region-level challenger", ""]
    if rep.get("error"):
        return "\n".join(L + [f"Not run: {rep['error']}"])
    L += [f"Region rows: {rep['region_rows']}. Training rows: {rep['train_rows']} "
          f"({rep['train_positive_rows']} labelled positive), from {rep['train_start']} to the start of "
          f"validation ({rep['validation_start']}).", ""]  # fmt: skip
    if rep.get("region_auc_rows"):
        L += ["Region-level AUC (one row per region and hour; rows whose region flared in the next 6 h are positive):", "",
              "| period | AUC |", "|---|---|"]  # fmt: skip
        L += [f"| {k} | {_f(v)} |" for k, v in rep["region_auc_rows"].items()] + [""]
    va = rep.get("validation_auc")
    if va:
        L += [f"Validation windows: {rep.get('validation_windows')} ({rep.get('validation_windows_with_regions')} with "
              f"a recent SHARP record). AUC: live stack {_f(va.get('live'))}, disk probability alone "
              f"{_f(va.get('disk_alone'))}" + (f", blend {_f(va['candidate'])}." if "candidate" in va else "."), ""]  # fmt: skip
    if rep.get("note"):
        L += [rep["note"], ""]
    if rep.get("blend"):
        b = rep["blend"]
        L += [f"Blend (fitted on validation): {b['a_live']:.3f} x logit(live) + {b['a_region']:.3f} x logit(disk "
              f"probability) + {b['b']:.3f}; region share of the weight {rep['blend_region_share']:.0%}.", ""]  # fmt: skip
    for name, blk in rep.get("datasets", {}).items():
        L += [f"## {name}", "", f"{blk['windows']} windows, {blk['flare_windows']} with a flare, "
              f"{blk['windows_with_regions']} with a recent SHARP record.", "",
              "| forecast | AUC | Brier | TSS | POD | FAR |", "|---|---|---|---|---|---|"]  # fmt: skip
        for k, m in blk["metrics"].items():
            if m:
                L.append(
                    f"| {k} | "
                    + " | ".join(_f(m.get(x)) for x in ("AUC", "Brier", "TSS", "POD", "FAR"))
                    + " |"
                )
        L.append("")
    L += [
        "The decision is made by `scripts/compare_stacks.py` (paired block bootstrap, fixed rule), not by this table."
    ]
    return "\n".join(L)


def _write(out: Path, report: dict) -> None:
    (out / "gbm6h_report.json").write_text(json.dumps(report, indent=2, default=float))
    (out / "region_report.md").write_text(render(report))
