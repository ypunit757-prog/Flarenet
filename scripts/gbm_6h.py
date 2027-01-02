"""Fit a tree model on long-memory features and stack it with a trained 6-hour network.

    uv run python scripts/gbm_6h.py -c configs/noaa_all_chrono.yaml

Uses the checkpoint ``runs/<run_name>/checkpoint.pt`` of the config (or ``--checkpoint``) and the windows already cached
by ``flarenet run``; it needs no new downloads. About 5 to 10 minutes on a laptop for the eight-year GOES-16 series
(most of it building the features). Add `--live-compatible` to leave out the features a live forecast could not compute (27-day
rotation, 168-hour windows). Results go to ``runs/<run_name>_gbm/``:

    gbm6h_report.md    network vs tree model vs stack on validation, the later part of GOES-16 and GOES-18, with
                       paired intervals for the differences
    gbm6h_report.json  the same numbers
    gbm6h_predictions_*.csv   per-window probabilities of the three models
    gbm6h.pkl          the fitted tree model and stacking weights (not used by the live forecast)

What decides whether it helped: the "stack minus network" table on goes18_test. If its AUC/Brier interval includes
zero, the tree model adds nothing measurable and the network alone stays.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from flarenet.core.config import load_config
from flarenet.core.utils import resolve_device, setup_logging
from flarenet.gbm6h.pipeline import LIVE_COMPATIBLE_DROP, fit_and_evaluate
from flarenet.orchestration import runner as orch
from flarenet.pipelines.training.checkpoint import load_checkpoint


def sharp_extra(cache_dir: str, latency_min: float):
    """The ``extra`` hook of ``set_features``: SHARP summary rows aligned to the forecast times, with a coverage report."""
    from flarenet.sharp import attach, disk_summary, load_cache

    raw = load_cache(cache_dir)
    if raw.empty:
        raise SystemExit(f"No SHARP files in {cache_dir}: run scripts/sharp_fetch.py first.")
    summary = disk_summary(raw)
    print(f"SHARP: {len(raw)} region records, {len(summary)} times, {summary.index.min():%Y-%m-%d} to "
          f"{summary.index.max():%Y-%m-%d}; records usable {latency_min:.0f} min after their stamp")  # fmt: skip

    def extra(times):
        out = attach(summary, times, latency_min=latency_min)
        have = float(out["m_usflux_sum"].notna().mean()) if len(out) else float("nan")
        print(f"SHARP: {have:.0%} of {len(out)} forecast times have a magnetic record")
        return out

    return extra


def euvs_extra(cache_dir: str, latency_min: float, switch=None, apply_flag: bool = True):
    """The ``extra`` hook of ``set_features``: EUVS features aligned to the forecast times, with a coverage report.

    GOES-16 files serve the times before ``switch`` and GOES-18 files the times from it on (the split of the config:
    ``goes18_test`` starts there). With files of one satellite only, that satellite serves every time."""
    import pandas as pd

    from flarenet.euvs import attach, load_satellite, minute_features

    feats = {}
    for sat in (16, 18):
        df, infos = load_satellite(cache_dir, sat, apply_flag=apply_flag)
        if df.empty:
            continue
        feats[sat] = minute_features(df)
        miss = sorted({m for i in infos for m in i["missing"]})
        print(f"EUVS GOES-{sat}: {len(infos)} yearly files, {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}"
              + (f"; lines missing in some file: {', '.join(miss)}" if miss else ""))  # fmt: skip
    if not feats:
        raise SystemExit(f"No EUVS files in {cache_dir}: run scripts/euvs_fetch.py first.")
    if len(feats) == 2 and switch is None:
        raise SystemExit(
            "Files of two satellites need the time at which the second takes over: pass --euvs-switch."
        )
    sats = sorted(feats)
    segments = [(None, sats[0])]
    if len(sats) == 2:
        t = pd.Timestamp(switch)
        segments.append(
            (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC"), sats[1])
        )

    def extra(times):
        out = attach(feats, segments, times, latency_min=latency_min)
        have = float(out.notna().mean().mean()) if len(out) else float("nan")
        first = out.get("euv_irr_304_rel24")
        print(f"EUVS: {have:.0%} of the {len(out)} x {out.shape[1]} feature values are present"
              + (f"; {float(first.notna().mean()):.0%} of the forecast times have the irr_304 features" if first is not None else ""))  # fmt: skip
        return out

    return extra


def _eval_start(cfg):
    """Start of the ``goes18_test`` source of the config (where GOES-18 takes over from GOES-16), or None."""
    try:
        return str(cfg.source("goes18_test").params["start"])[:10]
    except (KeyError, AttributeError, TypeError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--checkpoint", help="default: <runs_dir>/<run_name>/checkpoint.pt")
    ap.add_argument("--out", help="default: <runs_dir>/<run_name>_gbm")
    ap.add_argument(
        "--train-stride",
        type=int,
        default=60,
        help="minutes between training windows of the tree model",
    )
    ap.add_argument("--live-compatible", action="store_true",
                    help="drop the features the live NOAA feed (7 days of history) cannot provide: rot_* and *168*")  # fmt: skip
    ap.add_argument(
        "--drop", default="", help="comma-separated column patterns to leave out, e.g. 'rot_*,h_*'"
    )
    ap.add_argument("--install", metavar="PATH",
                    help="also copy the stack file for the live forecast to PATH (e.g. models/gbm6h_live.pkl); needs --live-compatible")  # fmt: skip
    ap.add_argument("--sharp", metavar="CACHE_DIR",
                    help="EXPERIMENT: add SDO/HMI active-region magnetic features from the cache made by scripts/sharp_fetch.py; "
                         "never installed live; judge it with scripts/compare_stacks.py")  # fmt: skip
    ap.add_argument("--sharp-latency-min", type=float, default=180.0,
                    help="how old a SHARP record must be before a forecast may use it (measure it with scripts/sharp_check.py)")  # fmt: skip
    ap.add_argument("--euvs", metavar="CACHE_DIR",
                    help="EXPERIMENT: add GOES-R EUVS ultraviolet irradiance features from the files fetched by scripts/euvs_fetch.py; "
                         "never installed live; judge it with scripts/compare_stacks.py")  # fmt: skip
    ap.add_argument("--euvs-latency-min", type=float, default=10.0,
                    help="how old an EUVS minute must be before a forecast may use it")  # fmt: skip
    ap.add_argument("--euvs-switch", metavar="YYYY-MM-DD",
                    help="first day served by the GOES-18 EUVS files (default: the start of the config's goes18_test source)")  # fmt: skip
    ap.add_argument(
        "--euvs-ignore-flags", action="store_true", help="use EUVS values whatever their flag says"
    )
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    setup_logging(
        "INFO"
    )  # the scripts are not the CLI: without this the progress lines are never shown

    if a.install and not a.live_compatible:
        print(
            "--install needs --live-compatible: the live feed cannot provide the 27-day and 168-hour features."
        )
        return 2
    if a.install and a.sharp:
        print(
            "--install cannot be combined with --sharp: the live forecast has no magnetic data yet."
        )
        return 2
    if a.install and a.euvs:
        print("--install cannot be combined with --euvs: the live forecast reads no EUVS data yet.")
        return 2
    if a.sharp and a.euvs:
        print("--sharp and --euvs are separate experiments: run them one at a time.")
        return 2
    cfg = load_config(a.config)
    ckpt = Path(a.checkpoint) if a.checkpoint else cfg.run_dir / "checkpoint.pt"
    if not ckpt.exists():
        print(f"No checkpoint at {ckpt}: train first with `uv run flarenet run -c {a.config}`.")
        return 2
    device = resolve_device(cfg.training.device)
    lm = load_checkpoint(ckpt, device)
    ctx = orch.run_features(cfg)
    drop = tuple(p for p in a.drop.split(",") if p) + (
        LIVE_COMPATIBLE_DROP if a.live_compatible else ()
    )
    suffix = "_gbm_live" if a.live_compatible else "_gbm"
    if a.sharp:
        suffix += "_sharp"
        extra = sharp_extra(a.sharp, a.sharp_latency_min)
    elif a.euvs:
        suffix += "_euvs"
        extra = euvs_extra(
            a.euvs, a.euvs_latency_min, a.euvs_switch or _eval_start(cfg), not a.euvs_ignore_flags
        )
    else:
        extra = None
    out = Path(a.out) if a.out else Path(cfg.paths.runs_dir) / f"{cfg.run_name}{suffix}"
    fit_and_evaluate(cfg, ctx.state["splits"], ctx.state["bundles"], lm, device, out,
                     train_stride=a.train_stride, n_boot=a.bootstrap, seed=a.seed, drop=drop, checkpoint_path=ckpt, extra=extra)  # fmt: skip
    print((out / "gbm6h_report.md").read_text())
    print(f"Written to {out}/")
    if a.install:
        from flarenet.gbm6h.live import load_live_stack

        ok, why = load_live_stack(out / "gbm6h.pkl", ckpt)
        if ok is None:
            print(f"Not installed: {why}.")
            return 3
        Path(a.install).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "gbm6h.pkl", a.install)
        print(
            f"Installed {a.install} (valid only with {ckpt}); commit it next to models/flarenet.pt."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
