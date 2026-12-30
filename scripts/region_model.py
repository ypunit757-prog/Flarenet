"""Region-level challenger for the 6-hour forecast: does the magnetic state of each active region add to the live stack?

    uv run python scripts/region_model.py -c configs/noaa_all_chrono.yaml
    uv run python scripts/compare_stacks.py runs/goes_all_chrono_gbm_live runs/goes_all_chrono_region --alpha 0.0167

Needs what ``scripts/sharp_fetch.py`` and ``scripts/region_check.py`` already put on disk (the SHARP cache and the NOAA flare
report) and the live stack's run folder (``scripts/gbm_6h.py --live-compatible``). It fits a small tree model on regions
(one row per region and hour: its SHARP parameters, their 24-hour change, its own flare history; label: this region has an
M/X flare in the next 6 hours), turns the regions of each hour into one disk probability, and blends that with the live
stack's probability on the validation windows. Everything is fixed in ``flarenet/sharp/region_model.py`` before any result.

It writes ONLY ``runs/<run_name>_region/`` and never touches ``models/``: the live forecast and the forward test are
unaffected. Whether the candidate is better is decided by ``scripts/compare_stacks.py``, not by this script. A better result
would still need your decision: promoting it restarts the forward test.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flarenet.core.config import load_config
from flarenet.core.utils import resolve_device, setup_logging
from flarenet.gbm6h.live import load_live_stack
from flarenet.orchestration import runner as orch
from flarenet.pipelines.training.checkpoint import load_checkpoint
from flarenet.sharp.features import load_cache
from flarenet.sharp.flares import load_flare_report, pick_report
from flarenet.sharp.region_model import render, run_region_candidate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/noaa_all_chrono.yaml")
    ap.add_argument("--checkpoint", help="default: <runs_dir>/<run_name>/checkpoint.pt")
    ap.add_argument(
        "--current", help="run folder of the live stack, default <runs_dir>/<run_name>_gbm_live"
    )
    ap.add_argument("--stack", help="the stack file inside it, default <current>/gbm6h.pkl")
    ap.add_argument("--cache", help="SHARP cache folder, default <data_dir>/sharp")
    ap.add_argument(
        "--report",
        help="the NOAA flare report CSV, default: the one scripts/region_check.py downloaded",
    )
    ap.add_argument("--out", help="default: <runs_dir>/<run_name>_region")
    ap.add_argument("--train-start", default="2021-01-01",
                    help="first day of training regions (flares carry region numbers from about 2021)")  # fmt: skip
    a = ap.parse_args(argv)
    setup_logging("INFO")

    cfg = load_config(a.config)
    runs = Path(cfg.paths.runs_dir)
    ckpt = Path(a.checkpoint) if a.checkpoint else cfg.run_dir / "checkpoint.pt"
    current = Path(a.current) if a.current else runs / f"{cfg.run_name}_gbm_live"
    stack_file = Path(a.stack) if a.stack else current / "gbm6h.pkl"
    cache = Path(a.cache) if a.cache else cfg.data_dir / "sharp"
    out = Path(a.out) if a.out else runs / f"{cfg.run_name}_region"

    if not ckpt.exists():
        print(f"No checkpoint at {ckpt}: train first with `uv run flarenet run -c {a.config}`.")
        return 2
    live, why = load_live_stack(stack_file, ckpt)
    if live is None:
        print(
            f"The live stack cannot be used: {why}.\nMake it with `uv run python scripts/gbm_6h.py -c {a.config} --live-compatible`."
        )
        return 2
    sharp = load_cache(cache)
    if sharp.empty:
        print(f"No SHARP files in {cache}: run scripts/sharp_fetch.py first.")
        return 2
    report = Path(a.report) if a.report else None
    if report is None:
        folder = cfg.data_dir / "flare_report"
        names = sorted(p.name for p in folder.glob("*.csv")) if folder.exists() else []
        chosen = pick_report(names) if names else None
        if chosen is None:
            print(
                f"No flare report in {folder}: run scripts/region_check.py first, or pass --report FILE.csv."
            )
            return 2
        report = folder / chosen
    try:
        flares = load_flare_report(report)
    except ValueError as e:
        print(e)
        return 2
    print(
        f"SHARP: {len(sharp)} region records to {sharp['t'].max():%Y-%m-%d}; flare report {report.name}: {len(flares)} flares"
    )

    device = resolve_device(cfg.training.device)
    lm = load_checkpoint(ckpt, device)
    ctx = orch.run_features(cfg)
    rep = run_region_candidate(cfg, ctx.state["splits"], ctx.state["bundles"], lm, live, device, sharp, flares,
                               out, current=current, train_start=a.train_start)  # fmt: skip
    if rep.get("error"):
        print(
            f"\nStopped: {rep['error']}\nThe candidate must be scored on exactly the windows of {current}; nothing was written."
        )
        return 2
    print("\n" + render(rep))
    print(f"\nWritten to {out}/")
    if rep.get("blend"):
        print(f"Judge it:  uv run python scripts/compare_stacks.py {current} {out} --alpha 0.0167")
    else:
        print("No candidate to compare: the live stack stays.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
