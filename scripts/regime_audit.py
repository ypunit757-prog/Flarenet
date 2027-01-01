"""How does the 6-hour stack behave after large flares, after small ones and on a quiet Sun?  (calibration, ranking, all-clear reliability)

    uv run python scripts/regime_audit.py -c configs/noaa_all_chrono.yaml

Reads the saved final probabilities of the live stack's run folder (``runs/<run_name>_gbm_live/``, made by
``scripts/gbm_6h.py --live-compatible``), the NOAA flare report that ``scripts/region_check.py`` downloaded, and the cached
windows of ``flarenet run`` (only for the clock time of each window). It trains nothing, installs nothing and writes only
``<that run folder>/regimes/``:

    regime_audit.md    the tables and one sentence per finding
    regime_audit.json  the same numbers

Every forecast time is put into one of four situations from the flares that had already peaked (an M/X flare in the last
6 h, 6 to 24 h ago, only C flares in the last 24 h, nothing at C or above), and the stack is scored inside each: are its
probabilities believable there, does it rank flare windows above the rest there, how often is an all-clear followed by an
M/X flare. The rules for reading are fixed in ``flarenet/gbm6h/regimes.py`` and printed in the report's reasoning. About a
minute. It is an audit of the stack that is running, not a new model, and it is not a comparison with NOAA.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from flarenet.core.config import load_config
from flarenet.core.utils import setup_logging
from flarenet.gbm6h.regimes import audit_dataset, render
from flarenet.orchestration import runner as orch
from flarenet.sharp.flares import load_flare_report, pick_report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/noaa_all_chrono.yaml")
    ap.add_argument(
        "--run", help="run folder of the live stack, default <runs_dir>/<run_name>_gbm_live"
    )
    ap.add_argument(
        "--report",
        help="the NOAA flare report CSV, default: the one scripts/region_check.py downloaded",
    )
    ap.add_argument("--datasets", nargs="+", default=["goes18_test", "goes16_all"])
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--block-hours", type=float, default=72.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="default: <run folder>/regimes")
    a = ap.parse_args(argv)
    setup_logging("INFO")

    cfg = load_config(a.config)
    run = Path(a.run) if a.run else Path(cfg.paths.runs_dir) / f"{cfg.run_name}_gbm_live"
    rep_file = run / "gbm6h_report.json"
    if not run.is_dir() or not rep_file.exists():
        print(
            f"No stack run in {run} (it needs gbm6h_report.json and the predictions): make it with "
            f"`uv run python scripts/gbm_6h.py -c {a.config} --live-compatible`."
        )
        return 2
    thr = float(json.loads(rep_file.read_text())["thresholds_from_validation"]["stack"])
    report = Path(a.report) if a.report else None
    if report is not None and not report.is_file():
        print(f"The flare report {report} does not exist.")
        return 2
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
        f"flare report {report.name}: {len(flares)} flares; stack run {run}; alert threshold {thr:.3f}"
    )

    ctx = orch.run_features(cfg)
    bundles = ctx.state["bundles"]
    result = {"run": str(run), "threshold": thr, "datasets": {}}
    for name in a.datasets:
        csv = run / f"gbm6h_predictions_{name}.csv"
        if not csv.exists():
            result["datasets"][name] = f"{csv.name} is not in {run}"
            continue
        if name not in bundles:
            result["datasets"][name] = f"the config has no source called {name}"
            continue
        df = pd.read_csv(csv)
        if "p_stack" not in df:
            result["datasets"][name] = (
                "the run has no stacked forecast (the tree model got no positive weight)"
            )
            continue
        t_issue = pd.to_datetime(
            bundles[name].t0_unix + df["t_end"].to_numpy() * 60.0, unit="s", utc=True
        )
        try:
            result["datasets"][name] = audit_dataset(
                df, t_issue, flares, thr, n_boot=a.bootstrap, block_hours=a.block_hours, seed=a.seed
            )
        except ValueError as e:
            result["datasets"][name] = str(e)
    text = render(result)
    print("\n" + text)
    out = Path(a.out) if a.out else run / "regimes"
    out.mkdir(parents=True, exist_ok=True)
    (out / "regime_audit.md").write_text(text)
    (out / "regime_audit.json").write_text(json.dumps(result, indent=2, default=float))
    print(f"Written to {out}/")
    ok = [d for d in result["datasets"].values() if isinstance(d, dict)]
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
