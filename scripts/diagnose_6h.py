"""Why does the 6-hour forecast stop where it does?  Is it overfitting, too little data, or too little information?

    uv run python scripts/diagnose_6h.py -c configs/noaa_all_chrono.yaml --live-compatible

Reads the trained network of the config (``runs/<run_name>/checkpoint.pt``, or ``--checkpoint``) and the windows already
cached by ``flarenet run``; it trains and installs nothing and writes only ``runs/<run_name>_diagnose/``:

    diagnose_6h.md    the reading, then the tables (gap, learning curve, capacity, persistence, quiet Sun)
    diagnose_6h.json  the same numbers

About 5 to 10 minutes on a laptop (most of it building the tree-model features). The rules for reading each check are
fixed in ``flarenet/gbm6h/diagnose.py`` and printed at the top of the report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flarenet.core.config import load_config
from flarenet.core.utils import resolve_device, setup_logging
from flarenet.gbm6h.diagnose import diagnose
from flarenet.gbm6h.pipeline import LIVE_COMPATIBLE_DROP
from flarenet.orchestration import runner as orch
from flarenet.pipelines.training.checkpoint import load_checkpoint


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--checkpoint", help="default: <runs_dir>/<run_name>/checkpoint.pt")
    ap.add_argument("--out", help="default: <runs_dir>/<run_name>_diagnose")
    ap.add_argument("--live-compatible", action="store_true",
                    help="drop the features the live NOAA feed cannot provide (rot_*, *168*), as the live stack does")  # fmt: skip
    ap.add_argument(
        "--train-stride",
        type=int,
        default=60,
        help="minutes between training windows of the tree model",
    )
    ap.add_argument("--fractions", default="0.25,0.5,0.75,1.0", help="shares of the training data for the learning curve")  # fmt: skip
    ap.add_argument(
        "--seeds", type=int, default=3, help="random block draws per share below 100 %%"
    )
    ap.add_argument("--block-hours", type=float, default=72.0)
    a = ap.parse_args(argv)
    setup_logging("INFO")

    cfg = load_config(a.config)
    ckpt = Path(a.checkpoint) if a.checkpoint else cfg.run_dir / "checkpoint.pt"
    if not ckpt.exists():
        print(f"No checkpoint at {ckpt}: train first with `uv run flarenet run -c {a.config}`.")
        return 2
    fractions = tuple(sorted({float(x) for x in a.fractions.split(",") if x.strip()}))
    if not fractions or fractions[0] <= 0 or fractions[-1] > 1:
        print("--fractions must be numbers in (0, 1], e.g. 0.25,0.5,0.75,1.0")
        return 2
    device = resolve_device(cfg.training.device)
    lm = load_checkpoint(ckpt, device)
    ctx = orch.run_features(cfg)
    out = Path(a.out) if a.out else Path(cfg.paths.runs_dir) / f"{cfg.run_name}_diagnose"
    drop = LIVE_COMPATIBLE_DROP if a.live_compatible else ()
    rep = diagnose(cfg, ctx.state["splits"], ctx.state["bundles"], lm, device, out,
                   train_stride=a.train_stride, fractions=fractions, n_seeds=a.seeds,
                   block_hours=a.block_hours, drop=drop)  # fmt: skip
    print((out / "diagnose_6h.md").read_text())
    print(f"Written to {out}/  (primary dataset: {rep['primary']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
