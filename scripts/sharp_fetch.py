"""Download the SHARP keywords for the dates a config covers (one file per month, resumable).

    uv sync --extra sharp
    uv run python scripts/sharp_fetch.py -c configs/noaa_all_chrono.yaml

Needs no account. Roughly 100 months of hourly records for all active regions; allow 10 to 30 minutes, mostly JSOC
latency. Run it again after an interruption: finished months are skipped, failed ones are retried. Files go to
``<data_dir>/sharp/`` (``--cache`` changes that). ``--series hmi.sharp_cea_720s_nrt`` fetches the near-real-time series.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from flarenet.core.config import load_config
from flarenet.core.utils import setup_logging
from flarenet.sharp.fetch import SERIES, download


def config_range(cfg) -> tuple[date, date]:
    """First and last day any source of the config covers."""
    starts, ends = [], []
    for s in cfg.sources:
        p = s.params or {}
        if p.get("start") and p.get("end"):
            starts.append(date.fromisoformat(str(p["start"])[:10]))
            ends.append(date.fromisoformat(str(p["end"])[:10]))
    if not starts:
        raise SystemExit("The config's sources have no start/end dates: pass --start and --end.")
    return min(starts), max(ends)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--start", help="YYYY-MM-DD (default: first day of the config's sources)")
    ap.add_argument("--end", help="YYYY-MM-DD (default: last day of the config's sources)")
    ap.add_argument("--series", default=SERIES)
    ap.add_argument(
        "--cadence",
        default="1h",
        help="one record per region per this step (JSOC syntax: 1h, 30m, 6h)",
    )
    ap.add_argument("--cache", help="default: <data_dir>/sharp")
    ap.add_argument("--chunk-days", type=int, default=None,
                    help="ask for this many days per query (default: a whole month, cut in halves if the server fails; "
                         "the near-real-time series needs 7)")  # fmt: skip
    a = ap.parse_args(argv)
    setup_logging("INFO")

    cfg = load_config(a.config)
    c_start, c_end = config_range(cfg) if not (a.start and a.end) else (None, None)
    start = date.fromisoformat(a.start) if a.start else c_start
    end = date.fromisoformat(a.end) if a.end else c_end
    end = min(end, date.today())
    cache = Path(a.cache) if a.cache else cfg.data_dir / "sharp"
    print(f"SHARP {a.series}, {start} to {end}, cadence {a.cadence} -> {cache}/")

    res = download(cache, start, end, series=a.series, cadence=a.cadence, chunk_days=a.chunk_days)
    print(f"\nfetched {len(res['fetched'])} months, already cached {len(res['cached'])}, "
          f"failed {len(res['failed'])}")  # fmt: skip
    if res["failed"]:
        print("Failed months (run the same command again to retry them): "
              + ", ".join(f"{d:%Y-%m}" for d in res["failed"]))  # fmt: skip
        return 1
    if a.series == SERIES:
        print(f"\nNext:  uv run python scripts/gbm_6h.py -c {a.config} --checkpoint models/flarenet.pt "
              f"--live-compatible --sharp {cache} --out runs/goes_all_chrono_gbm_sharp")  # fmt: skip
    else:
        print(
            f"\nNext:  uv run python scripts/sharp_compare_series.py <the definitive cache folder> {cache}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
