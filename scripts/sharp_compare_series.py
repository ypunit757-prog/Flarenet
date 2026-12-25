"""Do the near-real-time and the definitive SHARP series give the same numbers for the model's inputs?

    uv run --extra sharp python scripts/sharp_fetch.py -c configs/noaa_all_chrono.yaml \
        --series hmi.sharp_cea_720s_nrt --cache data/sharp_nrt --start 2026-07-01 --end 2026-09-30
    uv run python scripts/sharp_compare_series.py data/sharp data/sharp_nrt

Training uses the definitive series; a live forecast could only use the near-real-time one (the definitive records
appear 30 to 45 days late). If the two differ, a gain measured on the definitive series would not carry over.

The comparison is on what the model uses: the per-hour totals over the visible disk (``m_usflux_sum`` and so on),
matched by hour. Regions are not matched one by one: the two series number their regions differently.

How to read it: a tree model uses thresholds on these values, so what matters is (1) a rank correlation near 1 (>= 0.95
is comfortable), (2) a small systematic bias (a bias of x % moves every threshold by about x %), (3) few hours where one
series has a value and the other not. The decisive test is scoring the trained stack on near-real-time inputs; it is only
worth building if the experiment shows a gain.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flarenet.sharp import SERIES, SERIES_NRT, compare_summaries, disk_summary, load_cache


def render(tab, n_hours: int, span: str) -> str:
    L = [f"{n_hours} hours in common ({span}).", "",
         "| feature | hours | rank corr | bias | median abs diff | 90th pct abs diff | only one has it |",
         "|---|---|---|---|---|---|---|"]  # fmt: skip
    f = lambda v: "n/a" if v != v else f"{v:.3f}"  # noqa: E731
    p = lambda v: "n/a" if v != v else f"{v:+.1%}"  # noqa: E731
    q = lambda v: "n/a" if v != v else f"{v:.1%}"  # noqa: E731
    for name, r in tab.iterrows():
        L.append(f"| {name} | {r['hours']} | {f(r['spearman'])} | {p(r['bias'])} | {q(r['abs_median'])} | "
                 f"{q(r['abs_p90'])} | {r['one_sided']} |")  # fmt: skip
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "definitive", type=Path, help="cache folder of the definitive series (data/sharp)"
    )
    ap.add_argument(
        "nrt", type=Path, help="cache folder of the near-real-time series (data/sharp_nrt)"
    )
    ap.add_argument("--out", type=Path, help="also write the table here (markdown)")
    a = ap.parse_args(argv)

    raw_a, raw_b = load_cache(a.definitive, SERIES), load_cache(a.nrt, SERIES_NRT)
    for name, raw, d, ser in (
        ("definitive", raw_a, a.definitive, SERIES),
        ("near-real-time", raw_b, a.nrt, SERIES_NRT),
    ):
        if raw.empty:
            print(f"No {name} files ({ser}_YYYY_MM.csv) in {d}: run scripts/sharp_fetch.py first.")
            return 2
    sa, sb = disk_summary(raw_a), disk_summary(raw_b)
    tab, n = compare_summaries(sa, sb)
    if n == 0:
        print(f"The two caches have no hour in common ({sa.index.min()} to {sa.index.max()} against "
              f"{sb.index.min()} to {sb.index.max()}): fetch the same dates for both.")  # fmt: skip
        return 2
    common = sa.index.round("h").intersection(sb.index.round("h"))
    text = render(tab, n, f"{common.min():%Y-%m-%d} to {common.max():%Y-%m-%d}")
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
        print(f"\nWritten to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
