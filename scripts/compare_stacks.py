"""Is the candidate 6-hour stack better than the one running now? A paired test on the same windows.

    uv run python scripts/compare_stacks.py runs/goes_all_chrono_gbm_live runs/goes_all_chrono_gbm_sharp

Both arguments are output folders of ``scripts/gbm_6h.py`` (the first is the live stack, made with ``--live-compatible``).
Their final forecasts (network + tree model, stacked) are compared on the windows both scored, with a block bootstrap of
the DIFFERENCE (candidate minus current), the same rule as ``scripts/challenger_6h.py``:

  better     the AUC interval of the difference lies entirely above zero AND the Brier interval's upper end is <= 0
  worse      the AUC interval lies entirely below zero
  otherwise  "no established difference": the current stack stays

The decision is made on the first dataset (default goes18_test, the satellite the models never trained on). The later part
of GOES-16 is shown as a consistency check: a gain on GOES-18 that is a loss there is not trusted.

Caution: each candidate scored on GOES-18 raises the chance that one of them wins by luck, and GOES-18 has already
decided one adopt/reject choice of this project. The cleanest final test is data after 2026-09-30 (the forward test).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from challenger_6h import compare, verdict  # noqa: E402

METRICS = ("AUC", "Brier", "TSS", "POD", "FAR")


def _f(v, d=3) -> str:
    return "n/a" if v is None or v != v else f"{v:.{d}f}"


def render(results: dict, cur: Path, cand: Path, primary: str, alpha: float = 0.05) -> str:
    L = [
        "# Candidate stack against the current stack",
        "",
        f"current:   `{cur}`",
        f"candidate: `{cand}`",
        "",
    ]
    for name, res in results.items():
        role = "DECISION" if name == primary else "consistency check"
        L += [f"## {name} ({role})", ""]
        if isinstance(res, str):
            L += [f"Not compared: {res}", ""]
            continue
        L += [f"{res['windows']} windows scored by both.", "",
              f"| metric | current | candidate | candidate - current | {100 * (1 - alpha):g}% interval |",
              "|---|---|---|---|---|"]  # fmt: skip
        for m in METRICS:
            if m in res:
                r = res[m]
                lo, hi = r["ci95"]
                L.append(
                    f"| {m} | {_f(r['a'])} | {_f(r['b'])} | {_f(r['diff'], 4)} | [{_f(lo, 4)}, {_f(hi, 4)}] |"
                )
        L += ["", f"Verdict: **{verdict(res)}**", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("current", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--datasets", nargs="+", default=["goes18_test", "goes16_all"],
                    help="the first decides, the others are consistency checks")  # fmt: skip
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.05,
                    help="1 - confidence level of the intervals. 0.05 for one candidate; divide by the number of "
                         "candidates scored on the same data (scripts/try_recent_split.sh uses 0.025)")  # fmt: skip
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="default: <candidate>/compare_vs_current")
    a = ap.parse_args(argv)
    for what, folder in (("current", a.current), ("candidate", a.candidate)):
        if not folder.is_dir():
            print(
                f"The {what} folder {folder} does not exist: the run that makes it has not finished (or has not been started)."
            )
            return 2

    results = {
        d: compare(a.current, a.candidate, a.bootstrap, a.alpha, a.seed, d) for d in a.datasets
    }
    text = render(results, a.current, a.candidate, a.datasets[0], a.alpha)
    print(text)
    out = a.out or a.candidate / "compare_vs_current"
    out.with_suffix(".md").write_text(text)
    out.with_suffix(".json").write_text(json.dumps(results, indent=2, default=float))
    print(f"Written to {out}.md and {out}.json")
    primary = results[a.datasets[0]]
    if isinstance(primary, str):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
