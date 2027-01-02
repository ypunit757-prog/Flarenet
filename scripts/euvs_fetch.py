"""Download the GOES-R EUVS yearly files that the EUVS challenger needs, once, and say what they hold.

    uv run python scripts/euvs_fetch.py -c configs/noaa_all_chrono.yaml

One science-quality 1-minute file per satellite and year (about 40 MB each): GOES-16 for the years of the training source
(``goes16_all``) and GOES-18 for the years of ``goes18_test``. Files go to ``runs/euvs_cache/`` (nothing else is written);
files already there, or already downloaded by ``scripts/data_options_check.py`` (``--reuse``), are not fetched again, and an
interrupted run continues where it stopped. Three downloads run at once.

When the files are in, each is read and the table shows, per satellite and year: the minutes in the file, the share that
has a value for ``irr_304`` after the flags are applied, the first and last day with a value, the lines the file lacks, and
how many minutes were flagged although they had a value (they are treated as missing). Exit code 0 = every needed year
is present and readable; 2 = something is missing (the lines say what).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import data_options_check as DOC  # noqa: E402

from flarenet.core.config import load_config  # noqa: E402
from flarenet.euvs.features import LINES, load_satellite, version_key  # noqa: E402
from flarenet.sources.base import SourceUnavailable  # noqa: E402

SOURCES = {
    16: "goes16_all",
    18: "goes18_test",
}  # satellite -> the config source whose years it must cover


def config_periods(cfg) -> dict[int, tuple[date, date]]:
    out = {}
    for sat, name in SOURCES.items():
        p = cfg.source(name).params
        out[sat] = (
            date.fromisoformat(str(p["start"])[:10]),
            date.fromisoformat(str(p["end"])[:10]),
        )
    return out


def plan_files(
    files_by_sat: dict[int, list[dict]], periods: dict[int, tuple[date, date]], max_bytes: int
):
    """One yearly file per satellite and year of its period (the newest version within the size limit), and the years
    for which there is none. The year of two days before the start is included: the features look back 24 hours."""
    chosen, missing = [], []
    for sat, (start, end) in periods.items():
        for year in range((start - timedelta(days=2)).year, end.year + 1):
            cands = [
                f for f in files_by_sat.get(sat, [])
                if f["kind"] == "year" and f["start"].year == year and (f["size"] is None or f["size"] <= max_bytes)
            ]  # fmt: skip
            if cands:
                chosen.append(max(cands, key=lambda f: version_key(f["version"])))
            else:
                missing.append((sat, year))
    return chosen, missing


def fetch_one(f: dict, out: Path, reuse: list[Path]) -> tuple[str, float]:
    """Make ``out/<name>`` exist: keep it, copy it from a ``reuse`` folder, or download it. Returns (how, seconds)."""
    name = f["name"].split("/")[-1]
    dest = out / name
    t0 = time.time()
    if dest.exists():
        return "already there", 0.0
    for r in reuse:
        if (r / name).exists():
            shutil.copy(r / name, dest)
            return "copied from an earlier run", time.time() - t0
    DOC.download_file(f["url"], dest, timeout=300, retries=3)
    return "downloaded", time.time() - t0


def summary_rows(cache: Path, apply_flag: bool = True) -> list[dict]:
    rows = []
    for sat in SOURCES:
        df, infos = load_satellite(cache, sat, apply_flag=apply_flag)
        for info in infos:
            year = info["year"]
            sub = df[(df.index >= f"{year}-01-01") & (df.index < f"{year + 1}-01-01")]
            have = sub["irr_304"].notna() if "irr_304" in sub else sub.iloc[:, 0].notna()
            rows.append({
                "satellite": sat, "year": year, "file": info["file"], "minutes": info["minutes"],
                "valid_share": float(have.mean()) if len(have) else 0.0,
                "first": sub.index[have.to_numpy()].min().date().isoformat() if have.any() else None,
                "last": sub.index[have.to_numpy()].max().date().isoformat() if have.any() else None,
                "missing_lines": info["missing"], "flagged_with_value": sum(info["flagged_with_value"].values()),
            })  # fmt: skip
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-c", "--config", default="configs/noaa_all_chrono.yaml")
    ap.add_argument("--out", default="runs/euvs_cache")
    ap.add_argument("--reuse", nargs="*", default=["runs/data_options_check/samples/euvs"],
                    help="folders of EUVS files to copy from instead of downloading")  # fmt: skip
    ap.add_argument("--max-mb", type=float, default=100.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="only list what would be fetched")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    periods = config_periods(cfg)
    files_by_sat: dict[int, list[dict]] = {}
    for sat in periods:
        try:
            files_by_sat[sat] = DOC.euvs_files(sat)
        except SourceUnavailable as e:
            print(f"GOES-{sat}: cannot read the EUVS listing ({e})")
            return 2
    chosen, missing = plan_files(files_by_sat, periods, int(a.max_mb * 1024**2))
    out = Path(a.out)
    reuse = [Path(r) for r in a.reuse]
    print(
        f"EUVS files needed: {len(chosen)} ({', '.join(f'GOES-{s}: {p[0]} to {p[1]}' for s, p in periods.items())})"
    )
    for f in chosen:
        name = f["name"].split("/")[-1]
        have = "  (already in the cache)" if (out / name).exists() else ""
        print(f"   {name}  {DOC.human(f['size'])}{have}")
    for sat, year in missing:
        print(f"   NO yearly file within {a.max_mb:.0f} MB for GOES-{sat} {year}")
    if a.dry_run:
        return 2 if missing else 0

    out.mkdir(parents=True, exist_ok=True)
    failed = []
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        jobs = {pool.submit(fetch_one, f, out, reuse): f for f in chosen}
        for job in as_completed(jobs):
            name = jobs[job]["name"].split("/")[-1]
            try:
                how, secs = job.result()
                print(f"   {name}: {how}" + (f" ({secs:.0f} s)" if secs >= 1 else ""))
            except (SourceUnavailable, OSError) as e:
                print(f"   {name}: FAILED ({e})")
                failed.append(name)

    print("\nWhat the files hold (flags applied: a flag other than 0 counts as missing):")
    print(
        f"   {'sat':>4} {'year':>5} {'minutes':>8} {'irr_304':>8}  {'first day':<11}{'last day':<11}{'flagged but valued':>19}  lines missing"
    )
    rows = summary_rows(out)
    for r in rows:
        print(f"   {r['satellite']:>4} {r['year']:>5} {r['minutes']:>8} {100 * r['valid_share']:>7.1f}%  {r['first'] or '-':<11}{r['last'] or '-':<11}{r['flagged_with_value']:>19}  {', '.join(r['missing_lines']) or 'none'}")  # fmt: skip
    have = {(r["satellite"], r["year"]) for r in rows}
    absent = [
        (f["sat"], f["start"].year) for f in chosen if (f["sat"], f["start"].year) not in have
    ]
    ok = not failed and not missing and not absent
    marker = out / (
        "euvs_fetch.json" if ok else "euvs_fetch_incomplete.json"
    )  # only a complete fetch leaves the done-marker
    marker.write_text(json.dumps({"ok": ok, "rows": rows, "missing": missing, "failed": failed, "lines": list(LINES)}, indent=2, default=str))  # fmt: skip
    print("\n" + ("All needed years are in " + str(out) + "/." if ok else "NOT COMPLETE: " + (f"failed {failed}; " if failed else "") + (f"no file for {missing}; " if missing else "") + (f"unreadable {absent}" if absent else "")))  # fmt: skip
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
