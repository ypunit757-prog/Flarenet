"""A one- to two-minute check of the SHARP (SDO/HMI magnetic field) access before downloading eight years of it.

    uv run --extra sharp python scripts/sharp_check.py

It answers the three questions the experiment depends on and that nobody can answer from here:

  1. Can this machine query JSOC (Stanford) for keywords, and does the series have the numbers we want?
  2. How old is the newest near-real-time record when it becomes available (``DATE - T_REC``, and now - newest T_REC)?
     A live forecast could only use records that old. ``features.attach(latency_min=...)`` assumes 180 minutes.
  3. Which ages does each series have (the near-real-time one keeps only recent records, the definitive one appears
     with a delay), and do the two agree where both exist? Training uses the definitive series; a
     live forecast would use the near-real-time one. If they differ a lot, a gain measured on the definitive series
     would not carry over to the live forecast.

Nothing is written. Exit code 0 if 1 worked (2 and 3 may say "not available": the answer is then printed plainly).
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from flarenet.sharp.features import clean, compare_summaries, disk_summary
from flarenet.sharp.fetch import KEYWORDS, SERIES, SERIES_NRT, make_client, parse_trec, usable_keys


def _query(client, q: str, keys) -> pd.DataFrame | None:
    try:
        df = client.query(q, key=list(keys))
    except Exception as e:  # network, JSOC down, bad series name: say what happened
        print(f"   query failed: {type(e).__name__}: {e}")
        return None
    return df if df is not None and len(df) else None


def main() -> int:
    client = make_client()
    now = datetime.now(timezone.utc)

    print("1. Definitive series, one old day")
    keys = usable_keys(client, SERIES)
    print(f"   {len(keys)} of {len(KEYWORDS)} wanted keywords exist: {', '.join(keys)}")
    t0 = time.time()
    day = f"{SERIES}[][2024.03.10_00:00_TAI/1d@1h]"
    df = _query(client, day, keys)
    if df is None:
        print(
            "   FAILED: no records. Check the internet connection, or whether the series name changed."
        )
        return 1
    print(f"   {len(df)} records for 2024-03-10 in {time.time() - t0:.1f} s "
          f"({df['HARPNUM'].nunique()} regions); ~{len(df) * 31 / 1000:.0f} thousand rows per month")  # fmt: skip

    print("\n2. Near-real-time series, the last three days")
    recent = (now - timedelta(days=3)).strftime("%Y.%m.%d_%H:%M_TAI")
    nrt_keys = usable_keys(client, SERIES_NRT)
    nrt = _query(client, f"{SERIES_NRT}[][{recent}/3d@1h]", nrt_keys)
    if nrt is None:
        print("   no near-real-time records: a live forecast could not use SHARP from this series.")
    else:
        t = parse_trec(nrt["T_REC"])
        newest = t.max()
        print(f"   {len(nrt)} records, newest T_REC {newest:%Y-%m-%d %H:%M} UTC, "
              f"{(pd.Timestamp(now) - newest).total_seconds() / 60:.0f} minutes before now")  # fmt: skip
        if "DATE" in nrt:
            made = pd.to_datetime(
                nrt["DATE"].astype(str).str.replace(r"_(TAI|UTC)$", "", regex=True).str.replace("T", " "),
                errors="coerce", utc=True)  # fmt: skip
            lag = (made - t).dt.total_seconds() / 60
            lag = lag[np.isfinite(lag)]
            if len(lag):
                print(f"   processing lag DATE - T_REC: median {lag.median():.0f}, 90th percentile "
                      f"{lag.quantile(0.9):.0f}, max {lag.max():.0f} minutes")  # fmt: skip
                print("   The experiment assumes 180 minutes (--sharp-latency-min). If the 90th percentile above "
                      "is larger, rerun with that number, or the result is optimistic.")  # fmt: skip

    print("\n3. Which ages each series has (one day at each age, 6-hour cadence)")
    ages = (3, 7, 14, 21, 30, 45, 60, 90, 120, 180)
    have_def, have_nrt, overlap = [], [], None
    for age in ages:
        start = (now - timedelta(days=age + 1)).strftime("%Y.%m.%d_%H:%M_TAI")
        a = _query(client, f"{SERIES}[][{start}/1d@6h]", keys)
        b = _query(client, f"{SERIES_NRT}[][{start}/1d@6h]", nrt_keys)
        na, nb = (0 if x is None else len(x) for x in (a, b))
        print(f"   {age:4d} days ago:  definitive {na:4d} records,  near-real-time {nb:4d} records")
        if a is not None:
            have_def.append(age)
        if b is not None:
            have_nrt.append(age)
        if overlap is None and a is not None and b is not None:
            overlap = (age, a, b)
    if have_def:
        young = [x for x in ages if x < min(have_def)]
        print(f"   Definitive: present from {min(have_def)} days ago back"
              + (f"; not yet there at {', '.join(map(str, young))} days." if young else "."))  # fmt: skip
    if have_nrt:
        old = [x for x in ages if x > max(have_nrt)]
        print(f"   Near-real-time: present down to {max(have_nrt)} days ago"
              + (f"; already gone at {', '.join(map(str, old))} days." if old else "."))  # fmt: skip

    print("\n4. Near-real-time against definitive, same record")
    if overlap is None:
        print("   No probed age has both series. If the near-real-time records disappear before the definitive "
              "ones appear, the difference can only be measured by SAVING near-real-time records now and "
              "comparing once the definitive ones exist:")  # fmt: skip
        print("     uv run --extra sharp python scripts/sharp_fetch.py -c configs/noaa_all_chrono.yaml "
              "--series hmi.sharp_cea_720s_nrt --cache data/sharp_nrt --start <about 3 weeks ago> --end <today>")  # fmt: skip
        print("   The train/serve difference stays UNMEASURED until then.")
    else:
        age, a, b = overlap
        try:
            tab, n = compare_summaries(disk_summary(clean(a)), disk_summary(clean(b)))
        except ValueError as e:
            tab, n = None, 0
            print(
                f"   both series have records {age} days back but they could not be compared: {e}"
            )
        if n:
            print(f"   {age} days back, {n} hours in common (matched by hour, not by region: the two series "
                  "number their regions differently)")  # fmt: skip
            for col in ("m_usflux_sum", "m_totpot_sum", "m_n_all"):
                r = tab.loc[col]
                print(
                    f"   {col:14s} median relative difference {r['abs_median']:.1%}, bias {r['bias']:+.1%}"
                )
            print("   This is a handful of hours. For the comparison over months: fetch the near-real-time series "
                  "(scripts/sharp_fetch.py --series hmi.sharp_cea_720s_nrt --cache data/sharp_nrt ...) and run "
                  "scripts/sharp_compare_series.py data/sharp data/sharp_nrt")  # fmt: skip
        elif tab is None:
            pass
        else:
            print("   both series have records but no hour in common.")

    print("\nPaste this whole output back if anything above looks wrong.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
