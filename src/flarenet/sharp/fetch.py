"""Download SHARP keywords from JSOC (Stanford), one month per file, resumable.

Keyword queries need no account (only image export needs a registered e-mail). One query per month, one record per
active region per ``cadence`` (default 1 hour), about 25 numbers each, so eight years are a few hundred thousand rows.
A finished month is never fetched again; the most recent month is refreshed because JSOC adds records late.

    uv sync --extra sharp
    uv run python scripts/sharp_check.py          # a one-minute test of access, keywords and latency
    uv run python scripts/sharp_fetch.py -c configs/noaa_all_chrono.yaml
"""

from __future__ import annotations

import time
import warnings
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from flarenet.core.utils import get_logger

log = get_logger(__name__)

SERIES = "hmi.sharp_cea_720s"  # definitive record, one every 12 minutes per region (available some days after)
SERIES_NRT = (
    "hmi.sharp_cea_720s_nrt"  # near-real-time record, what a live forecast would have to use
)
# Prime keys first. Names as documented for the SHARP series (Bobra et al. 2014); a name a series does not have is
# skipped with a warning rather than failing the whole download.
KEYWORDS = (
    "T_REC", "HARPNUM", "NOAA_AR", "QUALITY", "DATE",
    "LAT_FWT", "LON_FWT",
    "USFLUX", "MEANGAM", "MEANGBT", "MEANGBZ", "MEANGBH", "MEANJZD", "TOTUSJZ", "MEANALP", "MEANJZH",
    "TOTUSJH", "ABSNJZH", "SAVNCPP", "MEANPOT", "TOTPOT", "MEANSHR", "SHRGT45", "R_VALUE", "AREA_ACR",
)  # fmt: skip
RECENT_DAYS = (
    14  # a month that ended less than this long ago may still be incomplete: fetch it again
)


def make_client():
    try:
        import drms
    except ImportError as e:  # pragma: no cover - depends on the machine
        raise SystemExit("The drms package is missing. Run:  uv sync --extra sharp") from e
    return drms.Client()


def parse_trec(s: pd.Series) -> pd.Series:
    """'2017.09.06_12:00:00_TAI' -> UTC timestamp. TAI is ahead of UTC by 37 s since 2017: ignored (0.6 minute).

    A column that is already a datetime (some drms versions convert it) is only made UTC; text that does not fit the
    JSOC format is tried with the general parser, and what still fails is NaT."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, utc=True)
    txt = (
        s.astype(str).str.replace(r"_(TAI|UTC)$", "", regex=True).str.replace("_", " ", regex=False)
    )
    out = pd.to_datetime(txt, format="%Y.%m.%d %H:%M:%S", errors="coerce", utc=True)
    rest = out.isna()
    if rest.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "could not infer format": expected for the odd value
            out[rest] = pd.to_datetime(txt[rest], errors="coerce", utc=True)
    return out


def month_starts(start: date, end: date) -> list[date]:
    """First day of every month that overlaps [start, end]."""
    out, d = [], date(start.year, start.month, 1)
    while d <= end:
        out.append(d)
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return out


def month_days(first: date) -> int:
    nxt = date(first.year + (first.month == 12), first.month % 12 + 1, 1)
    return (nxt - first).days


def span_query(series: str, start: date, days: int, cadence: str = "1h") -> str:
    """All regions (empty HARPNUM bracket), ``days`` days from ``start``, one record per ``cadence``."""
    return f"{series}[][{start:%Y.%m.%d}_00:00_TAI/{days}d@{cadence}]"


def month_query(series: str, first: date, cadence: str = "1h") -> str:
    """The whole month starting ``first``."""
    return span_query(series, first, month_days(first), cadence)


def usable_keys(client, series: str, wanted=KEYWORDS) -> list[str]:
    """The wanted keywords the series really has (case-insensitive), in the wanted order."""
    have = {str(k).lower(): str(k) for k in client.keys(series)}
    keep = [have[k.lower()] for k in wanted if k.lower() in have]
    missing = [k for k in wanted if k.lower() not in have]
    if missing:
        log.warning("%s has no keyword(s) %s: skipped", series, ", ".join(missing))
    return keep


def _query_span(
    client, series, start: date, days: int, keys, cadence, retries, pause
) -> pd.DataFrame:
    """One query, retried with a growing pause when it raises. No records is an answer (empty frame), not an error."""
    q = span_query(series, start, days, cadence)
    err: Exception | None = None
    for attempt in range(retries):
        try:
            df = client.query(q, key=list(keys))
            if df is None:
                return pd.DataFrame()
            return df.rename(
                columns=lambda c: str(c).upper()
            )  # one spelling whatever the server returns
        except (
            Exception
        ) as e:  # JSOC drops connections, times out, runs out of memory: retry, then split
            err = e
            if attempt < retries - 1:
                wait = pause * 2**attempt
                log.warning("%s: %s; retrying in %.0f s", q, _short(e), wait)
                time.sleep(wait)
    raise RuntimeError(f"{q}: {_short(err)}")


def _short(e: Exception | None, n: int = 160) -> str:
    """JSOC puts the whole failed SQL statement in its error text; keep the first line."""
    text = " ".join(str(e).split())
    return text if len(text) <= n else text[:n] + "..."


def fetch_span(
    client, series, start: date, days: int, keys, cadence, retries, pause, min_days: int = 3
):
    """``days`` days from ``start``. A span the server cannot answer (out of memory, time-out) is cut in two and each
    half asked again, down to ``min_days``; above that size only two tries are made before cutting."""
    leaf = days <= min_days
    try:
        return _query_span(
            client, series, start, days, keys, cadence, retries if leaf else min(2, retries), pause
        )
    except RuntimeError as e:
        if leaf:
            raise
        half = days // 2
        log.warning(
            "%s: splitting %d days into %d + %d (%s)",
            series,
            days,
            half,
            days - half,
            _short(e, 80),
        )
        return pd.concat(
            [fetch_span(client, series, start, half, keys, cadence, retries, pause, min_days),
             fetch_span(client, series, start + timedelta(days=half), days - half, keys, cadence, retries, pause, min_days)],
            ignore_index=True,
        )  # fmt: skip


def fetch_month(
    client,
    series,
    first: date,
    keys,
    cadence="1h",
    retries=4,
    pause=5.0,
    chunk_days: int | None = None,
) -> pd.DataFrame:
    """One month of records. ``chunk_days`` asks for it in pieces of that many days (some JSOC tables run out of memory
    on a whole month); without it the whole month is asked for and cut up only if the server fails. A month with no
    record at all is an error: it is not written, and the next run tries it again."""
    days = month_days(first)
    step = min(chunk_days or days, days)
    parts = [
        fetch_span(
            client,
            series,
            first + timedelta(days=off),
            min(step, days - off),
            keys,
            cadence,
            retries,
            pause,
        )
        for off in range(0, days, step)
    ]
    df = (
        pd.concat([p for p in parts if len(p)], ignore_index=True)
        if any(len(p) for p in parts)
        else pd.DataFrame()
    )
    if df.empty:
        raise RuntimeError(f"{month_query(series, first, cadence)}: the query returned no records")
    return df


def cache_path(cache_dir: Path, series: str, first: date) -> Path:
    return Path(cache_dir) / f"{series}_{first:%Y_%m}.csv"


def download(
    cache_dir, start: date, end: date, series: str = SERIES, cadence: str = "1h", client=None,
    sleep: float = 1.0, today: date | None = None, pause: float = 5.0, chunk_days: int | None = None,
) -> dict:  # fmt: skip
    """Fetch every month of [start, end] that is not cached yet. Returns ``{"fetched", "cached", "failed"}`` (lists of
    month start dates); failed months are not written, so running again retries exactly those."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    today = today or date.today()
    client = client or make_client()
    keys = usable_keys(client, series)
    if not {"T_REC", "HARPNUM"} <= set(keys):
        raise RuntimeError(f"{series} lacks T_REC/HARPNUM: wrong series name?")
    out: dict[str, list[date]] = {"fetched": [], "cached": [], "failed": []}
    for first in month_starts(start, end):
        path = cache_path(cache_dir, series, first)
        last = first + timedelta(days=month_days(first) - 1)
        settled = (today - last).days > RECENT_DAYS
        if path.exists() and settled:
            out["cached"].append(first)
            continue
        try:
            df = fetch_month(
                client, series, first, keys, cadence, pause=pause, chunk_days=chunk_days
            )
        except Exception as e:
            log.error("%s %s: %s", series, first.strftime("%Y-%m"), e)
            out["failed"].append(first)
            continue
        tmp = path.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(path)
        out["fetched"].append(first)
        log.info("%s %s: %d records", series, first.strftime("%Y-%m"), len(df))
        time.sleep(sleep)
    return out
