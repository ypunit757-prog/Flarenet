# SHARP experiment: does magnetic-field data improve the 6-hour forecast?

**Status: an experiment, run once on 2026-12-26: no gain found, nothing adopted (see "Result"). Not part of the live forecast.** Nothing in `models/` or the live pipeline reads any of this.

## Why this and not something else

The live 6-hour forecast sees only GOES X-ray flux. Its own explanation (`models/explain_global.json`) shows it mostly
reads recent X-ray activity: the 4-hour average flux in the network, background activity over 1 to 3 days in the tree
model. It has no information about the magnetic state of the active regions, which is what physically stores the energy
a flare releases. The measured negative results of this project point the same way: sunspot-region text (SRS) features
did not help the daily model, and a different network architecture changes how the same X-ray information is read, not
what information there is.

Region-level flare forecasting in the literature is built on SHARP keywords (the HMI Active Region Patch parameters:
total unsigned flux, free energy, current helicity, shear, R value). One study of these features (Domijan et al., 2019) concludes
that more complex models are not required. SHARP is the one source with a plausible gain that this project has not yet tried.

## What the code does

1. `scripts/sharp_check.py`: one minute. Can the machine query JSOC, which keywords exist, how old is a near-real-time
   record when it appears (`DATE - T_REC`), and do the near-real-time and definitive series agree where both exist.
2. `scripts/sharp_fetch.py`: one file per month of hourly keyword records for all regions, 2017-03 to 2026-09
   (the dates of the config). Resumable.
3. `src/flarenet/sharp/features.py`: per forecast time, summarise the visible disk (regions within 70 degrees of the
   central meridian): number of regions, total and largest flux, free energy, shear, R value, area, and the change of
   flux, energy and R value over 24 hours. A forecast issued at time t sees only records stamped at least
   `--sharp-latency-min` (default 180) earlier; a gap gives missing values, never an old value shown as new.
4. `scripts/gbm_6h.py --sharp CACHE`: the same tree model and stacking as the live stack, plus those columns. The
   network checkpoint is the live one and is not touched. `--install` is refused with `--sharp`.
5. `scripts/compare_stacks.py CURRENT CANDIDATE`: paired block bootstrap of the final forecasts on the same windows.

## The decision rule (fixed before looking at any result)

Adopt only if, on `goes18_test`, the interval of AUC(candidate) - AUC(current) lies entirely above zero **and** the Brier
interval's upper end is at most zero. The later part of GOES-16 is a consistency check: a GOES-18 gain that is a clear
loss there is not trusted. If the interval includes zero the answer is "no gain" and it is reported as such.

## What can go wrong, and what is not known

- **Train/serve skew.** Training uses the definitive series; a live forecast could only use the near-real-time series.
  `sharp_check.py` measures their agreement where both exist. If they differ, a measured gain would not carry over.
- **Latency is an assumption** (180 minutes) until `sharp_check.py` shows the real 90th percentile.
- **Live availability.** A live forecast needs the near-real-time series to be reachable from GitHub Actions at issue
  time. Not tested. A live use would also need a new frozen model, which restarts the forward test.
- **GOES-18 has already decided one adopt/reject choice.** Each further candidate scored there raises the chance of a
  lucky win. The clean test is the data after 2026-09-30 (the forward log), which this experiment has not seen.
- **No quality-flag filtering** of SHARP records beyond what the series itself provides.
- The JSOC download code was tested only against a fake client (JSOC is not reachable from where it was written).

## Result (one run, 2026-12-26)

`scripts/gbm_6h.py --live-compatible --sharp data/sharp` against the live stack, then `scripts/compare_stacks.py`.

| dataset | metric | live stack | with SHARP | difference | 95 % interval |
|---|---|---|---|---|---|
| goes18_test (decision), 12,668 windows, 1,646 followed by M/X | AUC | 0.831 | 0.828 | -0.0029 | -0.0100 to +0.0038 |
| | Brier | 0.086 | 0.087 | +0.0006 | -0.0006 to +0.0021 |
| | TSS | 0.489 | 0.498 | +0.0088 | -0.0096 to +0.0249 |
| later GOES-16 (check), 6,878 windows | AUC | 0.759 | 0.758 | -0.0004 | -0.0079 to +0.0069 |
| | TSS | 0.315 | 0.331 | +0.0161 | -0.0055 to +0.0398 |

Verdict on both: **no established difference**. Nothing is adopted and the live stack is unchanged. If these
disk-summary magnetic features carry extra information in this setup, it is smaller than about 0.004 AUC on GOES-18
(the upper end of the interval).

Near-real-time against definitive (`scripts/sharp_compare_series.py`, July to September 2026, 2,068 hours): the
rankings agree (rank correlation 0.92 to 0.99 for most features) but the levels do not: total flux +13 %, largest
current +23 %, helicity +10 %, free energy +6 %, region count -22 %. This is moot while there is no gain; with a gain it
would have needed rescaling or retraining on near-real-time data.

### What this run cannot exclude

- 22 % of the 53,200 training windows had no SHARP record in the preceding 6 hours (most likely the spotless stretches
  of 2018 to 2020, a few hundred records a month against 720 hours; not checked). The trees treat that as missing; the
  tree model's logistic-regression branch fills it with the median. Validation, test and GOES-18 windows all have records.
- The training period (2017 to roughly mid-2023) is mostly low to rising activity, the test period is near maximum, and
  a tree cannot extrapolate beyond the values it saw.
- Summaries over the whole visible disk only: no region-by-region model and no magnetogram images.
- One configuration, deliberately not tuned: each further variant scored on GOES-18 would raise the chance of a lucky win.
