# What other flare-forecasting systems use, and where FlareNet stands against it (checked 2027-01-01)

Every statement about another system was re-read against the linked source on 2027-01-01; where a source did not say,
this page says so. "Status" is what this project has actually done, with the document that records it.

## Data and technology of operational and research systems

| System | Inputs | Method | Source |
|---|---|---|---|
| NOAA SWPC (official US forecast) | Each sunspot region's class; the comparison paper names no magnetogram or instrument input | Climatological flare rate for the region's class (McIntosh 1990 rates), adjusted by the forecaster for the region's evolution, flaring trend and experience; region probabilities combined into a full-disk forecast. A 3-day forecast is issued at 00:30 and 12:30 UT | [Leka et al. 2019, A.12](https://arxiv.org/abs/1907.02905), [Camporeale and Berger 2025](https://arxiv.org/abs/2508.01114) |
| Met Office MOSWOC | McIntosh class of each region | Historical flare rate per class, Poisson statistics (Gallagher et al. 2002), the forecaster may edit. Human-edited M-class forecasts beat the raw model (ROC area 0.92 against 0.83, Brier 0.060 against 0.090 in the paper's table); the advantage did not carry to days 2 to 4 | [arXiv 1703.06754](https://arxiv.org/abs/1703.06754) |
| SIDC (Royal Observatory of Belgium) | McIntosh-class flaring probabilities and flare histories, SDO/HMI magnetogram movies, SDO/AIA movies, STEREO/EUVI movies | Forecaster on duty issues a probabilistic forecast each day, nominal issue time 12:30 UT | [Leka et al. 2019, A.13](https://arxiv.org/abs/1907.02905) |
| ASSA (Korea) | SDO/HMI magnetograms and continuum images; McIntosh and Mount Wilson classes assigned automatically | Flare rate per McIntosh class from GOES 1996 to 2011, Poisson statistics per region, full-disk probability 1 - prod(1 - p_region); native window 12 h | [arXiv 1504.04571](https://arxiv.org/abs/1504.04571) |
| MAG4 (NASA MSFC) | HMI line-of-sight or vector magnetograms; free-energy proxies per region (field gradient across the neutral line, shear angle across it, others); versions with and without flare history | Proxies mapped to historically derived event rates with Poisson statistics, next 24 h. CCMC: line-of-sight results accurate to 30 degrees from disk centre, vector results to 45-60 degrees; in the 2019 comparison the vector versions used data only to 30 degrees | [CCMC](https://ccmc.gsfc.nasa.gov/models/MAG4~v20190904), [Leka et al. 2019, A.7](https://arxiv.org/abs/1907.02905) |
| DAFFS (NWRA) | Mainly quantitative analysis of SDO/HMI vector field data | The comparison paper gives no further method detail | [Leka et al. 2019, A.6](https://arxiv.org/abs/1907.02905) |
| Deep Flare Net (NICT Tokyo) | HMI line-of-sight and vector magnetograms, AIA 1600 and 131 Angstrom images, GOES X-ray; coronal brightening at 131 Angstrom and X-ray and 131 Angstrom intensity 1 and 2 h earlier; 79 features per active region | Deep neural network, probability of a flare in the next 24 h in each active region. Operating since January 2019, run every 6 h. Operational forecasts January 2019 to June 2020: TSS 0.70 for C-class and larger at a 50 % threshold, with very few M-class flares in that period | [DeFN](https://arxiv.org/abs/1805.03421), [operational paper](https://arxiv.org/abs/2112.00977) |
| FLARECAST (EU) | 171 active-region properties, mainly from SDO/HMI | The paper finds that most properties overlap and are highly redundant for flare prediction | [arXiv 1906.12094](https://arxiv.org/abs/1906.12094) |
| Moirai2 on GOES (research) | GOES XRS-B (0.1-0.8 nm) 1-minute science-quality fluxes, satellites 08 to 18: the log flux ratio and a binary flare-history channel, 24 h windows | Time-series foundation model. Label: a flare occurred in the 24 h after the window; main task M+ against none. Abstract: TSS about 0.74, against 0.60-0.65 for its image and video models | [arXiv 2510.23400](https://arxiv.org/abs/2510.23400) |

## Each input, against what FlareNet has done

| Input or technique | Used by | FlareNet status |
|---|---|---|
| GOES X-ray history | SIDC and MAG4 (F versions) as flare history; DeFN and Moirai2 use the X-ray signal itself | **Used.** The only input of the live 6-hour stack (90-minute raw window and three days of engineered history). |
| Region flare history | SIDC, MAG4 (F versions), SWPC (flaring trends) | **Tested, no established gain** inside the region-level challenger (`IMPROVING_FURTHER.md`). |
| McIntosh class (ASSA also Mount Wilson class) and magnetic class of each region | SWPC, MOSWOC, SIDC, ASSA | **Tested, no gain.** Daily NOAA sunspot-region summary: AUC -0.003 [-0.009, +0.001] against flux only (`DAILY_VS_NOAA.md`); also no gain for the 6-hour model. |
| HMI magnetic parameters (free energy, shear, gradients, current) | MAG4, DAFFS, FLARECAST, DeFN | **Tested, no established gain.** SHARP disk summaries -0.003 AUC; per-region model +0.0025 [-0.0021, +0.0071] on GOES-18. |
| Longer training history | DeFN trained on 2010-2015, ASSA's rates use GOES 1996-2011 | **Tested, no established gain.** GOES-15 added 2.3 times the M/X flares: +0.0001 [-0.0060, +0.0060]. |
| Probabilities that match observed frequencies | (NOAA's do not, per the paper below) | **Used.** Platt calibration; stack calibration error 0.010 on GOES-18. |
| Several models together | an ensemble of forecasts ([arXiv 1504.04571](https://arxiv.org/abs/1504.04571)) | **Used in part:** network plus gradient-boosted trees, stacked on validation. |
| AIA 131 and 1600 Angstrom brightening | DeFN | **Not tested.** The largest input of an operating system that this project does not have. Needs a feasibility probe first (data volume, access, alignment); no cost or gain is known. |
| Magnetogram image patches into a network | many research models | **Not tested.** A different project in size (`IMPROVING_FURTHER.md`). |
| STEREO far-side and limb movies | SIDC (by eye) | **Not tested, not reproducible here.** |
| Forecaster judgment | SWPC, MOSWOC, SIDC | **Not reproducible.** Averaging FlareNet's daily forecast with NOAA's beat NOAA but not FlareNet (`DAILY_VS_NOAA.md`). |

Reading: every input that was reachable and cheap has been tried and added nothing established on top of the X-ray record.
What is left is data of another kind (images). That is a statement about what was tried, not proof that images would not help.

## Weaknesses reported for existing systems, and what is known about FlareNet on each

| Reported weakness | Source | FlareNet |
|---|---|---|
| NOAA's flare forecast is poorly calibrated and gives excessive false alarms; it identifies true all-clear days badly (the paper reports precision 0.21, FAR 0.79, for a daily forecast and its own flare definition) and is poor at the first flare after extended quiet periods; it did not outperform persistence or climatology over 1998-2024 | [Camporeale and Berger 2025](https://arxiv.org/abs/2508.01114) | Calibrated overall (stack calibration error 0.010 on GOES-18). **By situation: measured by `scripts/regime_audit.py`; run it before claiming anything.** |
| Forecasts are issued twice a day (SWPC, every 12 hours) or once a day (SIDC) | sources above | FlareNet re-forecasts every 30 minutes from the live GOES feed. |
| Depend on a person (SWPC, MOSWOC, SIDC) or on an image pipeline (DeFN downloads SDO images from JSOC) | sources above | One lightweight public feed; stale or invalid data is refused, not forecast. The code and the frozen model are open and reproducible. |
| Skill "has never been comprehensively verified" (NOAA's forecast, per the paper) | [Camporeale and Berger 2025](https://arxiv.org/abs/2508.01114) | Chronological split, a different test satellite, paired block-bootstrap intervals on every comparison, five documented null results, a forward test running. |
| Magnetogram methods lose accuracy away from disk centre (MAG4: 30 degrees for line-of-sight input, 45-60 for vector input, per CCMC) | [CCMC](https://ccmc.gsfc.nasa.gov/models/MAG4~v20190904) | **Not measured.** An X-ray forecast has no projection problem, but it also does not know which region will flare. The flare report this project reads carries no flare location; the 71 % of M/X flares linked to a SHARP record could be split by their region's longitude. Not done, so no claim is made. |

## The regime audit

`scripts/regime_audit.py` puts every 6-hour forecast time into one of four situations from flares that had already peaked
(an M/X flare in the last 6 h; 6 to 24 h ago; only C flares in the last 24 h; nothing at C or above) and scores the live stack
inside each: whether its probabilities match what happened, whether it ranks flare windows above the rest, and how often
an all-clear (forecast below the alert threshold) was followed by an M/X flare. It trains nothing and writes only
`runs/goes_all_chrono_gbm_live/regimes/`. The rules for reading are fixed in `src/flarenet/gbm6h/regimes.py`. Its numbers are
for 6-hour windows against this project's flare labels; NOAA's published figures are for whole days against NOAA's own flare
list, so the audit is not a comparison with NOAA.

```bash
uv run python scripts/regime_audit.py -c configs/noaa_all_chrono.yaml
```

### Result of the first real run (2027-01-01)

Alert threshold 0.184 (from validation). Windows are 6 hours; intervals are 95 % (72-hour blocks). Copied from the run on the Mac.

GOES-18 (12,668 windows, 1,646 followed by an M/X flare):

| situation | windows | flare windows (share) | flare rate / mean forecast % | observed / forecast | AUC | alerted % | POD | all-clear followed by an M/X flare % |
|---|---|---|---|---|---|---|---|---|
| M/X flare in the last 6 h | 1,779 | 720 (44 %) | 40.5 / 37.5 | 1.08 [0.95, 1.19] | 0.774 [0.706, 0.832] | 80.8 | 0.95 [0.92, 0.97] | 10.3 [5.5, 15.9] |
| M/X flare 6 to 24 h ago | 2,337 | 470 (29 %) | 20.1 / 18.3 | 1.10 [0.87, 1.32] | 0.704 [0.639, 0.758] | 40.4 | 0.63 [0.51, 0.73] | 12.4 [9.0, 16.2] |
| C flare in the last 24 h, no M/X | 7,962 | 456 (28 %) | 5.7 / 7.2 | 0.80 [0.62, 0.98] | 0.716 [0.659, 0.769] | 4.1 | 0.16 [0.08, 0.24] | 5.0 [3.8, 6.4] |
| nothing at C or above in 24 h | 590 | 0 | 0.0 / 1.3 | too few | too few | 0.0 | too few | too few |
| all windows | 12,668 | 1,646 | 13.0 / 13.2 | 0.98 [0.87, 1.08] | 0.831 [0.793, 0.862] | 21.4 | 0.64 [0.55, 0.71] | 6.0 [4.7, 7.3] |

Later GOES-16 period (6,878 windows, 2,257 followed by an M/X flare):

| situation | windows | flare windows (share) | flare rate / mean forecast % | observed / forecast | AUC | alerted % | POD | all-clear followed by an M/X flare % |
|---|---|---|---|---|---|---|---|---|
| M/X flare in the last 6 h | 2,448 | 1,223 (54 %) | 50.0 / 48.2 | 1.04 [0.94, 1.12] | 0.711 [0.655, 0.762] | 95.6 | 0.99 [0.97, 1.00] | 16.7 [3.1, 33.7] |
| M/X flare 6 to 24 h ago | 2,229 | 717 (32 %) | 32.2 / 29.5 | 1.09 [0.95, 1.22] | 0.692 [0.632, 0.745] | 74.0 | 0.88 [0.82, 0.94] | 14.3 [8.3, 21.0] |
| C flare in the last 24 h, no M/X | 2,184 | 317 (14 %) | 14.5 / 14.8 | 0.98 [0.75, 1.26] | 0.622 [0.544, 0.702] | 25.8 | 0.43 [0.31, 0.55] | 11.2 [8.0, 15.7] |
| nothing at C or above in 24 h | 17 | 0 | 0.0 / 17.0 | too few | too few | 47.1 | too few | too few |
| all windows | 6,878 | 2,257 | 32.8 / 31.5 | 1.04 [0.96, 1.12] | 0.759 [0.719, 0.793] | 66.3 | 0.87 [0.83, 0.91] | 12.2 [9.1, 15.5] |

(In the run's own printout the two empty rows show "0.00 [0.00, 0.00]"-style cells; that was a rendering flaw, now fixed to "too few".)
False-alarm ratio at the threshold ran from 0.49 to 0.78 across the situations that have flares, against 0.61 and 0.57 overall.

Reading, by the rules fixed in `regimes.py`:

- **Probabilities are believable wherever there are many flares.** In five of the six readings the interval of observed over
  forecast contains 1. The exception is a mild over-forecast after C flares only on GOES-18 (0.80, interval 0.62 to 0.98; the
  upper end is barely below 1), not seen on GOES-16 (0.98 [0.75, 1.26]). With six such intervals, one borderline miss is
  about what chance alone gives in a quarter of audits, so it is a note, not a finding.
- **Inside a situation the ranking is modest.** AUC is 0.70 to 0.77 on GOES-18 and 0.62 to 0.71 on GOES-16, against 0.831 and
  0.759 over all windows. Part of the headline AUC comes from telling situations apart (a recent big flare means more risk),
  which is close to persistence. This fits the earlier result that a one-line persistence rule reaches 0.790 on GOES-18.
- **The weak spot is the Sun that has only produced C flares.** On GOES-18 that situation holds 28 % of the flare windows
  (456 of 1,646); the stack alerts 4.1 % of its windows and catches 16 % of the flares (POD 0.16 [0.08, 0.24]; on GOES-16
  0.43 [0.31, 0.55]). An all-clear there was followed by an M/X flare in 5.0 % of windows against 5.7 % for all windows of
  the situation: at this threshold it is almost no safer than not forecasting. The probabilities still rank these windows
  (AUC 0.716), so the single alert threshold, fixed for overall skill, sits above nearly everything in a situation whose flare
  rate is 5.7 %. A threshold for this situation would trade missed flares for false alarms; that trade was not tested.
- **After a recent M/X flare an all-clear is informative but not safe.** It cut the flare rate from 40.5 % to 10.3 % (GOES-18,
  last 6 h) and from 20.1 % to 12.4 % (6 to 24 h); on GOES-16 from 50.0 % to 16.7 % and from 32.2 % to 14.3 %. One in ten
  or more such all-clears was still followed by an M/X flare.
- **The quiet Sun could not be tested.** The test periods are near solar maximum: 590 windows on GOES-18 (4.7 %) and 17 on
  GOES-16 had no C-class flare in the previous 24 hours, and none was followed by an M/X flare. The stack gave them a mean
  1.3 % and raised no alert, which is the right behaviour, but nothing here shows how it would handle a flare out of a quiet
  Sun. The forward test, as cycle 25 declines, will have more such windows.
- **Most of these flares come from regions that already flared.** 72 % of the GOES-18 flare windows follow an M/X flare from
  the last 24 hours.
- **No comparison with NOAA follows from this.** NOAA's published figures (precision 0.21 and FAR 0.79 for true all-clear days)
  are for whole days and NOAA's own flare definition; these are 6-hour windows against this project's labels.

Nothing here changes the live model. It is a limitation to state: after only C-class activity the alerts catch few of the
M/X flares that follow, and the all-clear means little there.

### The same audit on the region-level challenger (run 2027-01-01)

The region-level model (`runs/goes_all_chrono_region`, alert threshold 0.176 against 0.184 for the live stack) was audited the
same way, to see whether magnetic data helps where the live stack is weakest: the Sun that has only produced C flares. That
situation was picked after seeing the live result, so a gain there would have been a hypothesis, not a finding. There is none.
This audit compares point estimates side by side; the paired comparison with intervals stays `scripts/compare_stacks.py`.

After C flares only, live stack against region candidate:

| | GOES-18 live | GOES-18 region | GOES-16 live | GOES-16 region |
|---|---|---|---|---|
| AUC | 0.716 [0.659, 0.769] | 0.716 [0.660, 0.772] | 0.622 [0.544, 0.702] | 0.635 [0.562, 0.707] |
| observed / forecast | 0.80 [0.62, 0.98] | 0.81 [0.63, 1.00] | 0.98 [0.75, 1.26] | 1.05 [0.80, 1.34] |
| windows alerted % | 4.1 | 4.7 | 25.8 | 24.7 |
| POD | 0.16 [0.08, 0.24] | 0.17 [0.10, 0.26] | 0.43 [0.31, 0.55] | 0.41 [0.31, 0.53] |
| all-clear followed by an M/X flare % | 5.0 [3.8, 6.4] | 5.0 [3.7, 6.3] | 11.2 [8.0, 15.7] | 11.3 [7.9, 15.7] |

Over all windows the AUC is 0.831 against 0.834 on GOES-18 and 0.759 against 0.760 on GOES-16, the same small shifts as in
the paired comparison (no established difference). In the other situations the two stacks read alike as well; the higher POD
of the region candidate after an M/X flare 6 to 24 h earlier on GOES-18 (0.70 against 0.63) comes with a lower threshold
(0.176 against 0.184) and the same AUC (0.706 against 0.704), so it is the alert level, not better ranking.

Reading: magnetic region data did not help in the situation where it was most expected to. The live stack stays. The
weakness after C-only activity shows in both stacks tried here, so it is not specific to the tree stack.

The website was checked for wording that would turn "no alert" into an all-clear (`all clear`, `safe`, `quiet Sun` in
`frontend/src` and `backend`): none found. Keep it that way, because after C-only activity a missing alert is almost no
safer than not forecasting (table above, GOES-18: 5.0 % against 5.7 %).


### Other public data not used so far (checked 2027-01-02)

Three public archives hold data taken on the same Sun as the GOES X-ray channels. What the documentation says, and what is
still unknown:

| data | what it is | where | what the documentation says |
|---|---|---|---|
| GOES-R EUVS, level 2, 1-minute averages | full-disk irradiance in a few EUV/FUV lines, the Mg II index, modelled spectrum | NCEI / NGDC, NetCDF, yearly files per satellite (`.../goesNN/l2/data/euvs-l2-avg1m_science/`) | lines include He II 25.6 and 30.4 nm (transition region) and Fe XV 28.4 nm (corona); built from 30 s L1b data; the catalogue lists seven EUV/FUV lines and the Mg II index |
| SDO/AIA synoptic | full-disk EUV images reduced to 1024 x 1024 (2.4 arcsec pixels), one file per wavelength | JSOC, FITS, `https://jsoc1.stanford.edu/data/aia/synoptic/` | 2-minute cadence; definitive files about 7 days after observation; a near-real-time copy at 3-minute cadence with 15 to 20 min latency in `synoptic/nrt` |
| GOES-R SUVI, level 2 composite images | full-disk EUV images, 1280 x 1280 (2.5 arcsec pixels), six wavelengths (94, 131, 171, 195, 284, 304 A) | NCEI / NGDC, FITS | level-2 cadence 4 min; SUVI date range 2018-05-05 to now (NCEI's SUVI guide for AIA users) |

What the search found about their use for flare prediction, and what it did not:

* Deep Flare Net (operational at NICT) takes AIA 1600 and 131 A data among its inputs (table above), and Nishizuka et al. (2017),
  the model it grew from, listed UV brightening among its features. The 2025 full-disk deep-learning paper of Francisco et al.
  (ApJ 985, 108) states in its abstract that models combining AIA EUV images as inputs show improved performance. What was not
  read: the horizon, the baseline and the size of that gain.
* A 2023 Space Weather Workshop abstract (Johns Hopkins APL) proposes GOES EUVS transition-region irradiance as an early
  indication of flare onset: a concept with preliminary data, not a result. The "hot onset precursor" work (arXiv 2509.05234)
  uses full-disk irradiance to nowcast the size and time of a flare that has begun; that is a different task from forecasting
  6 h ahead.
* No study was found in which full-disk EUVS irradiance improves a 6 h M/X forecast. "None found" is not "none exists".

What is known about this project: five different changes (SHARP disk summaries, a daily sunspot-region summary, a more recent
training split, a per-region magnetic model, GOES-15 more history) gave no established gain on the GOES-18 test, so the prior
for a sixth input is low. Full-disk irradiance also has a structural problem: during flares it mostly repeats the X-ray flux the
model already has, so it can only help through what it shows BEFORE the X-ray flux moves. Images (AIA, SUVI) keep the position of
the brightening, so they can in principle show which region is heating, at a much higher cost: disk, download time, and a
live-data path (AIA's definitive files lag 7 days, the near-real-time copy differs).

`scripts/data_options_check.py` (no training, writes only `runs/data_options_check/`) reads the three archives from the Mac and
says which years and satellites EUVS has, lists the variables, measures on one flare-rich week how each EUVS line moves around
M/X flare peaks (its rise around the peaks against the rise at random quiet times, with a binomial p-value, and its rank
correlation with the X-ray flux), counts from inside the yearly files how many days of the GOES-18 test period really hold data,
downloads and reads one AIA image, and lists SUVI's folder and file size, with the disk and time each would need for the whole
period. It measures availability and flare response, not forecast skill. A challenger built on any of it would be the fifth
candidate scored on GOES-18, so `scripts/compare_stacks.py` would use alpha 0.05 / 5 = 0.01, and `models/` stays untouched.

### First real run of the probe (2027-01-02), and what it got wrong

What the archives showed (from the Mac):

* EUVS listing: GOES-16 yearly files named 2017 to 2025 (10 files), GOES-17 2018 to 2023 (7), GOES-18 2022 to 2026 (6, yearly
  2022 to 2026). By file name that covers 100 % of both the training period and the GOES-18 test period. That is only by name:
  a file named `y2026` on 2027-01-02 may stop before 2026-09-30. It was not read in that run.
* The 2024 GOES-18 file (`..._g18_y2024_v1-0-7.nc`, 40 MB, 78 s to download) has 527,040 one-minute rows and these lines:
  `irr_256`, `irr_284`, `irr_304`, `irr_1175`, `irr_1216`, `irr_1335`, `irr_1405` (W/m2, 25.6 to 140.5 nm), `MgII_EXIS`,
  `MgII_standard`, 1-nm band versions of 28.4, 30.4 and 121.6 nm, a `_flag`, `_flag_excluded` and `_num` variable per line, and a
  23-bin modelled spectrum. What the flag values mean is in the EUVS readme; the probe now counts them and does not apply them.
* AIA: the request for `.../synoptic/2024/` returned HTTP 404, although the folder hierarchy is the documented one (year, month,
  day, `H<hh>00`, `AIA<YYYYMMDD>_<HHMM>_<wavelength>.fits`, per sunpy's `AIASynopsisClient`). The probe had relied on listing every
  level.
* SUVI: the root listing of `suvi-l2-ci131/` parsed as empty, so the layout is still unknown.

What was wrong in the probe, and is fixed in update 49:

* The variable filter looked for "irradiance", "Mg" or "index" and the EUVS lines are called `irr_*`: only the two Mg II indices
  were compared (rank correlation +0.25 with the X-ray flux on 2024-05-08 to 05-14, both). The seven lines were not looked at.
* That week is not quiet-versus-flare: 4,279 of 9,906 matched minutes were at M/X level and the quiet contrast had no minutes
  (as far as the empty columns show, none below 1e-6). The measure now uses the peaks of the flares and random times away from
  them, which works however active the week is.
* Coverage is now also read from inside the yearly files of 2025 and 2026, not only from their names.
* AIA goes straight to the documented hour folder and, if that cannot be listed, to the documented file name; when a listing
  is empty or a folder is missing the probe prints what the server returned.

No conclusion about EUVS, AIA or SUVI can be drawn from that first run.

### Second real run of the probe (2027-01-02, update 49)

EUVS worked from end to end; AIA and SUVI still did not.

**Coverage, read from inside the files.** The 2025 and 2026 GOES-18 yearly files (the test period, 2025-04-08 to 2026-09-30)
were downloaded (about 100 s for the 2026 file) and opened. All 541 of 541 test days have at least half their minutes valid for
`irr_304` (finite, positive, flags not applied); the last day with data is 2026-09-30. The monthly valid share is 96 to 99 %
(96 % in the equinox months 2025-09, 2026-03 and 2026-09). GOES-16 files (the training period) were only checked by name: what
they hold, in particular for early 2017, has not been read. The fetch step of the challenger reads them.

**Flags.** In the sample week every line had flag 0 for 98.3 % of minutes and flag 4 for 1.7 %. What 4 means is in the EUVS
readme and has not been read here. It is not flares (at least 43 % of that week's minutes were in flares). The challenger treats
flagged minutes as missing, and its fetch table says how many flagged minutes still carried a value.

**Response to flares, 2024-05-08 to 05-14** (66 M/X peaks in the X-ray flux, 64 with EUV data, 9,906 matched minutes). "Flare" is
the median rise of the line around a peak, "control p90" the 90th percentile of the same rise at random times away from flares,
"above" the share of peaks whose rise beat the control p90 (10 % if the line does not react), "rank" the rank correlation with
the X-ray flux over all matched minutes.

| line | flare | control p90 | above | rank | reading |
|---|---|---|---|---|---|
| He II 30.4 nm (`irr_304`) | 2.3 % | 1.3 % | 67 % | +0.63 | rises |
| 117.5 nm (`irr_1175`) | 5.9 % | 3.9 % | 70 % | +0.46 | rises |
| 133.5 nm (`irr_1335`) | 3.6 % | 2.3 % | 70 % | +0.57 | rises |
| 140.5 nm (`irr_1405`) | 7.3 % | 3.7 % | 70 % | +0.43 | rises |
| Fe XV 28.4 nm (`irr_284`) | 1.3 % | 1.7 % | 42 % | +0.18 | small rise, within the quiet-time spread |
| He II 25.6 nm (`irr_256`) | 1.2 % | 1.3 % | 48 % | +0.30 | small rise, within the quiet-time spread |
| Ly-alpha 121.6 nm (`irr_1216`) | 0.6 % | 0.7 % | 42 % | +0.24 | small rise, within the quiet-time spread |
| Mg II (`MgII_EXIS`, `MgII_standard`) | 0.1 to 0.3 % | 0.1 to 0.4 % | 39 to 41 % | +0.25 | small rise, within the quiet-time spread |

All binomial p-values are below 0.0001. The probe's first wording called the last four rows "a weak, uncertain response". That
was wrong: they are statistically clear (well above the 10 % expected by chance) but small next to the normal wobble of the
line, and update 50 words them that way.

How to read it, and how not to:

* The He II 30.4 nm line and the far-UV lines (117.5, 133.5, 140.5 nm) react to the large flares of that week, and with rank
  correlations of 0.43 to 0.63 they are partly related to the X-ray flux, not copies of it.
* That is a *concurrent* response. It says the lines carry flare information. It does not say they carry information about a flare
  that has not happened yet, which is what a 6 h forecast needs, and nothing here measures that.
* It comes from one week, the extreme storm week of May 2024. Lines that respond to X-class flares may not respond to C-class
  ones, and the quiet Sun was not in the sample.
* No study was found in which full-disk EUVS irradiance improves a 6 h M/X forecast. "None found" is not "none exists". A
  JHUAPL abstract proposes EUVS as an early flare-onset indicator; that is a concept, not a result.

**AIA (JSOC synoptic).** The top folder `https://jsoc1.stanford.edu/data/aia/synoptic/` is listable (an nginx index with year
folders from 2010), but the hour folder `.../2024/05/10/H1200/` and the documented file `AIA20240510_1200_0131.fits` both gave
HTTP 404, and so did `.../synoptic/2024/` in the first run although the top listing names it. So either recent years are not
served at that path, or the server does not accept these requests from that machine. The probe now lists the year folders, tries
the newest three, follows the newest folders down, and says whether 2025 and 2026 are named at all. Until that is answered, AIA
is not a usable option, and no disk or time estimate for it means anything.

**SUVI (NCEI).** The documented `suvi-l2-ci131/` folder returns a web-app page (about 1.1 kB of HTML from the space-weather
portal) with no links, not a listing. SUVI shows the same Sun as AIA, so it is not pursued.

### The EUVS challenger (update 50)

The one new data source that is both reachable and cheap (about 11 yearly files of about 40 MB, roughly 450 MB in total) is EUVS,
so it is tried as a challenger. It changes nothing in `models/`.

**Features** (`src/flarenet/euvs/features.py`). For each of eight lines (`irr_256`, `irr_284`, `irr_304`, `irr_1175`, `irr_1216`,
`irr_1335`, `irr_1405`, `MgII_standard`), on the one-minute series in log10 units: `rel24` (the last 10-minute mean minus the
median of the previous 24 h), `d30` and `d180` (change of that mean over 30 and 180 minutes) and `max90` (largest value in the
last 90 minutes minus the 24 h median), 32 columns in all. They are relative on purpose: GOES-16 (training) and GOES-18 (test)
have different calibrations, and an absolute level would let the trees learn the instrument. A test checks that a change of
scale by a factor of 7 changes none of the features. Only the minute 10 minutes before each forecast time and earlier minutes are
used (a test rewrites the future and checks nothing earlier changes); a gap gives a missing value, never an old one. The window
tolerances are 3 of 10 minutes for the mean, 720 of 1,440 for the median and 30 of 90 for the maximum.

**How it is run.** `scripts/try_euvs.sh` runs three steps, each skipped when its result file is already there: (1) fetch the yearly
files (`scripts/euvs_fetch.py`; the two GOES-18 files already on the Mac are copied, not downloaded again) and print per satellite
and year how many minutes, how many valid, first and last day, which lines are missing and how many flagged minutes had a value;
(2) rebuild the live stack with the EUVS features added (`scripts/gbm_6h.py --live-compatible --euvs runs/euvs_cache`, same network
checkpoint, trees and stack refitted on the training and validation windows only) into `runs/goes_all_chrono_gbm_live_euvs`;
(3) `scripts/compare_stacks.py runs/goes_all_chrono_gbm_live runs/goes_all_chrono_gbm_live_euvs --alpha 0.01`.

**The rule, fixed before the result is known.** It is the paired 72 h block bootstrap of `compare_stacks.py`: the challenger
counts as better only if the interval of the AUC difference on the GOES-18 test windows lies entirely above 0 and the upper end
of the Brier difference is at most 0. This is the fifth candidate scored on that test set, so alpha is 0.05 / 5 = 0.01. Four
earlier candidates showed no established gain (SHARP disk summaries, a more recent training split, region-level magnetic
features, more GOES-15 history), which is the reason to expect a small or null result here too. `--install` is refused with
`--euvs`: the live forecast reads no EUVS data, so an improvement could not be deployed as it stands, and installing a model
that expects it would break the 30-minute refresh.

**What a positive result would still need.**

* The files are the science-quality, reprocessed ones. The operational feed that a live forecast would read can differ, so any
  gain has to be repeated on that feed before anything goes live.
* A gain would need to be confirmed out of sample in the forward test. Promoting any model restarts that test, which is the
  owner's decision.
* GOES-16 coverage in early 2017 was not read; early training windows may have missing EUVS features (the trees accept them).
* The flag meaning is unchecked. Flagged minutes are treated as missing; `--euvs-ignore-flags` gives the other reading.

#### Result (2027-01-02): no established difference

What the files hold (flags applied): 9 GOES-16 yearly files from 2017-02-07 to 2025-04-05 and 2 GOES-18 files, all eight lines in
every file. `irr_304` is valid for 96.4 to 97.9 % of minutes in every year except 2017 (89.2 %). About 0.5 % of all line values
carry a non-zero flag and still have a value (20,000 to 26,000 per year summed over the eight lines), so the choice of how to
treat flags changes few values. The challenger had its data: 99 % of the 32 features present in the training windows, 100 % of
the test forecast times had the `irr_304` features.

Live stack against the EUVS stack on the same GOES-18 test windows (12,668 windows, 1,646 followed by an M/X flare), 99 %
paired block-bootstrap intervals of candidate minus live:

| metric | live | EUVS | difference | 99 % interval |
|---|---|---|---|---|
| AUC | 0.831 | 0.828 | -0.0036 | [-0.0079, +0.0004] |
| Brier | 0.086 | 0.087 | +0.0009 | [+0.0001, +0.0018] |
| TSS | 0.489 | 0.487 | -0.0026 | [-0.0163, +0.0126] |
| POD | 0.640 | 0.658 | +0.0182 | [+0.0063, +0.0333] |
| FAR | 0.611 | 0.635 | +0.0239 | [+0.0129, +0.0373] |

Verdict under the rule fixed in advance: **no established difference**; the live model stays. The later part of the GOES-16
training source, as a weaker check, agrees (AUC 0.759 against 0.759, difference +0.0003 [-0.0049, +0.0055]).

Reading, without stretching it:

* The ranking (AUC) did not improve; its point estimate is slightly lower. The Brier score is very slightly worse and its
  interval lies just above zero, so if anything the probabilities got a little less sharp, not better.
* POD and FAR both rose while TSS did not move. That is the fixed alert threshold landing at a different point on an
  unchanged curve, not a better forecast.
* The lines respond to large flares *while* they happen (see the probe results above). As features for a 6 h forecast, those
  32 relative summaries added nothing measurable to what the X-ray history and the network already give.
* This tests one design: relative summaries of eight lines, in the tree stack only, the network unchanged, with the science-quality
  files. It does not show that no use of EUVS could help (raw 30 s data, the network instead of the trees, a pre-flare brightening
  detector were not tried).
* It is the fifth candidate scored on GOES-18 without an established gain (SHARP disk summaries, a more recent training split,
  region-level magnetic features, more GOES-15 history, EUVS). A sixth candidate would be judged at alpha 0.05 / 6, about 0.0083.

Nothing from this run is installed and `models/` was not touched.
