# Improving the 6-hour model further, and measuring whether it worked

Every tool below produces a number on data the model has not seen; a change is kept only if that number says so. The
real GOES data could not be reached from the environment this was written in, so every figure in this file comes from
a run on your machine. The first results are recorded at the end.

## What was added

| tool | question it answers | cost | command |
|---|---|---|---|
| paired comparison | is run B really better than run A, on the same windows? | seconds | `scripts/compare_runs.py A B --paired` |
| tuner | which training settings work best, judged on the validation period only? | 21 training runs with the defaults (13 trials, then 8 re-runs) | `scripts/tune_6h.py` |
| five-network average | does averaging seeds beat one network? | 5 x one training run | `configs/noaa_all_chrono_ens5.yaml` |
| tree model + stack | do long-memory features add to the 90-minute window? | 5 to 10 min, no new download | `scripts/gbm_6h.py` |

### 1. Paired comparison

The first chronological run had the same AUC and TSS as the old one, with intervals of about +-0.07 on 393 flares. Two
overlapping intervals do not show two models are equal, only that this sample cannot tell them apart; a gain of 0.02
AUC would be invisible. UFCORIN, a published GOES-flux flare predictor, found TSS moving by 0.1 to 0.2 between
cross-validation splits, more than the differences between its input strategies, and argued that comparisons must be
made on the same data over several splits ([Muranushi et al., 2015](https://arxiv.org/abs/1507.08011)).
`--paired` scores both models on identical windows and bootstraps whole 72-hour blocks of windows, so the interval is
for the *difference*. Each run must have saved its window predictions, which the evaluation now does; a run made
before that is re-scored without retraining:

```bash
uv run flarenet evaluate -c configs/noaa_all.yaml        --checkpoint runs/goes_all/checkpoint.pt        --run-name goes_all
uv run flarenet evaluate -c configs/noaa_all_chrono.yaml --checkpoint runs/goes_all_chrono/checkpoint.pt --run-name goes_all_chrono
uv run python scripts/compare_runs.py runs/goes_all runs/goes_all_chrono --paired
```

### 2. Tuning on validation only

```bash
uv run python scripts/tune_6h.py -c configs/noaa_all_chrono.yaml --trials 12 --confirm 3
```

Random search over learning rate, dropout, weight decay, label smoothing, focal-loss gamma, forecast loss weight, batch
balancing, weight averaging, network width and the checkpoint-selection metric. Windows are built once and reused.

- Each trial is trained on the training period and scored on the **validation** period, after the same Platt
  calibration the real run uses. GOES-18 is never read, so it stays an honest final test.
- Trials are ranked by validation AUC (no threshold involved; the threshold-dependent TSS is the noisiest metric),
  with Brier score next to it.
- The best of many noisy trials looks better than it is. So trial 0 (your config as it stands) and the top three are
  re-run with two more seeds, and **only a setting run with every seed can win**; the table shows the seed spread. A
  gain smaller than that spread is noise.
- Output: `runs/tune_6h/trials.csv`, `tuning_report.md`, `best_config.yaml`. `--resume` continues an interrupted search.

Then run the winner once and test it against the current model on GOES-18, where the verdict is made:

```bash
uv run flarenet run -c runs/tune_6h/best_config.yaml
uv run python scripts/compare_runs.py runs/goes_all_chrono runs/goes_all_chrono_tuned --paired
```

### 3. Five-network average

```bash
uv run flarenet run -c configs/noaa_all_chrono_ens5.yaml
uv run python scripts/compare_runs.py runs/goes_all_chrono runs/goes_all_chrono_ens5 --paired
```

The committed model is a single network, and the earlier "three-model ensemble" wording on the About page was wrong and
has been removed. A small network trained on a few hundred flares varies from seed to seed; averaging is the standard
remedy. A recent magnetogram-transformer system reviewed by [Shao et al.](https://arxiv.org/pdf/2511.20465) averages ten
models, but that review gives no head-to-head number for averaging against a single model, so the size of the gain here
is unknown until the paired table says.

### 4. Tree model on long-memory features, stacked with the network

```bash
uv run python scripts/gbm_6h.py -c configs/noaa_all_chrono.yaml
uv run python scripts/gbm_6h.py -c configs/noaa_all_chrono.yaml --live-compatible   # only features the live feed can give
```

The network sees the last 90 minutes. Whether an M/X flare starts in the next six hours also depends on the last days:
how active the Sun has been, how long since the last M flare, what happened one solar rotation (27 days) earlier. The
daily forecaster already turns that into features and a small gradient-boosting model. This computes the same features
at the end of every network window (plus 30-minute to 2-hour terms and a rotation-slot count), fits the tree model on
the training period, and combines it with the network by a logistic regression on the two logits, fitted on validation.

Rules built in: the tree model never sees validation or test windows; the stacking weights and all thresholds come from
validation; a flare enters the history only 10 minutes after its peak (a peak is not known to be the peak until the flux
falls); a stack in which either model gets a non-positive weight is refused and the network stays alone. A test checks
that features do not change when data after the window is altered. The report compares network, tree model and stack on
validation, on the later part of GOES-16, and on GOES-18, with paired intervals. It is not wired into the live forecast:
adopt it only if the "stack minus network" row on `goes18_test` excludes zero in the right direction.

A caution from the test itself: on the synthetic Sun the stack put most weight on the weaker tree model on a small
validation set and then did *worse* than the network on the later period. The report exists to catch this; on real data
the validation set is two orders of magnitude larger, but read the stack-minus-network table, not the validation line.

## What the references say, and what they do not

- Ignoring time order inflates flare-model scores, and rebalancing choices should be measured, not assumed
  ([Ahmadzadeh et al., 2021](https://arxiv.org/abs/2103.07542v1)). The chronological split, the gap between periods and
  the calibration on validation windows come from this. A neighbouring paper lists improper data treatment, class
  weighting and re-sampling among the ways models look accurate while being weak
  ([Mistakes and Pitfalls in Training Flare Forecasting Models](https://essopenarchive.org/doi/full/10.1002/essoar.10508359.1)).
- A published LSTM flare predictor used the same layout as the chronological run (train 2010-2013, validate 2014,
  test 2015-2018) and found that selecting 14 to 22 of its 40 features scored better than using all of them
  ([Liu et al., 2019](https://arxiv.org/pdf/1905.07095)). That argues for small, selected feature sets in the tree model
  rather than every feature available.
- The review by [Shao et al.](https://arxiv.org/pdf/2511.20465) warns that random cross-validation can leak between
  correlated samples, says deep learning generally outperforms older machine learning, and cautions that results of
  different studies are not directly comparable because data, splits and preprocessing differ. It does not compare
  gradient boosting with deep learning head to head; nor do the other papers read for this. Whether trees beat, match or
  help the network on GOES flux is an open question for this project, and `gbm_6h.py` is how to answer it.
- NOAA's own daily M/X forecasts, verified over 1998-2024, do not outperform simple baselines (climatology,
  persistence, logistic regression and others) on key classification and probabilistic metrics, and are poorly calibrated
  with many false alarms ([Camporeale and Berger, 2025](https://arxiv.org/html/2508.01114v1)). That is consistent with
  the daily forecaster being level with NOAA through 2024. It also means "as good as NOAA" is a weaker bar than "better
  than a good simple baseline".
- The strongest systems in these papers use SDO/HMI magnetograms of active regions. FlareNet uses X-ray flux only, so
  published TSS values (for example 0.79 for >=M in the LSTM paper) are not a target it can be compared with: different
  inputs, a different forecast window (24 hours per active region against 6 hours for the whole disk) and different
  splits. The daily forecaster's sunspot-region features (the Solar Region Summary) added nothing measurable.

## Deliberately not done

- **Tuning against GOES-18.** That would turn the only unbiased test into a training signal.
- **A bigger or different architecture.** No source here shows one beating the current model at this data size, and a
  change would be a guess. The tuner already varies width and dropout; add architectures only after those results.
- **Magnetogram inputs.** The largest likely gain in the literature, but a new data source (JSOC/HMI) with its own
  pipeline and its own leakage traps; worth a separate project step, not a quick edit.
- **Touching the frozen daily model.** `models/daily_model_live.pkl` stays unchanged while the forward test runs.

## Order to run things

1. `compare_runs.py --paired` on the two existing runs (minutes): is the chronological model better, equal or worse?
2. `gbm_6h.py` (minutes): cheapest test of a different kind of information.
3. `tune_6h.py`, then the best config on GOES-18 (an hour or two).
4. The five-network config, on the best configuration from step 3 (copy the tuned values into it first).

Keep any change only if its paired interval on GOES-18 excludes zero in the right direction; otherwise the current model
stands, and that is a result worth recording too.

## First real results (run on GOES-16 training data, tested on GOES-18)

**Old model against the chronological, calibrated model** (`compare_runs.py --paired`, 12,668 windows, 393 M/X flares):
AUC +0.002 (95 % interval -0.004 to +0.007), Brier -0.111 (-0.123 to -0.100), TSS +0.004 (-0.053 to +0.057). The
calibrated model ranks windows as well as the old one, to within about 0.007 AUC, and its probabilities are far
better; at its default alert it warns 58 % of flares against 81 % and 60 % of its alerts are false against 75 %.
That is a different operating point on the same ranking, not a gain in skill. The pairing made the AUC interval about
six times narrower than the separate intervals (about +-0.035).

**Tree model and stack against the network alone** (`gbm_6h.py`, same GOES-18 windows, 1,646 followed by an M/X flare;
stack weights 0.34 on the network and 0.66 on the trees, fitted on 8,258 validation windows):

| GOES-18 | network | tree model | stack | stack minus network (95 % interval) |
|---|---|---|---|---|
| AUC | 0.810 | 0.828 | 0.828 | +0.0186 (0.0095 to 0.0284) |
| Brier | 0.0896 | 0.0875 | 0.0865 | -0.0031 (-0.0045 to -0.0017) |
| TSS | 0.446 | 0.471 | 0.479 | +0.0325 (0.0082 to 0.0576) |
| POD | 0.578 | 0.601 | 0.606 | +0.0286 (0.0024 to 0.0568) |
| FAR | 0.603 | 0.591 | 0.584 | -0.0191 (-0.0382 to -0.0018) |

All five intervals exclude zero in the stack's favour on the satellite neither model trained on. The tree model alone
also beats the network on AUC (+0.0187, 0.0064 to 0.0316). On the weaker check, the later part of GOES-16 (6,878
windows), the AUC difference is +0.0067 (-0.0016 to +0.0149), not established; Brier improves (-0.0040), POD improves
(+0.029) and FAR worsens (+0.012).

What this does and does not show:

- It is one test period on one satellite. The gain on GOES-18 (+0.019 AUC) is larger than on the later GOES-16 period
  (+0.007, not established), so "about +0.01 to +0.02 AUC" is the honest range until more data says otherwise.
- The first run used 27-day rotation features and 168-hour windows, which the live NOAA feed (7 days of history) cannot
  provide. The live-compatible refit below shows the gain survives without them.
- GOES-18 has now been used for one adopt-or-reject decision. Each further candidate compared on it raises the chance
  that one looks better by luck. Data after the config's end date (2026-09-30) is untouched and is the cleanest final
  check; it will take months of activity to mean anything, as the Sun has been quiet.

### Without the features a live forecast cannot compute (`--live-compatible`)

Left out: the five 168-hour features and the three rotation features; 39 features used. Stack weights 0.24 on the
network and 0.72 on the trees (75 % of the weight on the trees), fitted on 8,258 validation windows.

| GOES-18 | network | tree model | stack | stack minus network (95 % interval) |
|---|---|---|---|---|
| AUC | 0.810 | 0.832 | 0.831 | +0.0216 (0.0113 to 0.0324) |
| Brier | 0.0896 | 0.0880 | 0.0863 | -0.0033 (-0.0047 to -0.0020) |
| TSS | 0.446 | 0.491 | 0.489 | +0.0430 (0.0160 to 0.0746) |
| POD | 0.578 | 0.655 | 0.640 | +0.0620 (0.0328 to 0.0945) |
| FAR | 0.603 | 0.627 | 0.611 | +0.0079 (-0.0119 to 0.0249), not established |

The gain survived, and slightly grew: the rotation and 168-hour features contributed nothing (as for the daily model).
On the later part of GOES-16 the stack's AUC is +0.0092 (0.0004 to 0.0186) and Brier -0.0049 (better), but TSS is
-0.0494 (-0.0793 to -0.0209) and FAR +0.037 (worse): the threshold chosen on validation alerts more on that period, so
threshold-based scores are mixed there while ranking and probabilities improve on both periods.

## Putting the stack on the live forecast

```bash
uv run python scripts/gbm_6h.py -c configs/noaa_all_chrono.yaml --checkpoint models/flarenet.pt \
    --live-compatible --install models/gbm6h_live.pkl
git add models/gbm6h_live.pkl && git commit -am "6 h forecast: blend a tree model on 3 days of history" && git push
```

`--checkpoint models/flarenet.pt` matters: the stacking weights belong to one network, and the stack file records that
file's SHA-256. The refresh workflow passes `--stack models/gbm6h_live.pkl` when the file exists and
`scripts/export_web.py` uses it only if all of these hold, otherwise the page shows the network alone and says why
(`model.stack.reason` in `forecast.json`, and a note on the Forecast page):

- the file was fitted with exactly the checkpoint in use;
- it uses no feature a 7-day feed cannot give (no `rot_*`, nothing over 72 hours);
- eight stored feature rows give the same probabilities on the machine that runs it (a different scikit-learn can
  change them);
- the feature step runs without error.

Forecast times with less than 72 hours of data behind them (the first three days of the 7-day live feed) use the
network alone; `forecast.stack` marks which rows are blended. Retraining the network means re-running the command above,
because the old stack file no longer matches.

Check it after the next scheduled run (the `data` branch, `forecast.json`): `model.stack.used` should be `true`.

## Which 6-hour model is best today

All on GOES-18 (never trained on), 12,668 windows; every number is from your runs.

| | first model (`goes_all`) | chronological network | network + tree model (live) |
|---|---|---|---|
| AUC | 0.808 | 0.810 | **0.831** |
| TSS | 0.443 | 0.446 | **0.489** |
| Brier (lower is better) | 0.2010 | 0.0896 | **0.0863** |
| calibration error | 0.321 | **0.0097** | 0.0135 |
| flares warned (window level) | **0.813** | 0.578 | 0.640 |
| false alarms among alerts | 0.753 | **0.603** | 0.611 |

The live model leads on ranking skill (AUC, TSS) and probability quality (Brier), and its AUC gain over the network
alone has an interval that excludes zero (+0.022, 0.011 to 0.032). The first model's higher "flares warned" is only a
lower alert threshold, paid for with 75 % false alarms; its TSS, which counts both, is the lowest. If you need to
catch more flares at the cost of more false alarms, use the "sensitive" alert level, not the old model.

## Trying to beat the live model: `scripts/challenger_6h.py`

```bash
uv run python scripts/challenger_6h.py -c configs/noaa_all_chrono.yaml --dry-run   # prints the plan
uv run python scripts/challenger_6h.py -c configs/noaa_all_chrono.yaml
```

One command, unattended, many hours (it trains many networks): tune on validation only; train the winning settings
once; train a five-network average (on the tuned settings if tuning found any); fit the tree model on each candidate;
then compare each candidate's FINAL forecast (network + tree model) with the one running now on the same GOES-18
windows. A candidate is recommended only if its AUC is better with an interval (corrected for the number of
candidates) that excludes zero **and** its Brier score is not worse; otherwise the answer is "keep the live model".
Nothing in `models/` is touched; when a candidate wins, the exact promotion commands are printed. It needs the live
model's own run folder, `runs/goes_all_chrono_gbm_live` (made by `gbm_6h.py --live-compatible`). Finished runs are
reused, `--steps stack,verdict` re-runs only the later stages, `--ensemble 0` skips the averaged candidate.

How likely is a win? Unknown. The one big gain so far came from new information (three days of history), not from
tuning; tuning and averaging typically move AUC by less, and a gain of about 0.01 is about what the paired test can just
resolve. A "keep the live model" result is the expected, honest outcome if nothing helps. The route the literature
suggests for a large further gain is a new input (SDO/HMI magnetograms), which is a separate data project.

## Review of the previous training (2026-12-26): the largest mismatch is the era

The live network and trees were trained on the earliest 78 % of GOES-16 (2017-03 to 2023-06). That choice is right for
honest validation (see `configs/noaa_all_chrono.yaml`), but it has a cost that the earlier runs show without naming:

| data | windows | followed by an M/X flare |
|---|---|---|
| training part of GOES-16 (2017-03 to 2023-06) | 53,200 | 2,070 (3.9 %) |
| later part of GOES-16 (2024-06 to 2025-04) | 6,878 | 2,257 (32.8 %) |
| GOES-18 (2025-04 to 2026-09), the decision set | 12,668 | 1,646 (13.0 %) |

The later GOES-16 part alone holds more flare windows than the whole training set. Calibration, stacking weights and
alert thresholds are refitted on a later validation year, which repairs the base rate but not what the network and the
trees learned: they saw few flares, mostly from a quiet Sun. The same limit applies to every candidate tried so far (the
SHARP experiment included).

Other findings of the review, none acted on:

- One network (`ensemble_size` 1) over a 90-minute window carries 21 % of the stack weight; the trees, which see three
  days, carry 79 %. Averaging seeds and tuning are already automated in `scripts/challenger_6h.py` (many hours).
- Loss (focal, positives oversampled 3x, label smoothing), chronological split with gap, Platt calibration on validation
  and thresholds from validation are sound; no change is justified by the numbers available.

**Candidate:** the same network and tree model with a later split (`configs/noaa_all_chrono_recent.yaml`: train 2017-03
to 2024-06, validate 2024-06 to 2024-12, 4 months of GOES-16 left as a weak check). One change, one run:

```bash
caffeinate -i bash scripts/try_recent_split.sh
```

It trains a new network and fits the stack under `runs/`, then compares its final forecast with the live one on the same
GOES-18 windows. The rule is fixed in advance: better only if the AUC interval of the difference is entirely above zero and
the Brier interval's upper end is at or below zero, at alpha 0.025 (two candidates have been scored on GOES-18 since the
live stack was chosen). Nothing is installed. A win would still need a decision about the forward test, which assumes one
frozen model: promoting a new model restarts it.

### Result of the recent-split candidate (2026-12-26): no established difference, live model kept

Run on the author's Mac with `scripts/try_recent_split.sh` (network 186 s, whole script about five minutes). The new
training set held 61,465 windows with 3,914 positives (6.4 %, against 3.9 % before); the validation year was a
high-activity one (37.1 % of windows followed by an M/X flare).

Paired comparison on the same GOES-18 windows (12,668 windows, 1,646 positive; 97.5 % block-bootstrap intervals):

| metric | live stack | candidate | candidate - live | 97.5 % interval |
|---|---|---|---|---|
| AUC | 0.831 | 0.829 | -0.0027 | -0.0068 to 0.0009 |
| Brier | 0.086 | 0.086 | +0.0001 | -0.0009 to 0.0010 |
| TSS | 0.489 | 0.342 | -0.148 | -0.216 to -0.088 |
| POD | 0.640 | 0.392 | -0.248 | -0.315 to -0.184 |
| FAR | 0.611 | 0.463 | -0.149 | -0.208 to -0.093 |

Verdict under the rule fixed beforehand (AUC and Brier only): **no established difference**. Nothing was installed and
`models/` was not touched. The consistency check on the 2,741 windows both models had never seen (GOES-16, 2024-12 to
2025-04) says the same: AUC +0.0046 (-0.0007 to 0.0103). It is four months long and its intervals are wide, so it can
neither support nor contradict more than that. The candidate network alone scores 0.813 AUC on GOES-18, against 0.810
documented for the live network.

How to read the TSS, POD and FAR rows: they are not part of the decision rule and they are not a ranking difference. AUC
and Brier are equal, which says the two models order windows and state probabilities equally well. The alert threshold
of each model is fitted on its own validation year, and the candidate's year had a base rate of 37 % against 13 % on
GOES-18, which moves the threshold up and trades POD for FAR. That explanation fits the numbers, but it was not tested
separately. The practical point stands either way: a TSS gap between two models can come from the threshold alone, so
AUC and Brier are the fair comparison, and the threshold of a deployed model depends on the era it was fitted in.

What this changes in the review above: the era mismatch was a plausible cause and it does not limit ranking skill.
Together with the SHARP result and the daily SRS result, three different attempts to add information or fix the
training distribution left AUC at about 0.83 on GOES-18. That is consistent with a ceiling for this input, not proof of
one. Untried and still available: seed averaging through `scripts/challenger_6h.py` (hours; it would be the third
candidate scored on GOES-18, so alpha 0.05 / 3 ≈ 0.017). GOES-18 has now informed three decisions, so each further
candidate is judged on data that has already been used; the forward test is the only clean evaluation left.

## Is it overfitting? `scripts/diagnose_6h.py` (2026-12-26)

The only evidence read before building the check came from the log of the recent-split run (network alone): validation AUC
was 0.714 after epoch 1, 0.718 at epoch 12 and 0.711 at epoch 23 while the training loss fell from 1.19 to 0.87, and the
AUC on the unseen windows (0.777 on the later GOES-16 part, 0.813 on GOES-18) was higher than on validation. Training that
goes on without moving validation AUC is mild over-training, but a model that overfits harmfully scores worse on unseen
windows, and this one did not. That is a reason to test the idea, not a result.

```bash
uv run python scripts/diagnose_6h.py -c configs/noaa_all_chrono.yaml --live-compatible
```

It trains and installs nothing and writes `runs/goes_all_chrono_diagnose/diagnose_6h.md`. Five checks with reading rules
fixed in `src/flarenet/gbm6h/diagnose.py` before any real number was seen: the gap between training and unseen windows;
a learning curve of the tree model (25 / 50 / 75 / 100 % of the training blocks); simpler and more flexible trees; the
persistence baseline (the highest X-ray level of the last 6 hours); and the AUC inside bands of that level, with the
share of flare windows that follow a Sun showing nothing above C1. The network's own capacity and learning curve need
retraining and stay with `scripts/challenger_6h.py`.

What each outcome would mean: a simpler tree model scoring better on unseen windows means the default overfits and can be
regularised; a learning curve still rising means more data of this kind would help; flat curve, no capacity effect and
AUC close to persistence inside the quiet band mean the limit is the information in the X-ray record, which no
retraining changes.

### Result of the diagnostic (2026-12-26): not overfitting; most of the skill is persistence

Run on the author's Mac: `scripts/diagnose_6h.py -c configs/noaa_all_chrono.yaml --live-compatible` against the live network
(53,200 training windows, 2,070 flare-positive). AUC; the persistence column is the highest X-ray level of the last 6 hours
used as a score, with no fitted parameter:

| data | flare share | network | tree model | persistence | network - persistence | tree model - persistence |
|---|---|---|---|---|---|---|
| training windows (in sample) | 3.9 % | 0.946 | 0.957 | 0.932 | +0.014 | +0.025 |
| validation | 22.3 % | 0.768 | 0.775 | 0.715 | +0.053 | +0.060 |
| later part of GOES-16 | 32.8 % | 0.750 | 0.756 | 0.702 | +0.048 | +0.054 |
| GOES-18 | 13.0 % | 0.810 | 0.832 | 0.790 | +0.020 | +0.042 |

- **The training-to-unseen gap is mostly the data, not memorisation.** The network drops 0.178 AUC from training to
  validation, which the script labels "large"; the persistence rule, with nothing to memorise, drops 0.217. The training years
  are easy for any model (a quiet Sun in which flares follow visible activity). What the models add over persistence is larger
  on unseen windows (+0.05) than in sample (+0.01 to +0.03), the opposite of what memorising training windows would give.
- **The tree model does not overfit.** Simpler trees scored 0.829 on GOES-18 against 0.832 for the default, more flexible
  trees 0.828; on validation 0.773 / 0.775 / 0.767. The default is the best of the three on both.
- **More data of the same kind helps less and less.** Tree AUC on GOES-18 for 25 / 50 / 75 / 100 % of the training blocks:
  0.813, 0.826, 0.830, 0.832 (validation 0.758, 0.768, 0.773, 0.775). Doubling from 50 % to 100 % added 0.006; doubling from
  25 % to 50 % added 0.013. The next doubling would plausibly add about 0.003; that is an extrapolation, and it says
  nothing about data of another kind (a different part of the solar cycle).
- **Persistence is most of the AUC.** The one-line rule scores 0.790 on GOES-18; the network 0.810, the tree model 0.832.
- **The quiet-Sun idea was wrong.** It was expected that flares from a Sun showing nothing above C1 would carry the
  limit. They are 2 % of the flare windows on GOES-18 and 0 % on validation and later GOES-16. Nearly all flares follow a Sun
  that is already active (C level 52 %, M or above 45 % on GOES-18); the difficulty is telling, among active hours, which
  ones precede an M/X flare. Inside those bands the AUC is 0.71 to 0.77 (network 0.708 and 0.747, tree model 0.750 and 0.773
  on GOES-18; persistence 0.681 and 0.595).
- **The network adds nothing measurable on top of the trees.** The tree model alone scores 0.832 on GOES-18; the stack of
  both was 0.831 (live run) and, in the recent-split run, 0.830 against 0.829. The trees see three days of engineered
  history, the network 90 minutes of raw flux.

Reading: not overfitting, not a shortage of data of this kind, not tree capacity. What is left is information: the X-ray
record says that the Sun is active, not which active region is about to flare. This is consistent with the null results for
the SHARP disk summaries, the daily sunspot-region features and the later training split; it is not proof, because the
SHARP features were disk-level summaries (maxima and sums over regions) and a per-region model was not tried.

Not tested: the network's own capacity (width, dropout, window length) and its learning curve, which need retraining
(`scripts/challenger_6h.py`, hours). Given that the network adds nothing on top of the trees, a better network is the
lever with the smallest expected effect on the stack.

### Result of the model comparison (2026-12-26): the stack is never worse; XGBoost is the weakest tree model

`scripts/compare_models.py -c configs/noaa_all_chrono.yaml --checkpoint models/flarenet.pt` on the author's Mac, after
`compare_models.py` was changed to import xgboost before torch (on macOS the two bring separate OpenMP runtimes and XGBoost
crashed when torch's came first; `scripts/omp_check.py` found it). It was run twice, with default threading and with
`OMP_NUM_THREADS=1`; the tables are identical. All features are used (no `--live-compatible`), so the stack's AUC here
(0.828) differs a little from the live-compatible 0.831 quoted earlier. One training seed.

GOES-18 (12,668 windows, 1,646 flare-positive), difference from the CNN-BiLSTM with 95 % block-bootstrap intervals:

| model | AUC | AUC difference | TSS difference | Brier difference |
|---|---|---|---|---|
| CNN-BiLSTM | 0.810 | | | |
| LSTM | 0.813 | +0.003 (n.s.) | -0.001 (n.s.) | 0.000 (n.s.) |
| Random Forest | 0.824 | +0.015 (0.001 to 0.030) | -0.007 (n.s.) | -0.000 (n.s.) |
| XGBoost | 0.800 | -0.009 (n.s.) | -0.023 (n.s.) | +0.005 (worse) |
| Gradient boosting (tree model) | 0.828 | +0.019 (0.006 to 0.032) | +0.025 (n.s.) | -0.002 (n.s.) |
| Stack (network + gradient boosting) | 0.828 | +0.019 (0.010 to 0.028) | +0.033 (0.008 to 0.058) | -0.003 (better) |

On the later GOES-16 part (6,878 windows) the stack is no better on AUC (+0.007, n.s.) or TSS (-0.010, n.s.) and better on
Brier (-0.004); the tree model alone is no better on AUC and worse on TSS (-0.033); XGBoost is worse on all three
(AUC -0.043, TSS -0.135, Brier +0.011); the LSTM is worse than the CNN-BiLSTM on all three there.

- **The stack is the only model that is better than the network on every metric on GOES-18 and never worse on the later
  GOES-16 part.** That supports the stack the live forecast uses; it does not show it beats everything, because only these
  five models were tried.
- **The CNN-BiLSTM's edge over a plain LSTM is not consistent**: clear on the later GOES-16 part, none on GOES-18.
- **XGBoost is weaker than the repository's own tree model**, here with fixed, untuned settings (300 trees of depth 4,
  positive-class weighting) against shallow, strongly regularised trees blended with a logistic regression. The capacity
  check found that more flexible trees lose 0.004 to 0.008 AUC, which is consistent with this but does not prove it. The
  result says this XGBoost setting is weaker, not that XGBoost cannot do better.
- Thirty intervals are reported in total, so one or two borderline readings are expected by chance; the Random Forest AUC
  gain (lower end 0.001) is the one to treat with most caution.

## Next input to try: per-region magnetic data (2026-12-26)

The 6-hour network reads only the two GOES X-ray bands (12 channels engineered from them) and the tree model adds flare
history. Two other inputs have been tried and added nothing measurable: SHARP magnetic keywords summarised over the whole
disk, and the daily NOAA sunspot-region summary. The systems that report the highest skill (Deep Flare Net, SolarFlareNet,
MAG4) do something else: they model one active region at a time, with that region's magnetic history as input and "this
region produced an M/X flare in the next hours" as the label, then combine the regions into a full-disk probability.

That design needs every flare tied to a region. `scripts/region_check.py` measures whether the public files allow it:
NOAA's XRS flare report lists the NOAA region number SWPC assigned to each flare, and every cached SHARP record carries the
NOAA number of the patch it tracks. The script counts the M/X flares that have a region number and a magnetic record of
that region at least 3 hours before the peak, and writes `runs/region_check/flares_linked.csv`. It trains nothing. Its
rule of thumb, fixed before any real number was seen: at least 60 % of M/X flares tied to a region, or a region-level
model would have too few labels. Whether a region-level model then beats the live stack is a separate test, judged with
the same paired rule as every other candidate.

### Result of the label check (2026-12-27)

On the real files: 2,192 M/X flares between 2017-03 and 2026-09 (110 of class X). 89 % carry a region number, and 71 % (1,558)
are tied to a SHARP record of their region at least 3 hours earlier (1,263 of them within 70 degrees of the central
meridian). The 60 % rule is met. Labels are not spread evenly: the NOAA report gives region numbers for almost no flares
before 2021 (3 of 64 in 2017), so region-level training data is the years 2021 to mid-2023 (about 290 labelled flares);
validation (2023-06 to 2024-06) and the later periods have many more.

## Region-level challenger: `scripts/region_model.py` (2026-12-30)

Built because the label check passed, not because it is expected to win. The training set is small (about 290 labelled flares),
the full-disk models already contain recent flare history, and two earlier magnetic inputs gave nothing. A null result is a
likely outcome and is a result.

**What it does.** One row per active region and hour: the region's 18 SHARP parameters at the newest record at least 3 hours
old, the 24-hour change of five of them, distance from the central meridian and from the equator, the region's age since it
was first tracked, and the region's own flare history (C flares in 24 h, M/X in 24 h and 72 h, hours since its last flare of
C class or above, using only flares whose peak is at least 15 minutes before the forecast). Label: a flare of M/X class from the
same NOAA region (numbers matched modulo 10000) peaks in the next 6 hours. A small, strongly regularised tree ensemble (depth 3,
200 rounds at rate 0.05, at least 200 rows per leaf, nothing tuned) is fitted on regions from 2021-01-01 to the start of the
validation period. For each hour the region probabilities become one disk probability, `1 - prod(1 - p_region)`. That is blended
with the live stack's probability by a logistic regression on the two logits, fitted on the validation windows only (the same
windows that fit the live stack's weights). If either weight is not positive the region model is dropped and the answer is
"keep the live model". A window with no SHARP record younger than 6 hours keeps the live probability unchanged.

**What it will not tell you.** Flares without a region number (11 %) and flares of regions that cannot be tied to a SHARP
patch (another 18 %) label no region, so the region-level base rate is understated. The blend absorbs that in its intercept
and scale, but it means the disk probability alone is not a calibrated forecast: only the blend is judged.

**How to read the result.** The script prints region-level AUC (training in-sample, validation period, later periods), the AUC of
the disk probability alone, and the blend. The decision comes from `scripts/compare_stacks.py` with the usual rule
(AUC interval of candidate minus live entirely above zero and Brier upper end at or below zero), at alpha 0.0167 because this is
the third candidate scored on GOES-18. A win there still needs your decision: promoting it restarts the forward test.
The script stops with an error, writing nothing, if the live stack does not reproduce the predictions saved in its run folder.

```
uv run python scripts/region_model.py -c configs/noaa_all_chrono.yaml
uv run python scripts/compare_stacks.py runs/goes_all_chrono_gbm_live runs/goes_all_chrono_region --alpha 0.0167
```

Writes only `runs/goes_all_chrono_region/`. `models/` is not touched.

### Result of the region-level challenger (run 2026-12-30)

Run on the real files: 698,545 region-hour rows, 207,880 of them in the training period (1,573 labelled positive), the live
stack reproduced its own saved predictions (the safety check passed), 8,225 of 8,258 validation windows and 12,621 of
12,668 GOES-18 windows had a recent SHARP record. Blend fitted on validation: 0.815 x logit(live) + 0.246 x logit(disk
probability) + 0.212, so the region model got 23 % of the weight.

Paired comparison with the live stack (`compare_stacks.py`, alpha 0.0167, 98.33 % intervals, candidate minus live):

| dataset | metric | live | candidate | difference [interval] |
|---|---|---|---|---|
| GOES-18 (decision) | AUC | 0.831 | 0.834 | +0.0025 [-0.0021, +0.0071] |
| | Brier | 0.086 | 0.086 | -0.0006 [-0.0015, +0.0004] |
| | TSS | 0.489 | 0.504 | +0.015 [-0.005, +0.036] |
| | POD | 0.640 | 0.665 | +0.026 [+0.003, +0.047] |
| later GOES-16 (check) | AUC | 0.759 | 0.760 | +0.0011 [-0.0069, +0.0088] |

**Verdict: no established difference on either dataset. The live model stays; the forward test is untouched.**

How to read it, without more than the numbers allow:

- **The direction is positive everywhere and never distinguishable from zero.** AUC moves +0.001 to +0.003 on two held-out
  periods (and +0.005 on validation, where the three blend numbers were fitted). The rule needs the whole AUC interval above
  zero; the lower end is -0.002 on GOES-18. This is not a gain, and it is not evidence of one.
- **POD is the only interval that excludes zero** (+0.003 to +0.047). It is one of ten metric readings, it depends on a threshold
  chosen on validation, it is not part of the rule, and the matching TSS and FAR intervals include zero. It is not trusted.
- **The region model is a real forecaster on its own, but not an independent one.** Its disk probability alone scores AUC 0.740
  on validation, 0.703 on the later GOES-16 part and 0.798 on GOES-18, against 0.777 / 0.759 / 0.831 for the live stack. It also
  uses each region's own flare history (from the same flare record the full-disk models' inputs come from), so this does not show
  how much the magnetic measurements themselves contribute; that needs a magnetic-only run, which has not been done.
- **Region-level AUC of 0.95 to 0.98 is not comparable with the window AUCs above.** Most rows are small or unnumbered patches that
  never flare, which is an easy contrast. In-sample 0.981 against 0.975 on validation shows no sign of overfitting.
- **Four different changes have now given no established gain on GOES-18**: disk-level SHARP summaries (AUC -0.003), the daily
  NOAA sunspot summary (no gain), a more recent training split (-0.003) and per-region magnetic data (+0.003). Together with the diagnostic (not overfitting,
  not the training era, not too little tree capacity), the evidence is that, with public hourly inputs and these model families,
  the 6-hour forecast sits close to its information limit. That is a statement about what was tried, not a proof.

Left untried, with honest odds: training the region model on 2021 to mid-2024 (two to three times as many labelled flares) with
out-of-fold predictions for the blend; it would be the fourth candidate on GOES-18 (alpha 0.0125) and the gain it would need is
larger than anything seen so far. Region image inputs (HMI/AIA cut-outs) are a different project in size. The forward test
(about mid-2027) remains the only comparison that no earlier choice has touched.

## More training history: `scripts/legacy_check.py` and `scripts/try_more_data.sh` (2026-12-31)

**The question.** "If other systems score higher because they train on more data, train on more data." What is known, and what
is not:

- The other systems' headline scores (TSS 0.74 to 0.84) are not comparable with this project's: different horizons, region-level
  tasks and, where stated, random or cross-validated splits. This project shows what such splits do to its own numbers:
  block-split validation TSS 0.78 against 0.44 on GOES-18 (`docs/CHRONO_CALIBRATION.md`). So a gap in published scores is not
  evidence of a gap caused by data.
- More of the same data helps less and less: the tree model's learning curve on GOES-18 is AUC 0.813 / 0.826 / 0.830 / 0.832
  at 25 / 50 / 75 / 100 % of the training windows. Reading one more doubling off that curve gives roughly +0.003 AUC (an
  extrapolation, not a measurement), which is below what GOES-18 can resolve (the AUC interval of a paired difference is about
  +-0.005 wide).
- But there is history that was never used: the live model starts with GOES-16 in 2017. NOAA publishes reprocessed GOES 8-15
  X-ray data (1995 to 2020) in the same two channels. GOES-15 alone adds about 6 years of solar cycle 24 (2011 to 2017-02)
  before the live training period starts. That tests the hypothesis directly: same network, same tree model, same validation and
  held-out periods, only more flare examples.

**What had to be checked first, and why there is a measuring step.** NOAA's science-quality GOES 8-15 data have the old SWPC
scaling factors removed, so the long channel (XRS-B, the one flare classes are defined on) is on the same scale as GOES-R. The
short channel (XRS-A) is not: NOAA's own documents disagree about how far GOES-15 reads below GOES-16 (a ratio of 1.34 in one
readme, 1.41 in another, and 1/0.777 = 1.29 in a third place), and say the cause is unknown. The network's inputs include
hardness (short over long channel) and the short channel itself, so an uncorrected 30 to 40 % offset would be a systematic
difference between the old and the new training years. `legacy_check.py` therefore measures the factor of each channel on days
both satellites flew (14 days from 2017-09-01, which hold the strong September 2017 flares), in four flux bins, and refuses to
continue if one factor is not enough (bin medians more than 15 % apart), if the long channel is off by more than 25 %, or if
too few active minutes matched. The NCEI source will not even start for a GOES 8-15 satellite without `soft_scale` and
`hard_scale` set.

**What it does, in order.** (1) Finds the file layout of the GOES-15 archive and the daily file names (they are not those of
GOES-R and could not be checked from the build machine, which is why this step is run on your Mac first). (2) Checks that files
exist at the start, middle and end of 2011-2017. (3) Measures the two scale factors. (4) Prints the number of M/X flares per
year from the flare report, and in the extra period against the live training period. (5) Only if everything passed, writes
`runs/legacy_check/noaa_all_chrono_more.yaml` with the measured layout and factors filled into
`configs/noaa_all_chrono_more.yaml`.

**What the challenger changes.** One source is added, `goes15_more`, with `train_only: true`: all of its windows train, none
goes to validation or test. Validation (which fits the calibration, the stacking weights and the alert threshold) and both
held-out periods stay exactly the live model's windows, so the comparison is paired on identical windows. Training uses about
twice the windows. `try_more_data.sh` trains the network, fits the tree model and stack with `gbm_6h.py --live-compatible`, and
runs `compare_stacks.py` at alpha 0.0125 (the fourth candidate scored on GOES-18).

**Honest odds.** Expect a small effect: the curve above says so. A different solar cycle could add more than volume alone
(different flare mix), or could hurt (another instrument, another era; the recent-split test already showed that era is not what
limits ranking). Either way the result answers the question about data directly. Not tried: GOES 8-14 and the 1995-2010 years
(solar cycle 23, many more large flares), because their short-channel calibration is unknown and GOES-15 is the one satellite
that can be calibrated against GOES-16 on years of overlap. If GOES-15 shows a clear trend, they are the next step.

Writes only `runs/` and `data/downloads/goes15_xrs/` (about 2,100 daily files, a few hundred MB). `models/` is not touched.

### Result of `legacy_check.py` on the real archive (run 2026-12-31)

- **Layout.** NCEI keeps the GOES-15 science-quality 1-minute files as `goes15/xrsf-l2-avg1m_science/{year}/{month}/sci_xrsf-l2-avg1m_g15_dYYYYMMDD_v2-2-1.nc`
  (one file a day, version 2-2-1). Files were found at the start (2011-01-01), middle (2014-05-12) and end (2017-02-06) of the
  period.
- **More flares.** The NOAA flare report counts 1,190 M/X flares in 2011-01-01 to 2017-02-06 against 508 in the live training
  period (2017-03-01 to 2023-06-26): 2.3 times as many. Per year: 198 (2011), 204, 174, 384 (2014), 201, 28 (2016).
- **Long channel (XRS-B).** GOES-16 / GOES-15 is 1.085, 1.074 and 1.078 in the A/B, C and M/X flux bins (10th-90th percentile
  1.06-1.09 in the C and M/X bins): a constant factor of about 1.08 at flare levels, not the "no discrepancy" some NOAA text
  implies. At quiet Sun (below 1e-7) it is 1.45 with a wide spread, i.e. an additive offset between the two instruments.
- **Short channel (XRS-A).** The ratio is 8.0 at quiet Sun, 2.95, 1.56, and 1.39 in M/X flares. A constant multiple would give the
  same number in every bin; this is a multiple of about 1.3 to 1.4 plus an offset, so no single factor can put GOES-15 on the
  GOES-16 scale, and the offset's size could differ between 2011 and 2017 where there is no overlap to measure it. The check
  refused ("differs by 112 % between flux bins") and nothing was trained: the guard did its job.
- **Decision.** GOES-15 is trained on the **long channel only** (`drop_hard: true`): the hard channel of those years is replaced
  by a copy of the soft one, exactly as the pipeline already does for an instrument without a hard channel (the hardness inputs are
  then constant for those windows). The long channel is multiplied by the measured factor (1.076 in the run that wrote the
  config; the bin medians are 1.07 to 1.09). This tests whether more flare examples
  help through the information that matters most, without assuming a calibration that the data do not support. It is a weaker
  test of "more data" than a perfectly calibrated two-channel set would be, and says nothing about the short channel's value.
  Re-run with `legacy_check.py --short-channel scale` to ask for one short-channel factor instead; it is refused unless the
  measurement supports it.
- **A limit to keep in mind.** A single factor on the long channel fixes flare levels; the quiet-Sun offset (1.45) is not
  corrected, so the quietest minutes of 2011-2016 sit a little differently from GOES-16's. Cycle 24 backgrounds were mostly higher than
  the 2017-2019 minimum, so little of the training data is affected.

### Result of the GOES-15 more-history challenger (run 2026-12-31)

`legacy_check.py` printed READY (long channel factor 1.076, short channel left out) and `try_more_data.sh` ran start to finish
in about 30 minutes on the Mac: 20 minutes downloading GOES-15 files, 4.4 minutes for the network (19 epochs, early stopping),
about 3 minutes for the tree model and the stack. Nothing in `models/` was written.

What went into training:

- 2,229 GOES-15 days requested (2011-01-01 to 2017-02-06). 60 of them (2.7 %) are not in the archive, mostly three gaps of about
  two weeks (November 2012, late May to early June 2015, May 2016). Soft-channel coverage of the minutes that exist: 95.4 %.
- 50,612 GOES-15 windows, 10.0 % followed by an M/X flare, all used for training only. Training went from 53,200 to 103,812
  windows and from 2,070 to 7,133 flare-positive windows (3.4 times as many). Validation (8,258 windows) and both held-out
  periods are the live model's windows, unchanged.

Paired comparison with the live stack (`compare_stacks.py`, alpha 0.0125, 98.75 % intervals, candidate minus live):

| dataset | metric | live | candidate | difference [interval] |
|---|---|---|---|---|
| GOES-18 (decision) | AUC | 0.831 | 0.831 | +0.0001 [-0.0060, +0.0060] |
| | Brier | 0.086 | 0.086 | -0.0001 [-0.0012, +0.0011] |
| | TSS | 0.489 | 0.495 | +0.0051 [-0.0123, +0.0242] |
| | POD | 0.640 | 0.666 | +0.0261 [+0.0097, +0.0435] |
| | FAR | 0.611 | 0.633 | +0.0214 [+0.0064, +0.0366] |
| later GOES-16 (check) | AUC | 0.759 | 0.757 | -0.0021 [-0.0097, +0.0071] |
| | Brier | 0.180 | 0.180 | +0.0007 [-0.0020, +0.0032] |
| | TSS | 0.315 | 0.295 | -0.0195 [-0.0430, +0.0091] |
| | POD | 0.875 | 0.900 | +0.0257 [+0.0072, +0.0511] |
| | FAR | 0.567 | 0.579 | +0.0119 [+0.0027, +0.0216] |

**Verdict: no established difference on either dataset. The live model stays; the forward test is untouched.**

How to read it, without more than the numbers allow:

- **More examples of this kind did not help the stack.** The AUC difference is +0.0001 and its interval is about +-0.006 wide.
  That excludes a gain larger than about +0.006 AUC. It does not separate zero from the +0.003 that the learning curve
  suggested for one more doubling, so the run neither confirms nor contradicts that extrapolation; it says that there is no large
  gain to be had from this history.
- **The parts moved differently.** On GOES-18 the network alone went from 0.810 to 0.819 AUC and the tree model from 0.832 to
  0.831; the stack stayed at 0.831. The network's share of the stack rose (0.31 against 0.24 for the live stack; trees 69 % against 75 %)
  but the trees still carry most of it. The network figures are one training run each with no paired interval computed, so a gain of 0.009 is
  not established and seed-to-seed variation cannot be excluded. It fits the earlier finding that the network adds little on top
  of the trees, and that the trees have stopped learning from more data.
- **POD and FAR both rose, on both datasets, with AUC and Brier unchanged.** That is the alert threshold sitting at a different
  point on the same curve (it is fixed on validation, whose flare rate differs from both test periods), not better ranking.
  Neither interval is evidence of skill: the TSS interval includes zero, and neither metric is part of the rule.
- **Limits of this test.** (1) The short channel was left out, so for the 2011-2017 windows the hardness inputs are constant; this
  tests more flare examples on the long channel, not a fully calibrated two-channel record. (2) The quiet-Sun offset of the long
  channel (1.45) is not corrected. (3) One training run per model. These could hide a small gain; none of them can explain the
  absence of a large one, because the learning curve measured on clean two-channel data was already flat (0.830 to 0.832 over the
  last 25 % of the training windows).
- **Five different changes have now given no established gain on GOES-18** (four of them scored under the alpha-corrected rule):

  | change | AUC difference to live on GOES-18 |
  |---|---|
  | disk-level SHARP summaries | -0.0029 |
  | daily NOAA sunspot-region summary | no gain |
  | more recent training split | -0.0027 |
  | per-region magnetic model, blended | +0.0025 [-0.0021, +0.0071] |
  | 2.3 times as many flares from GOES-15 (long channel only) | +0.0001 [-0.0060, +0.0060] |

  Together with the diagnostic (not overfitting, not the training era, not tree capacity, learning curve flattening), the evidence
  is that with public hourly inputs and these model families the 6-hour forecast sits close to its information limit. That is a
  statement about what was tried, not a proof, and it does not say that no other input could help.

**Decision.** GOES 8-14 and the 1995-2010 years (solar cycle 23) were to be tried only if GOES-15 showed a clear trend. It shows
none, and those satellites' short channels cannot be calibrated against GOES-16, so they are not pursued. The live model, the
frozen files in `models/` and the forward test stay as they are. The comparison folder is
`runs/goes_all_chrono_more_gbm_live/` (`compare_vs_current.md` and `.json`); it is not committed.

## Other systems' inputs, and a regime audit (2026-12-31)

`docs/OTHER_SYSTEMS.md` lists the data and method of the operational and research systems (NOAA SWPC, MOSWOC, SIDC, MAG4, DAFFS,
Deep Flare Net, FLARECAST, Moirai2 on GOES), marks each input as used, tested without established gain, not tested or not
reproducible, and lists the documented weaknesses of existing systems with what is known about FlareNet on each. The one input of
an operating system that this project has not touched is AIA ultraviolet and EUV brightening (Deep Flare Net); it needs a
feasibility probe before any claim about cost or gain.

`scripts/regime_audit.py` is the measurable part of that list: it scores the live stack separately after large flares, after
C flares only and after a quiet day: calibration, ranking, and how often an all-clear is followed by a flare. NOAA's forecast was
found weak on all-clear days and on the first flare after a quiet spell, so those are the questions to ask of FlareNet. It trains
nothing. First real run (2027-01-01), recorded in `docs/OTHER_SYSTEMS.md`: the probabilities are believable wherever there
are many flares; the weak spot is flares after only C-class activity (28 % of GOES-18 flare windows, 16 % of them caught at the
alert threshold); the quiet-Sun case could not be tested (no flares in 590 windows).

Other public data (GOES-R EUVS irradiance, AIA synoptic images, SUVI composites) is described in `docs/OTHER_SYSTEMS.md` under
"Other public data not used so far" with `scripts/data_options_check.py`, a probe that reads what is available from the Mac and
trains nothing.

Of those, only EUVS turned out to be reachable (all 541 GOES-18 test days have data; the 30.4 nm line and the far-UV lines react
to large flares in the one week probed). It is tried as a challenger with `bash scripts/try_euvs.sh`: relative features from
eight lines added to the tree stack, judged by `compare_stacks.py` at alpha 0.01 (the fifth candidate on the GOES-18 test set),
`models/` untouched. Result (2027-01-02): no established difference on GOES-18 (AUC 0.831 live, 0.828 with EUVS, difference -0.0036 [-0.0079, +0.0004] at 99 %), so the live stack stays; the fifth candidate in a row without an established gain. AIA and SUVI were not reachable at their
documented paths. Details and caveats are in `docs/OTHER_SYSTEMS.md`, "The EUVS challenger (update 50)".
