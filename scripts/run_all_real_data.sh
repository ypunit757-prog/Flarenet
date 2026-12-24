#!/usr/bin/env bash
# Run FlareNet on the REAL data, end to end, on your Mac (Apple silicon or Intel). From the project folder:
#
#   caffeinate -i bash scripts/run_all_real_data.sh            # caffeinate keeps the Mac awake while it works
#   caffeinate -i bash scripts/run_all_real_data.sh --dry-run  # only print the plan
#
# Options:  --force            redo steps whose result files already exist
#           --skip-daily       leave out the 24 h day-level forecaster (the slowest download)
#           --with-challenger  also run scripts/challenger_6h.py (tunes and trains many networks: MANY hours, run it overnight)
#           --dry-run          print the steps and stop
#
# What it does, in order (each step writes its own log to runs/_logs/ and is skipped when its result file exists):
#   1 sync       install the packages                                  (uv sync, seconds once done)
#   2 evaluate   the DEPLOYED model (models/flarenet.pt) on real GOES data: downloads and caches the data, validation + GOES-18 test
#   3 gbm        network vs tree model vs the live stack, with paired intervals (live features, then all features)
#   4 compare    CNN-BiLSTM vs LSTM vs Random Forest vs XGBoost on identical windows  -> frontend/public/model_comparison.json
#   5 explain    which inputs the models rely on                                      -> models/explain_global.json
#   6 daily      the 24 h forecaster scored against NOAA's own forecasts on the same days
#   7 forward    the forward-test log (from the data branch) scored against NOAA
#   8 case study what the model said before every X-class flare of the test period
#   9 challenger (only with --with-challenger)
#
# Safe by design: the deployed network is never retrained and nothing in models/ is replaced. Step 4 trains the baseline models
# (LSTM, Random Forest, XGBoost) and step 9 trains candidate networks, but both write only under runs/. models/flarenet.pt and
# models/gbm6h_live.pkl belong together, and models/daily_model_live.pkl must stay frozen while the forward test runs.
# The only files outside runs/ that this script writes are frontend/public/model_comparison.json and models/explain_global.json
# (both are meant to be committed).
# An interrupted run continues where it stopped: start it again. If one step fails (after the first three), the others still run;
# the failed ones are listed at the end and a second run retries only those.

set -u -o pipefail

FORCE=0; DRY=0; CHALLENGER=0; SKIP_DAILY=0; SOFT=0; FAILED=""
for a in "$@"; do
  case "$a" in
    --force) FORCE=1 ;;
    --dry-run) DRY=1 ;;
    --with-challenger) CHALLENGER=1 ;;
    --skip-daily) SKIP_DAILY=1 ;;
    -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
    *) echo "unknown option: $a (try --help)"; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.." || exit 1
CFG=configs/noaa_all_chrono.yaml
CKPT=models/flarenet.pt
STACK=models/gbm6h_live.pkl
RUN=goes_all_chrono
LOGS=runs/_logs
T_ALL=$(date +%s)
N=0

command -v uv >/dev/null 2>&1 || { echo "uv is not installed. Install it with:  brew install uv"; exit 1; }
for f in "$CFG" "$CKPT" "$STACK" scripts/compare_models.py; do
  [ -e "$f" ] || { echo "missing $f. Run this from the project folder after 'git pull'."; exit 1; }
done
[ "$(uname -m)" = "arm64" ] || echo "note: this is not an arm64 shell, so the Apple GPU will not be used (it still works, slower)."
[ "$DRY" = 1 ] || mkdir -p "$LOGS"

step() {  # step NAME DONE_FILE COMMAND...   (DONE_FILE may be "" for a step that always runs)
  local name="$1" done_file="$2"; shift 2
  N=$((N + 1))
  local log
  log="$LOGS/$(printf '%02d' "$N")_${name}.log"
  if [ "$FORCE" = 0 ] && [ -n "$done_file" ] && [ -e "$done_file" ]; then
    echo "[$N] $name: already done ($done_file), skipped (--force redoes it)"
    return 0
  fi
  echo "[$N] $name: $*"
  [ "$DRY" = 1 ] && return 0
  local t0
  t0=$(date +%s)
  if "$@" 2>&1 | tee "$log"; then
    echo "[$N] $name: ok in $(( $(date +%s) - t0 )) s  (log: $log)"
  elif [ "$SOFT" = 1 ]; then
    echo "[$N] $name: did not finish (see $log). The other steps do not depend on it, so the script goes on."
    FAILED="$FAILED $name"
  else
    echo
    echo "[$N] $name: FAILED after $(( $(date +%s) - t0 )) s. See $log. Fix the cause, then run the script again:"
    echo "    finished steps are skipped, so it continues here."
    exit 1
  fi
}

copy_to() {  # copy_to FROM TO
  [ "$DRY" = 1 ] && { echo "    would copy $1 -> $2"; return 0; }
  if [ -f "$1" ]; then cp "$1" "$2" && echo "    copied $1 -> $2"; else echo "    (no $1 yet, not copied)"; fi
}

forward_score() {
  git fetch -q origin data \
    && git show origin/data:forward_log.csv > runs/forward_log_latest.csv \
    && uv run python scripts/daily_forward_score.py runs/forward_log_latest.csv --model models/daily_model_live.pkl \
         --out runs/forward_score.md
}

case_study_x() {  # written to a temp file first, so a failed run leaves no half-finished result that would be skipped later
  uv run python scripts/case_study.py -c "$CFG" --checkpoint "$CKPT" --source goes18_test --min-class X \
    > runs/case_study_X.tmp && mv runs/case_study_X.tmp runs/case_study_X.txt && cat runs/case_study_X.txt
}

step sync "" uv sync --python 3.12 --extra netcdf --extra ml
step device "" uv run flarenet device

step evaluate "runs/${RUN}_deployed/report.md" \
  uv run flarenet evaluate -c "$CFG" --checkpoint "$CKPT" --run-name "${RUN}_deployed"

SOFT=1   # from here on the steps do not depend on each other: a failure is listed at the end and the rest still runs

# the tree model + stack exactly as the live forecast uses it (only features the live NOAA feed can give)
step gbm_live "runs/${RUN}_gbm_live/gbm6h_report.md" \
  uv run python scripts/gbm_6h.py -c "$CFG" --checkpoint "$CKPT" --live-compatible
# the same with every feature (rotation and 168 h history too), to show whether the live restriction costs anything
step gbm_all "runs/${RUN}_gbm/gbm6h_report.md" \
  uv run python scripts/gbm_6h.py -c "$CFG" --checkpoint "$CKPT"

step compare "runs/${RUN}_compare/model_comparison.md" \
  uv run python scripts/compare_models.py -c "$CFG" --checkpoint "$CKPT"
copy_to "runs/${RUN}_compare/model_comparison.json" frontend/public/model_comparison.json

step explain "runs/${RUN}_explain/explain_global.md" \
  uv run python scripts/explain_model.py -c "$CFG" --checkpoint "$CKPT" --stack "$STACK" --shap
copy_to "runs/${RUN}_explain/explain_global.json" models/explain_global.json

if [ "$SKIP_DAILY" = 0 ]; then
  step daily runs/daily_noaa/daily_report.md uv run flarenet daily -c configs/daily_noaa.yaml
else
  N=$((N + 1)); echo "[$N] daily: left out (--skip-daily)"
fi

step forward "" forward_score
step case_study runs/case_study_X.txt case_study_x

if [ "$CHALLENGER" = 1 ]; then
  step challenger "" uv run python scripts/challenger_6h.py -c "$CFG"
fi

if [ "$DRY" = 1 ]; then
  echo
  echo "Dry run: nothing was executed. Start it for real by leaving out --dry-run."
  exit 0
fi

echo
echo "Finished in $(( ($(date +%s) - T_ALL) / 60 )) min. Read these, in this order:"
for f in "runs/${RUN}_deployed/report.md" "runs/${RUN}_gbm_live/gbm6h_report.md" "runs/${RUN}_gbm/gbm6h_report.md" "runs/${RUN}_compare/model_comparison.md" \
         "runs/${RUN}_explain/explain_global.md" runs/daily_noaa/daily_report.md runs/forward_score.md runs/case_study_X.txt; do
  [ -e "$f" ] && echo "  $f"
done
echo
if [ -n "$FAILED" ]; then
  echo "These steps did NOT finish:$FAILED   (their logs are in $LOGS/)"
  echo "Fix the cause, then run the same command again: finished steps are skipped, so only these run."
  echo
fi
ADD=""
for f in frontend/public/model_comparison.json models/explain_global.json; do [ -e "$f" ] && ADD="$ADD $f"; done
if [ -n "$ADD" ]; then
  echo "To put the new results on the website and in the report, commit the file(s) this script copied:"
  echo "  git add$ADD"
  echo "  git commit -m 'Real-data model comparison and global explanation' && git push"
  echo "Do not commit anything else from runs/ or data/ (they are large and ignored by git)."
fi
[ -z "$FAILED" ]
