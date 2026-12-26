#!/usr/bin/env bash
# Challenger: the same network and tree model trained on a split that puts the recent, high-activity years into training.
# From the project folder:
#
#   caffeinate -i bash scripts/try_recent_split.sh             # train, fit the tree model, compare with the live model
#   caffeinate -i bash scripts/try_recent_split.sh --dry-run   # only print the plan
#   bash scripts/try_recent_split.sh --force                    # redo steps whose result files already exist
#
# Why (details in configs/noaa_all_chrono_recent.yaml): the live model trained on 2017-03 to 2023-06, years of low activity
# (3.9 % of its training windows were followed by an M/X flare, against 13 % on GOES-18). This run trains on 2017-03 to 2024-06.
#
# Steps, each skipped when its result file exists (so an interrupted run continues; logs are in runs/_logs/):
#   1 train    flarenet run -c configs/noaa_all_chrono_recent.yaml            -> runs/goes_all_chrono_recent/checkpoint.pt
#   2 stack    gbm_6h.py --live-compatible on that network                    -> runs/goes_all_chrono_recent_gbm_live/
#   3 compare  compare_stacks.py: the live stack against this one on GOES-18  -> .../compare_vs_current.md
#
# Safe by design: everything is written under runs/. models/flarenet.pt, models/gbm6h_live.pkl and models/daily_model_live.pkl
# are neither read for training nor changed; the live forecast and the forward test are not affected. Nothing is installed:
# if the verdict is "better", putting it live is a separate decision (it restarts the forward test), see the end of the output.
#
# The verdict rule is fixed in advance: "better" needs the AUC interval of (candidate - live) entirely above zero AND the
# Brier interval's upper end at or below zero, on goes18_test, at alpha 0.025 (two candidates, this one and the SHARP
# experiment, have been scored on GOES-18 since the live stack was chosen). Anything else means: keep the live model.

set -u -o pipefail

FORCE=0; DRY=0
for a in "$@"; do
  case "$a" in
    --force) FORCE=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option: $a"; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.." || exit 2
CFG=configs/noaa_all_chrono_recent.yaml
RUN=runs/goes_all_chrono_recent
GBM=runs/goes_all_chrono_recent_gbm_live
CUR=runs/goes_all_chrono_gbm_live
LOGS=runs/_logs
ALPHA=0.025

if [ ! -f "$CUR/gbm6h_report.json" ]; then
  echo "The live model's own run folder $CUR is missing."
  echo "Make it first:  uv run python scripts/gbm_6h.py -c configs/noaa_all_chrono.yaml --checkpoint models/flarenet.pt --live-compatible"
  exit 2
fi
mkdir -p "$LOGS"

step() {  # step NAME DONE_FILE LOGNAME command...
  local name="$1" done_file="$2" log="$3"; shift 3
  if [ "$FORCE" -eq 0 ] && [ -f "$done_file" ]; then echo "[skip]  $name (found $done_file)"; return 0; fi
  echo "[run]   $name"
  echo "        $*"
  [ "$DRY" -eq 1 ] && return 0
  "$@" 2>&1 | tee "$LOGS/$log.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then echo "[FAILED] $name (exit $rc), see $LOGS/$log.log"; exit "$rc"; fi
  if [ ! -f "$done_file" ]; then echo "[FAILED] $name finished but $done_file was not written"; exit 1; fi
}

echo "Challenger: $CFG against the live stack in $CUR"
step "1 train the network on the recent split" "$RUN/checkpoint.pt" recent_train \
  uv run flarenet run -c "$CFG"
step "2 fit the tree model and the stack" "$GBM/gbm6h_report.json" recent_stack \
  uv run python scripts/gbm_6h.py -c "$CFG" --checkpoint "$RUN/checkpoint.pt" --live-compatible --out "$GBM"
step "3 compare with the live stack (paired, GOES-18)" "$GBM/compare_vs_current.md" recent_compare \
  uv run python scripts/compare_stacks.py "$CUR" "$GBM" --alpha "$ALPHA"

if [ "$DRY" -eq 1 ]; then echo; echo "(dry run: nothing was changed)"; exit 0; fi
echo
echo "Read the 'Verdict' line of goes18_test (DECISION) above, and $GBM/compare_vs_current.md."
echo "  better                     -> a candidate worth discussing. Do NOT install it yet: it would restart the forward test"
echo "                                (one frozen model). Paste the table and decide together."
echo "  no established difference  -> keep the live model. That is a valid result and goes in the report."
echo "  worse                      -> keep the live model."
