#!/usr/bin/env bash
# Challenger: the same network and tree model trained on MORE HISTORY (GOES-15, 2011-2017, added as training-only data).
# From the project folder, after `uv run python scripts/legacy_check.py` printed READY:
#
#   caffeinate -i bash scripts/try_more_data.sh             # download, train, fit the tree model, compare with the live model
#   caffeinate -i bash scripts/try_more_data.sh --dry-run   # only print the plan
#   bash scripts/try_more_data.sh --force                    # redo steps whose result files already exist
#
# Steps, each skipped when its result file exists (so an interrupted run continues; logs are in runs/_logs/):
#   1 train    flarenet run -c runs/legacy_check/noaa_all_chrono_more.yaml    -> runs/goes_all_chrono_more/checkpoint.pt
#              (downloads about 2,100 GOES-15 daily files first; a few hundred MB)
#   2 stack    gbm_6h.py --live-compatible on that network                    -> runs/goes_all_chrono_more_gbm_live/
#   3 compare  compare_stacks.py: the live stack against this one on GOES-18  -> .../compare_vs_current.md
#
# Safe by design: everything is written under runs/ and data/downloads/goes15_xrs/. models/flarenet.pt, models/gbm6h_live.pkl and
# models/daily_model_live.pkl are neither read for training nor changed; the live forecast and the forward test are not affected.
# Nothing is installed: if the verdict is "better", putting it live is a separate decision (it restarts the forward test).
#
# The verdict rule is fixed in advance: "better" needs the AUC interval of (candidate - live) entirely above zero AND the
# Brier interval's upper end at or below zero, on goes18_test, at alpha 0.0125 (four candidates, this one included, have been
# scored on GOES-18 since the live stack was chosen). Anything else means: keep the live model.

set -u -o pipefail

FORCE=0; DRY=0
for a in "$@"; do
  case "$a" in
    --force) FORCE=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown option: $a"; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.." || exit 2
CFG=runs/legacy_check/noaa_all_chrono_more.yaml
RUN=runs/goes_all_chrono_more
GBM=runs/goes_all_chrono_more_gbm_live
CUR=runs/goes_all_chrono_gbm_live
LOGS=runs/_logs
ALPHA=0.0125

if [ ! -f "$CFG" ]; then
  echo "$CFG is missing: run  uv run python scripts/legacy_check.py  first (it measures the GOES-15 layout and scale and must print READY)."
  exit 2
fi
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
step "1 download GOES-15 and train the network on more history" "$RUN/checkpoint.pt" more_train \
  uv run flarenet run -c "$CFG"
step "2 fit the tree model and the stack" "$GBM/gbm6h_report.json" more_stack \
  uv run python scripts/gbm_6h.py -c "$CFG" --checkpoint "$RUN/checkpoint.pt" --live-compatible --out "$GBM"
step "3 compare with the live stack (paired, GOES-18)" "$GBM/compare_vs_current.md" more_compare \
  uv run python scripts/compare_stacks.py "$CUR" "$GBM" --alpha "$ALPHA"
