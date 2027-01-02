#!/usr/bin/env bash
# Challenger: the SAME network and the SAME kind of tree model, with GOES-R EUVS ultraviolet irradiance features added to the trees.
# From the project folder, after `uv run python scripts/data_options_check.py` showed the EUVS files are there:
#
#   caffeinate -i bash scripts/try_euvs.sh             # download, fit the tree model with EUVS features, compare with the live model
#   caffeinate -i bash scripts/try_euvs.sh --dry-run   # only print the plan
#   bash scripts/try_euvs.sh --force                   # redo steps whose result files already exist
#
# Steps, each skipped when its result file exists (so an interrupted run continues; logs are in runs/_logs/):
#   1 fetch    euvs_fetch.py: the yearly EUVS files of GOES-16 (2017-2025) and GOES-18 (2025-2026), about 40 MB each  -> runs/euvs_cache/
#   2 stack    gbm_6h.py --live-compatible --euvs on the LIVE network (models/flarenet.pt)                      -> runs/goes_all_chrono_gbm_live_euvs/
#   3 compare  compare_stacks.py: the live stack against this one on GOES-18                                    -> .../compare_vs_current.md
#
# Safe by design: everything is written under runs/. models/flarenet.pt, models/gbm6h_live.pkl and models/daily_model_live.pkl are
# only READ (the network is not retrained: both stacks use the same network probabilities, so any difference comes from the
# tree model and the EUVS features). Nothing is installed: if the verdict is "better", putting it live is a separate decision
# (it restarts the forward test, and the live forecast would first have to read the operational EUVS feed).
#
# The verdict rule is fixed in advance, before any result: "better" needs the AUC interval of (candidate - live) entirely above
# zero AND the Brier interval's upper end at or below zero, on goes18_test, at alpha 0.01 (five candidates, this one included,
# have been scored on GOES-18 since the live stack was chosen: 0.05 / 5). Anything else means: keep the live model.
#
# Features (all relative, see src/flarenet/euvs/features.py): for each of seven EUV/FUV lines and the Mg II index, the last 10
# minutes against the last 24 hours, the change over 30 and 180 minutes, and the highest minute of the last 90 minutes. Flagged
# minutes count as missing. Data at least 10 minutes old only. Caveat: these are science-quality, after-the-fact files.

set -u -o pipefail
export PYTHONUNBUFFERED=1  # python writes into a pipe (tee) and would otherwise show nothing for minutes

FORCE=0; DRY=0
for a in "$@"; do
  case "$a" in
    --force) FORCE=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "unknown option: $a"; exit 2 ;;
  esac
done

cd "$(dirname "$0")/.." || exit 2
CFG=configs/noaa_all_chrono.yaml
CACHE=runs/euvs_cache
GBM=runs/goes_all_chrono_gbm_live_euvs
CUR=runs/goes_all_chrono_gbm_live
LOGS=runs/_logs
ALPHA=0.01

if [ ! -f "$CUR/gbm6h_report.json" ]; then
  echo "The live model's own run folder $CUR is missing."
  echo "Make it first:  uv run python scripts/gbm_6h.py -c $CFG --checkpoint models/flarenet.pt --live-compatible"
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

echo "Challenger: live network + tree model with EUVS features, against the live stack in $CUR"
step "1 fetch the EUVS yearly files" "$CACHE/euvs_fetch.json" euvs_fetch \
  uv run python scripts/euvs_fetch.py -c "$CFG" --out "$CACHE"
step "2 fit the tree model with EUVS features and the stack" "$GBM/gbm6h_report.json" euvs_stack \
  uv run python scripts/gbm_6h.py -c "$CFG" --checkpoint models/flarenet.pt --live-compatible --euvs "$CACHE" --out "$GBM"
step "3 compare with the live stack (paired, GOES-18)" "$GBM/compare_vs_current.md" euvs_compare \
  uv run python scripts/compare_stacks.py "$CUR" "$GBM" --alpha "$ALPHA"
