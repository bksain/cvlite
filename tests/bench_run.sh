#!/bin/bash
# Runs cvlite_bench in 1-thread and default-thread mode (REPS times each, waiting for an idle
# machine before every run) and writes TSV files that tests/bench_report.py turns into markdown.
#
#   tests/bench_run.sh <path/to/cvlite_bench> <out_dir> [reps] [extra cvlite_bench args...]
set -e
BENCH=${1:?path to cvlite_bench}
OUT=${2:?output directory}
REPS=${3:-2}
shift 3 || shift $#
mkdir -p "$OUT"
LOAD_MAX=${LOAD_MAX:-0.5}
waitlow() {
  # wait until the machine is idle (1-minute load average below LOAD_MAX); other jobs would
  # distort the timings, especially the multi-threaded ones
  until awk -v m="$LOAD_MAX" '{exit !($1 < m)}' /proc/loadavg; do sleep 5; done
}
for rep in $(seq 1 "$REPS"); do
  for mode in 1T MT; do
    waitlow
    echo "run $rep $mode start $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
    if [ "$mode" = 1T ]; then
      "$BENCH" --threads=1 "$@" > "$OUT/r${rep}_1T.tsv" 2> "$OUT/r${rep}_1T.err"
    else
      "$BENCH" "$@" > "$OUT/r${rep}_MT.tsv" 2> "$OUT/r${rep}_MT.err"
    fi
  done
done
echo "ALL DONE $(date +%T)"
