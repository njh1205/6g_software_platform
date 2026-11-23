#!/bin/bash
# usage: _ts_run.sh LOGFILE CMD...
LOG="$1"; shift
start=$(date +%s)
{
  echo "START_EPOCH $start ($(date -Is))"
  stdbuf -oL "$@" 2>&1 | while IFS= read -r line; do printf '%s %s\n' "$(date +%H:%M:%S)" "$line"; done
  rc=${PIPESTATUS[0]}
  end=$(date +%s)
  echo "RC $rc"
  echo "ELAPSED_SEC $((end-start))"
  echo "END_EPOCH $end ($(date -Is))"
} > "$LOG" 2>&1
